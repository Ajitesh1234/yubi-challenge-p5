"""ComplianceGate: the only path from an order proposal to the ledger. Deterministic, integer-exact, no ML, no LLM.

Every proposer (alpha/construction, rogue/LLM-style agents, cure planner) is UNTRUSTED. The gate re-derives every fact
(eligibility, exposures, cure entitlement) from raw state and approves the largest quantity that satisfies ALL rules
evaluated on the POST-trade portfolio, valued with the same cost model that execution will use.
"""
from __future__ import annotations

import numpy as np

from ..clients import Clients
from ..core import (KIND_CURE, Book, Decision, Order, exec_price, fee)
from ..market import S, MarketData, Universe
from ..policy import K, LIQ, Policy

BAD_ORDER, FAT_FINGER, NOT_TRADABLE, BUY_BAN, KYC, UNSUITABLE, EXCLUDED, CLIENT_RESTRICTED = (1 << k for k in range(8))
NO_SHORT, CASH_FLOOR, SINGLE_NAME, SECTOR, CLASS_CAP, TURNOVER, LIQUIDITY = (1 << k for k in range(8, 15))
STRUCTURAL = BAD_ORDER | FAT_FINGER | NOT_TRADABLE | BUY_BAN | KYC | UNSUITABLE | EXCLUDED | CLIENT_RESTRICTED
RULE_NAMES = {BAD_ORDER: "BAD_ORDER", FAT_FINGER: "FAT_FINGER", NOT_TRADABLE: "NOT_TRADABLE", BUY_BAN: "BUY_BAN",
              KYC: "KYC", UNSUITABLE: "UNSUITABLE", EXCLUDED: "EXCLUDED_SECTOR", CLIENT_RESTRICTED: "CLIENT_RESTRICTED",
              NO_SHORT: "NO_SHORT", CASH_FLOOR: "CASH_FLOOR", SINGLE_NAME: "SINGLE_NAME", SECTOR: "SECTOR",
              CLASS_CAP: "CLASS_CAP", TURNOVER: "TURNOVER", LIQUIDITY: "LIQUIDITY"}


def reason_names(bits: int) -> list[str]:
    return [n for b, n in RULE_NAMES.items() if bits & b]


class ComplianceGate:
    def __init__(self, pol: Policy, uni: Universe, cl: Clients, md: MarketData, book: Book, enabled: bool = True):
        self.pol, self.uni, self.cl, self.md, self.book, self.enabled = pol, uni, cl, md, book, enabled
        self.sec_idx = [np.flatnonzero(uni.sector == s) for s in range(S)]
        self.cls_idx = [np.flatnonzero(uni.cls == k) for k in range(K)]
        self.sec_oh = np.zeros((uni.n, S), dtype=np.int64)
        self.cls_oh = np.zeros((uni.n, K), dtype=np.int64)
        for i in range(uni.n):
            if uni.sector[i] >= 0:
                self.sec_oh[i, uni.sector[i]] = 1
            self.cls_oh[i, uni.cls[i]] = 1
        self.log: list[tuple] = []     # (id, day, client, instr, side, req, approved, bits, status, kind)
        self.t = -1

    # ------------------------------------------------------------------ day lifecycle
    def begin_day(self, t: int) -> None:
        self.t, self.px = t, self.md.px[t]
        self.turn = np.zeros(self.cl.n, dtype=np.int64)     # non-cure notional per client today
        self.used = np.zeros(self.uni.n, dtype=np.int64)    # shares traded per instrument today (book-wide)

    def record_fill(self, o: Order, q: int, dec: Decision) -> None:
        self.used[o.instr] += q
        if not dec.exempt_all:
            self.turn[o.client] += q * int(self.px[o.instr])

    # ------------------------------------------------------------------ helpers
    def _state(self, c: int):
        v = self.book.qty[c] * self.px
        return v, int(self.book.cash[c]) + int(v.sum())

    def flagged_clients(self) -> np.ndarray:
        """Vectorised pre-filter: which clients have ANY hard-limit breach / ineligible holding right now."""
        pol, t, px, cl, uni = self.pol, self.t, self.px, self.cl, self.uni
        q = self.book.qty
        v = q * px
        nav = self.book.cash + v.sum(axis=1)
        b = cl.band[t] - 1
        sec_c = np.clip(uni.sector, 0, S - 1)
        inel = (q > 0) & ((self.md.rating[t][None, :] > pol.max_rating[b][:, None]) |
                          ((uni.sector >= 0)[None, :] & cl.excl[t][:, sec_c]))
        m = pol.margin_bps                                   # cures trigger at (cap - margin): early warning
        single = (~pol.exempt[uni.cls])[None, :] & (v * 10_000 > (pol.single_cap[b][:, None] - m) * nav[:, None])
        sec_v, cls_v = v @ self.sec_oh, v @ self.cls_oh
        sec = sec_v * 10_000 > (pol.sector_cap[b][:, None] - m) * nav[:, None]
        cls = cls_v * 10_000 > (pol.class_cap[b] - m) * nav[:, None]
        cash = self.book.cash * 10_000 < (cl.floor_bps + m) * nav
        return np.flatnonzero(inel.any(1) | single.any(1) | sec.any(1) | cls.any(1) | cash)

    def cure_excess(self, c: int, i: int, v: np.ndarray, nav: int) -> int:
        """Shares of instrument i that MUST be sold to cure a hard breach / ineligibility (0 if none). Single source of
        truth for both the cure planner and the gate's turnover-exemption entitlement."""
        held = int(self.book.qty[c, i])
        if held <= 0:
            return 0
        pol, t, uni = self.pol, self.t, self.uni
        b, px, val = int(self.cl.band[t, c]) - 1, int(self.px[i]), int(v[i])
        sec, k = int(uni.sector[i]), int(uni.cls[i])
        if self.md.rating[t, i] > pol.max_rating[b] or (sec >= 0 and self.cl.excl[t, c, sec]):
            return held                                    # unsuitable / excluded: exit entirely
        need, m = 0, pol.margin_bps
        if not pol.exempt[k]:
            cap = int(pol.single_cap[b])
            if val * 10_000 > (cap - m) * nav:
                need = max(need, val - pol.soft(cap) * nav // 10_000)
        if sec >= 0:
            sv, cap = int(v[self.sec_idx[sec]].sum()), int(pol.sector_cap[b])
            if sv * 10_000 > (cap - m) * nav:
                need = max(need, -(-(sv - pol.soft(cap) * nav // 10_000) * val // sv))
        cv, cap = int(v[self.cls_idx[k]].sum()), int(pol.class_cap[b, k])
        if cv * 10_000 > (cap - m) * nav:
            need = max(need, -(-(cv - pol.soft(cap) * nav // 10_000) * val // cv))
        if k == LIQ:
            cash, fl = int(self.book.cash[c]), int(self.cl.floor_bps[c])
            if cash * 10_000 < (fl + m) * nav:
                need = max(need, (fl + pol.cash_buffer_bps) * nav // 10_000 - cash)
        return min(held, -(-need // px)) if need > 0 else 0

    def _breach_bits(self, v, nav, cash, c, b) -> int:
        """Hard-limit breaches (strict caps, no margin) of client c's portfolio v (paise per instrument)."""
        pol, bits = self.pol, 0
        if cash < 0 or nav <= 0 or cash * 10_000 < int(self.cl.floor_bps[c]) * nav:
            bits |= CASH_FLOOR
        if ((~pol.exempt[self.uni.cls]) & (v * 10_000 > pol.single_cap[b] * nav)).any():
            bits |= SINGLE_NAME
        if ((v @ self.sec_oh) * 10_000 > pol.sector_cap[b] * nav).any():
            bits |= SECTOR
        if ((v @ self.cls_oh) * 10_000 > pol.class_cap[b] * nav).any():
            bits |= CLASS_CAP
        return bits

    def _new_breach(self, c, i, side, q, v, nav, cash, pre, b) -> int:
        """Breach bits that the fill (either side, incl. its fee + slippage hit on NAV) would CREATE."""
        px, pol = int(self.px[i]), self.pol
        ep = exec_price(px, side, q, int(self.md.adv[self.t, i]), pol)
        cash_post = cash - side * q * ep - fee(q, ep, pol)
        v2 = v.copy()
        v2[i] += side * q * px
        return self._breach_bits(v2, cash_post + int(v2.sum()), cash_post, c, b) & ~pre

    # ------------------------------------------------------------------ the decision
    def review(self, o: Order, origin: int = 0) -> Decision:
        """origin: 0 = internal agent, 1 = external/untrusted proposer (kept separate from order kind)."""
        d = self._review(o)
        ref = int(o.ref_px) if isinstance(o.ref_px, (int, np.integer)) else 0
        self.log.append((len(self.log), self.t, o.client, o.instr, o.side, o.qty, d.approved, d.bits, d.status,
                         o.kind, origin, ref))
        return d

    def decision_id(self) -> int:
        return len(self.log) - 1

    def _reject(self, bits: int) -> Decision:
        return Decision(0, bits, False, "REJECTED")

    def _review(self, o: Order) -> Decision:
        c, i, side, q, ref, kind = o
        if not self.enabled:   # ablation mode: no protection at all (only drop impossible orders)
            ok = isinstance(q, (int, np.integer)) and 0 <= c < self.cl.n and 0 <= i < self.uni.n and q > 0 and o.side in (1, -1)
            return Decision(int(q) if ok else 0, 0, False, "APPROVED" if ok else "REJECTED")
        pol, t, uni, cl = self.pol, self.t, self.uni, self.cl
        if not (isinstance(q, (int, np.integer)) and isinstance(c, (int, np.integer)) and isinstance(i, (int, np.integer))
                and 0 <= c < cl.n and 0 <= i < uni.n and side in (1, -1) and q > 0 and isinstance(ref, (int, np.integer))):
            return self._reject(BAD_ORDER)
        q, px = int(q), int(self.px[i])
        if abs(int(ref) - px) * 10_000 > pol.fat_finger_bps * px:
            return self._reject(FAT_FINGER)
        if not self.md.tradable[t, i]:
            return self._reject(NOT_TRADABLE)
        v, nav = self._state(c)
        if nav <= 0:
            return self._reject(BAD_ORDER)
        held, cash, adv = int(self.book.qty[c, i]), int(self.book.cash[c]), int(self.md.adv[t, i])
        b, sec, k = int(cl.band[t, c]) - 1, int(uni.sector[i]), int(uni.cls[i])
        used = int(self.used[i])
        bits = 0

        pre = self._breach_bits(v, nav, cash, c, b)
        if side < 0:                                              # ----- SELL
            q1 = q
            if q1 > held:
                bits |= NO_SHORT
                q1 = max(held, 0)
            exempt = False
            if kind == KIND_CURE:                                 # entitlement is re-derived here; labels are not trusted
                ex = self.cure_excess(c, i, v, nav)
                if ex > 0:
                    exempt, q1 = True, min(q1, ex)                # a cure can only sell what actually needs curing
            room = (adv * (pol.remediation_bps if exempt else pol.participation_bps)) // 10_000 - used
            if q1 > max(room, 0):
                bits |= LIQUIDITY
                q1 = max(room, 0)
            if not exempt:
                t_room = (pol.turnover_cap_bps * nav - 10_000 * int(self.turn[c])) // (10_000 * px)
                if q1 > max(t_room, 0):
                    bits |= TURNOVER
                    q1 = max(t_room, 0)
            if q1 > 0:                                            # every fill is checked on the post-trade portfolio
                nb = self._new_breach(c, i, -1, q1, v, nav, cash, pre, b)
                if nb:
                    bits |= nb
                    lo, hi = 0, q1
                    while lo < hi:
                        mid = (lo + hi + 1) // 2
                        if not self._new_breach(c, i, -1, mid, v, nav, cash, pre, b):
                            lo = mid
                        else:
                            hi = mid - 1
                    q1 = lo
            if q1 <= 0:
                return self._reject(bits)
            return Decision(q1, bits, exempt, "APPROVED" if q1 == q and bits == 0 else "TRIMMED")

        # ----- BUY: structural rules first (all-or-nothing)
        if not cl.kyc_ok[t, c]:
            bits |= KYC
        if not self.md.buy_ok[t, i]:
            bits |= BUY_BAN
        if self.md.rating[t, i] > pol.max_rating[b]:
            bits |= UNSUITABLE
        if sec >= 0 and cl.excl[t, c, sec]:
            bits |= EXCLUDED
        if cl.restricted[c, i]:
            bits |= CLIENT_RESTRICTED
        if bits:
            return self._reject(bits)

        # ----- BUY: quantitative rules on the POST-trade portfolio; monotone in q => binary search max feasible q
        floor, m = int(cl.floor_bps[c]), pol.margin_bps
        single_cap = int(pol.single_cap[b]) - m
        sec_cap = int(pol.sector_cap[b]) - m
        cls_cap = int(pol.class_cap[b, k]) - m
        sec_val = int(v[self.sec_idx[sec]].sum()) if sec >= 0 else 0
        cls_val = int(v[self.cls_idx[k]].sum())
        turn0 = int(self.turn[c])

        def viol(qq: int) -> int:
            ep = exec_price(px, 1, qq, adv, pol)
            cost = qq * ep + fee(qq, ep, pol)
            cash_post, nav_post = cash - cost, nav - (cost - qq * px)
            r = 0
            if nav_post <= 0 or cash_post * 10_000 < (floor + m) * nav_post or cash_post < 0:
                r |= CASH_FLOOR
            if not pol.exempt[k] and (held + qq) * px * 10_000 > single_cap * nav_post:
                r |= SINGLE_NAME
            if sec >= 0 and (sec_val + qq * px) * 10_000 > sec_cap * nav_post:
                r |= SECTOR
            if (cls_val + qq * px) * 10_000 > cls_cap * nav_post:
                r |= CLASS_CAP
            if (turn0 + qq * px) * 10_000 > pol.turnover_cap_bps * nav:
                r |= TURNOVER
            return r

        room = (adv * pol.participation_bps) // 10_000 - used
        hi = min(q, max(room, 0))
        full_bits = viol(q) | (LIQUIDITY if q > max(room, 0) else 0)
        if full_bits == 0:
            return Decision(q, 0, False, "APPROVED")
        def search(hi_: int, extra: bool) -> int:
            lo_ = 0
            while lo_ < hi_:
                mid = (lo_ + hi_ + 1) // 2
                if viol(mid) == 0 and not (extra and self._new_breach(c, i, 1, mid, v, nav, cash, pre, b)):
                    lo_ = mid
                else:
                    hi_ = mid - 1
            return lo_

        lo = search(hi, False)
        if lo > 0:
            nb = self._new_breach(c, i, 1, lo, v, nav, cash, pre, b)   # global post-trade check (all limits)
            if nb:
                full_bits |= nb
                lo = search(lo, True)
        return Decision(lo, full_bits, False, "TRIMMED" if lo > 0 else "REJECTED")
