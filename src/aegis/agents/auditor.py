"""Auditor: second line of defence. Re-checks the finished ledger with code that shares NOTHING with the gate except the
policy numbers and the raw market/mandate arrays (differential verification: two independent implementations of the rules).

  0. input validation: malformed or tampered ledgers / decision logs FAIL the audit (never crash it)
  A. hash chain + full replay reconciliation (ledger -> holdings/cash == what the engine says it holds, to the paisa)
  B. authorisation: every fill traces to exactly one gate decision (day, client, instrument, side, quantity, kind, origin)
  C. trade-level: every fill, replayed in order, against every rule on the exact post-trade portfolio, with execution
     price and fee recomputed independently; violations are compared by EXACT SEVERITY before vs after   (ACTIVE breaches)
  D. end-of-day: every client-day against every hard limit                                              (PASSIVE exceedances)

Two separate verdicts: `exec_invariants_ok` (A-C: nothing the system DID broke a rule) and `cure_sla_ok` (D: market- or
mandate-induced exceedances were remediated within CURE_SLA_DAYS trading days). `ok` is the execution verdict.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from ..core import KIND_CURE, chain_head
from ..market import S, WARMUP
from ..policy import K

CURE_SLA_DAYS = 2
_KEYS = ("n_fills", "chain_ok", "reconcile_ok", "unauthorized_fills", "decision_mismatches", "kind_mismatches",
         "duplicate_decisions", "approved_without_fill", "price_recompute_mismatches", "malformed_rows",
         "unsuitable_trades", "trade_breaches", "worsened_breaches", "short_sells", "turnover_breaches",
         "bogus_cures", "liquidity_breaches", "price_breaches", "active_breaches", "eod_client_days", "cure_events",
         "max_cure_latency_days", "mean_cure_latency_days", "clients_affected", "open_events_at_end",
         "max_open_age_days", "halt_blocked_client_days", "max_cure_latency_raw_days", "cure_friction_increases")


def _failed(msg: str, **extra) -> dict:
    out = {k: 0 for k in _KEYS}
    out.update(chain_ok=False, reconcile_ok=False, eod_exceedances={}, ok=False, exec_invariants_ok=False,
               cure_sla_ok=False, cure_sla_days=CURE_SLA_DAYS, error=msg)
    out.update(extra)
    return out


def audit(res) -> dict:
    """Never raises: any malformed or tampered input becomes an audit failure with an explanation."""
    try:
        return _audit(res)
    except Exception as e:                                   # noqa: BLE001 - by design
        return _failed(f"{type(e).__name__}: {e}")


# ---- independent re-implementation of the cost model (specification: slippage = base + impact per %ADV) ------------
def _exec_px(px: int, side: int, q: int, adv: int, pol) -> int:
    slip = min(pol.base_slip_bps + (q * 100 * pol.impact_per_pct) // max(adv, 1), 1000)
    return max(1, -(-px * (10_000 + slip) // 10_000)) if side > 0 else max(1, px * (10_000 - slip) // 10_000)


def _fee(q: int, ep: int, pol) -> int:
    return -(-q * ep * pol.fee_bps // 10_000)


def _severities(pol, uni, cl, sec_members, cls_members, notexempt, qrow, px, cash_, c, b):
    """Exact violation severities as Fractions (exposure - cap) / NAV, only for violating constraints."""
    v = qrow * px
    nav = int(cash_) + int(v.sum())
    out = {}
    if nav <= 0:
        return {("N",): Fraction(1)}, v, nav
    sh = int(cl.floor_bps[c]) * nav - int(cash_) * 10_000
    if sh > 0:
        out[("C",)] = Fraction(sh, nav)
    cap = int(pol.single_cap[b])
    for j in np.flatnonzero(notexempt & (v * 10_000 > cap * nav)):
        out[("S", int(j))] = Fraction(int(v[j]) * 10_000 - cap * nav, nav)
    cap = int(pol.sector_cap[b])
    for s, m in enumerate(sec_members):
        sv = int(v[m].sum())
        if sv * 10_000 > cap * nav:
            out[("X", s)] = Fraction(sv * 10_000 - cap * nav, nav)
    for k, m in enumerate(cls_members):
        cv, capk = int(v[m].sum()), int(pol.class_cap[b, k])
        if cv * 10_000 > capk * nav:
            out[("K", k)] = Fraction(cv * 10_000 - capk * nav, nav)
    return out, v, nav


def cure_scope(kind, side, pre_keys, unsuit, excluded, i, sec, kc):
    """Severity-check scope of a fill. None = every violation (ordinary fills, pre-emptive cures, mislabelled cures).
    A genuine cure (a SELL of an ineligible position or of one in actual violation) is judged on the groups it trades."""
    if kind != KIND_CURE or side >= 0:
        return None
    full = {("S", i), ("K", kc), ("C",)} | ({("X", sec)} if sec >= 0 else set())
    return full if (unsuit or excluded or any(k in pre_keys for k in full)) else None


def cure_worsening(pre: dict, post: dict, scope):
    """Exact severity comparison for one fill. scope None: every violation. Genuine cure (scope = groups it trades):
    violations IN scope may not increase; a violation OUTSIDE scope may not be newly CREATED; an unrelated violation that
    already existed may rise by execution friction alone, which is counted and reported, not hidden.
    Returns (worsened_in_scope_or_new, friction_only_increases)."""
    bad = friction = 0
    for key, sev in post.items():
        before = pre.get(key, 0)
        if scope is None or key in scope or key not in pre:
            bad += sev > before
        elif sev > before:
            friction += 1
    return int(bad > 0), friction


def cure_events(kinds: dict, pauses: dict):
    """kinds/pauses: name -> bool [T, C]. An event = one uninterrupted exceedance of one kind for one client.
    Returns (raw lengths, adjusted lengths, adjusted ages of events STILL OPEN at the horizon). Paused days (the
    offending positions cannot be traded: halted / bad tick) stop the adjusted clock but not the raw one."""
    raw_ev, adj_ev, open_adj = [], [], []
    for name, m in kinds.items():
        pz = pauses.get(name)
        run_r, run_a = np.zeros(m.shape[1], dtype=np.int64), np.zeros(m.shape[1], dtype=np.int64)
        for t_i, row in enumerate(m):
            ended = (run_r > 0) & ~row
            raw_ev += run_r[ended].tolist()
            adj_ev += run_a[ended].tolist()
            run_r = np.where(row, run_r + 1, 0)
            run_a = np.where(row, run_a + (1 if pz is None else (~pz[t_i]).astype(np.int64)), 0)
        still = run_r > 0
        raw_ev += run_r[still].tolist()
        adj_ev += run_a[still].tolist()
        open_adj += run_a[still].tolist()
    return raw_ev, adj_ev, open_adj


def _audit(res) -> dict:
    pol, uni, md, cl = res.pol, res.uni, res.md, res.cl
    T, C, N = res.T, cl.n, uni.n
    rows = res.ledger.rows
    out: dict = {"n_fills": int(len(rows)), "error": None}

    # ---------- 0. structural validation BEFORE anything is indexed
    A = res.ledger.arrays()
    n = out["n_fills"]
    decs = res.decisions
    bad_dec_struct = sum(1 for k, d in enumerate(decs) if len(d) != 12 or d[0] != k)
    if bad_dec_struct:
        return _failed("decision log is malformed (length or id sequence)", malformed_rows=bad_dec_struct, n_fills=n)
    if n:
        bad = ((A["seq"] != np.arange(n)) | (A["day"] < 0) | (A["day"] >= T) | (A["client"] < 0) | (A["client"] >= C)
               | (A["instr"] < 0) | (A["instr"] >= N) | ~np.isin(A["side"], (-1, 1)) | (A["qty"] <= 0)
               | (A["px"] <= 0) | (A["fee"] < 0) | ~np.isin(A["kind"], (0, 1, 2))
               | (A["decision"] < 0) | (A["decision"] >= len(decs)))
        if bad.any():
            return _failed("ledger contains malformed rows (index/side/qty/price/kind/decision out of range)",
                           malformed_rows=int(bad.sum()), n_fills=n, chain_ok=chain_head(A) == res.ledger.hexhead())
    out["malformed_rows"] = 0

    # ---------- A. chain + replay
    out["chain_ok"] = chain_head(A) == res.ledger.hexhead()
    dq = np.zeros((T, C, N), dtype=np.int64)
    dc = np.zeros((T, C), dtype=np.int64)
    if n:
        np.add.at(dq, (A["day"], A["client"], A["instr"]), A["side"] * A["qty"])
        np.add.at(dc, (A["day"], A["client"]), -(A["side"] * A["qty"] * A["px"] + A["fee"]))
    out["reconcile_ok"] = bool((np.cumsum(dq, axis=0) == res.hist_qty).all()
                               and (cl.cash0[None, :] + np.cumsum(dc, axis=0) == res.hist_cash).all())
    del dq, dc

    # ---------- B. authorisation: decision log columns (id, day, client, instr, side, req, appr, bits, status, kind, origin, ref)
    D = np.array([(d[1], d[2], d[3], d[4], int(d[5]), d[6], d[9], d[10], int(d[11])) for d in decs],
                 dtype=np.int64).reshape(-1, 9)                 # day, client, instr, side, req, appr, kind, origin, ref
    status_ok = np.array([d[8] in ("APPROVED", "TRIMMED") for d in decs], dtype=bool)
    ids = A["decision"]
    if n:
        d = D[ids]
        mism = ((d[:, 0] != A["day"]) | (d[:, 1] != A["client"]) | (d[:, 2] != A["instr"]) | (d[:, 3] != A["side"])
                | (d[:, 5] != A["qty"]) | (d[:, 4] < d[:, 5]) | ~status_ok[ids])
        k_f, k_d, org = A["kind"], d[:, 6], d[:, 7]
        kmis = (((k_f == 1) & ((k_d != 1) | (org != 0))) | ((k_f == 2) & ((k_d != 2) | (org != 1)))
                | ((k_f == 0) & ~np.isin(k_d, (0, 1))) | ((org == 0) & ~np.isin(k_d, (0, 1))))
        out["decision_mismatches"] = int(mism.sum())
        out["kind_mismatches"] = int(kmis.sum())
        out["duplicate_decisions"] = int(n - len(np.unique(ids)))
        ref = d[:, 8]
    else:
        out["decision_mismatches"] = out["kind_mismatches"] = out["duplicate_decisions"] = 0
        ref = np.zeros(0, dtype=np.int64)
    filled = np.zeros(len(decs), dtype=bool)
    filled[ids] = True
    out["approved_without_fill"] = int(((D[:, 5] > 0) & ~filled).sum()) if len(decs) else 0
    out["unauthorized_fills"] = out["decision_mismatches"]

    # ---------- C. trade-level replay (independent re-implementation of the rules; EVERY fill, BOTH sides)
    q = np.zeros((C, N), dtype=np.int64)
    cash = cl.cash0.astype(np.int64).copy()
    cnt = dict(unsuitable_trades=0, trade_breaches=0, worsened_breaches=0, short_sells=0, turnover_breaches=0,
               bogus_cures=0, liquidity_breaches=0, price_breaches=0, price_recompute_mismatches=0)
    sec_of, cls_of = uni.sector, uni.cls
    sec_members = [np.flatnonzero(sec_of == s) for s in range(S)]
    cls_members = [np.flatnonzero(cls_of == k) for k in range(K)]
    notexempt = ~pol.exempt[cls_of]
    mrg = pol.margin_bps
    cur_day, turn, shares = -1, {}, np.zeros(N, dtype=np.int64)
    friction_incs = 0
    for k in range(n):
        t, c, i, side, n_, ep, fee_, kind = (int(A["day"][k]), int(A["client"][k]), int(A["instr"][k]),
                                             int(A["side"][k]), int(A["qty"][k]), int(A["px"][k]),
                                             int(A["fee"][k]), int(A["kind"][k]))
        if t != cur_day:
            cur_day, turn, shares = t, {}, np.zeros(N, dtype=np.int64)
        px = md.px[t]
        p, b, sec, kc = int(px[i]), int(cl.band[t, c]) - 1, int(sec_of[i]), int(cls_of[i])
        maxr = int(pol.max_rating[b])
        pre, v0, nav0 = _severities(pol, uni, cl, sec_members, cls_members, notexempt, q[c], px, cash[c], c, b)
        excluded = sec >= 0 and bool(cl.excl[t, c, sec])
        unsuit = int(md.rating[t, i]) > maxr
        exp_ep = _exec_px(p, side, n_, int(md.adv[t, i]), pol)               # independent price + fee recomputation
        if ep != exp_ep or fee_ != _fee(n_, exp_ep, pol):
            cnt["price_recompute_mismatches"] += 1
        if abs(ep - p) * 10_000 > 1000 * p or abs(int(ref[k]) - p) * 10_000 > pol.fat_finger_bps * p:
            cnt["price_breaches"] += 1                      # fill price or proposer's reference outside the band
        shares[i] += n_
        lim = pol.remediation_bps if kind == KIND_CURE else pol.participation_bps
        if shares[i] > int(md.adv[t, i]) * lim // 10_000:   # normal fills: 5% of ADV; genuine cures: separate 15% budget
            cnt["liquidity_breaches"] += 1
        if side > 0:
            if (not md.buy_ok[t, i]) or (not cl.kyc_ok[t, c]) or unsuit or excluded or cl.restricted[c, i]:
                cnt["unsuitable_trades"] += 1
            if kind == KIND_CURE:                          # a cure can only ever be a SELL
                cnt["bogus_cures"] += 1
        elif kind == KIND_CURE:       # a cure must be genuine: pre-trade the position was ineligible or past early-warning
            single = bool(notexempt[i]) and int(v0[i]) * 10_000 > (int(pol.single_cap[b]) - mrg) * nav0
            secb = sec >= 0 and int(v0[sec_members[sec]].sum()) * 10_000 > (int(pol.sector_cap[b]) - mrg) * nav0
            clsb = int(v0[cls_members[kc]].sum()) * 10_000 > (int(pol.class_cap[b, kc]) - mrg) * nav0
            cashb = kc == 4 and int(cash[c]) * 10_000 < (int(cl.floor_bps[c]) + mrg) * nav0
            if not (unsuit or excluded or single or secb or clsb or cashb):
                cnt["bogus_cures"] += 1
        q[c, i] += side * n_
        cash[c] -= side * n_ * ep + fee_
        post, _, _ = _severities(pol, uni, cl, sec_members, cls_members, notexempt, q[c], px, cash[c], c, b)
        if q[c, i] < 0:
            cnt["short_sells"] += 1
        if kind != KIND_CURE:
            turn[c] = turn.get(c, 0) + n_ * p
            if turn[c] * 10_000 > pol.turnover_cap_bps * nav0:
                cnt["turnover_breaches"] += 1
        # exact severity comparison, pre vs post, per constraint. Ordinary fills: every violation. Genuine cures: the
        # violations of the groups they trade (others move by execution friction alone, which cannot be avoided).
        scope = cure_scope(kind, side, pre.keys(), unsuit, excluded, i, sec, kc)
        worse, fr = cure_worsening(pre, post, scope)
        cnt["worsened_breaches"] += worse
        friction_incs += fr
        if side > 0:                  # a buy may not leave ANY limit touching its own instrument breached, even if it was before
            own = {("S", i), ("K", kc), ("C",)} | ({("X", sec)} if sec >= 0 else set())
            cnt["trade_breaches"] += int(any(key in own for key in post))
    out.update(cnt)
    out["cure_friction_increases"] = friction_incs   # genuine cures that nudged an unrelated, pre-existing violation (friction only)

    # ---------- D. end-of-day exceedances (vectorised) - PASSIVE, reported against the remediation SLA
    sl = slice(WARMUP, T)
    qq = res.hist_qty[sl].astype(np.int64)
    pxs = md.px[sl]
    V = qq * pxs[:, None, :]
    nav = res.hist_cash[sl] + V.sum(axis=2)
    b = cl.band[sl] - 1
    sec_oh = np.zeros((N, S), dtype=np.int64)
    cls_oh = np.zeros((N, K), dtype=np.int64)
    for i in range(N):
        if sec_of[i] >= 0:
            sec_oh[i, sec_of[i]] = 1
        cls_oh[i, cls_of[i]] = 1
    held = qq > 0
    sec_c = np.clip(sec_of, 0, S - 1)
    e_unsuit = (held & (md.rating[sl][:, None, :] > pol.max_rating[b][:, :, None])).any(axis=2)
    e_excl = (held & (sec_of >= 0)[None, None, :] & cl.excl[sl][:, :, sec_c]).any(axis=2)
    e_single = ((~pol.exempt[cls_of])[None, None, :] &
                (V * 10_000 > pol.single_cap[b][:, :, None] * nav[:, :, None])).any(axis=2)
    e_sector = ((V @ sec_oh) * 10_000 > pol.sector_cap[b][:, :, None] * nav[:, :, None]).any(axis=2)
    e_class = ((V @ cls_oh) * 10_000 > pol.class_cap[b] * nav[:, :, None]).any(axis=2)
    e_cash = (res.hist_cash[sl] * 10_000 < cl.floor_bps[None, :] * nav) | (res.hist_cash[sl] < 0)
    e_short = (qq < 0).any(axis=2)
    kinds = dict(unsuitable=e_unsuit, excluded=e_excl, single_name=e_single, sector=e_sector, class_cap=e_class,
                 cash_floor=e_cash, short=e_short)
    anyv = np.zeros_like(e_cash)
    for m in kinds.values():
        anyv |= m
    out["eod_exceedances"] = {k: int(m.sum()) for k, m in kinds.items()}
    out["eod_client_days"] = int(anyv.sum())
    # A position that is halted / has a bad tick cannot be sold: days on which NONE of the offending positions is
    # tradable PAUSE the remediation clock (still counted in the raw latency, reported as halt_blocked_client_days).
    tr = md.tradable[sl][:, None, :]
    sec_viol = (V @ sec_oh) * 10_000 > pol.sector_cap[b][:, :, None] * nav[:, :, None]
    cls_viol = (V @ cls_oh) * 10_000 > pol.class_cap[b] * nav[:, :, None]
    offenders = {
        "unsuitable": held & (md.rating[sl][:, None, :] > pol.max_rating[b][:, :, None]),
        "excluded": held & (sec_of >= 0)[None, None, :] & cl.excl[sl][:, :, sec_c],
        "single_name": held & (~pol.exempt[cls_of])[None, None, :] &
                       (V * 10_000 > pol.single_cap[b][:, :, None] * nav[:, :, None]),
        "sector": held & (sec_of >= 0)[None, None, :] & sec_viol[:, :, sec_c],
        "class_cap": held & cls_viol[:, :, cls_of],
        "cash_floor": held & (cls_of == 4)[None, None, :],        # shortfall is cured by selling the liquid fund
    }
    pauses = {name: kinds[name] & ~(off & tr).any(axis=2) for name, off in offenders.items()}
    out["halt_blocked_client_days"] = int(np.any(np.stack(list(pauses.values())), axis=0).sum())
    raw_ev, adj_ev, open_adj = cure_events(kinds, pauses)
    out["cure_events"] = len(raw_ev)
    out["max_cure_latency_raw_days"] = int(max(raw_ev)) if raw_ev else 0
    out["max_cure_latency_days"] = int(max(adj_ev)) if adj_ev else 0
    out["mean_cure_latency_days"] = round(float(np.mean(adj_ev)), 2) if adj_ev else 0.0
    out["open_events_at_end"] = len(open_adj)                 # unresolved at the horizon (never silently dropped)
    out["max_open_age_days"] = int(max(open_adj)) if open_adj else 0
    out["eod_daily"] = anyv.sum(axis=1).tolist()
    out["clients_affected"] = int(anyv.any(axis=0).sum())

    active = sum(cnt[k] for k in ("unsuitable_trades", "trade_breaches", "worsened_breaches", "short_sells",
                                  "turnover_breaches", "bogus_cures", "liquidity_breaches", "price_breaches"))
    out["active_breaches"] = int(active)
    integrity = (out["chain_ok"] and out["reconcile_ok"] and out["decision_mismatches"] == 0
                 and out["kind_mismatches"] == 0 and out["duplicate_decisions"] == 0
                 and out["approved_without_fill"] == 0 and cnt["price_recompute_mismatches"] == 0)
    out["exec_invariants_ok"] = bool(integrity and active == 0)
    out["cure_sla_days"] = CURE_SLA_DAYS
    out["cure_sla_ok"] = bool(out["max_cure_latency_days"] <= CURE_SLA_DAYS and out["max_open_age_days"] <= CURE_SLA_DAYS)
    out["ok"] = out["exec_invariants_ok"]
    return out
