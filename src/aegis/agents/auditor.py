"""Auditor: second line of defence. Re-checks the finished ledger with code that shares NOTHING with the gate except the
policy numbers and the raw market/mandate arrays (differential verification: two independent implementations of the rules).

  A. hash chain + full replay reconciliation (ledger -> holdings/cash == what the engine says it holds, to the paisa)
  B. authorisation: every fill traces to a gate decision that approved at least that quantity
  C. trade-level: every fill, replayed in order, against every rule on the exact post-trade portfolio   (ACTIVE breaches)
  D. end-of-day: every client-day against every hard limit                                              (PASSIVE exceedances)
"""
from __future__ import annotations

import numpy as np

from ..core import KIND_CURE, chain_head
from ..market import S, WARMUP
from ..policy import K


def audit(res) -> dict:
    pol, uni, md, cl = res.pol, res.uni, res.md, res.cl
    A = res.ledger.arrays()
    T, C, N = res.T, cl.n, uni.n
    out: dict = {"n_fills": int(len(A["seq"]))}

    # ---------- A. chain + replay
    out["chain_ok"] = chain_head(A) == res.ledger.hexhead()
    dq = np.zeros((T, C, N), dtype=np.int64)
    dc = np.zeros((T, C), dtype=np.int64)
    if out["n_fills"]:
        np.add.at(dq, (A["day"], A["client"], A["instr"]), A["side"] * A["qty"])
        np.add.at(dc, (A["day"], A["client"]), -(A["side"] * A["qty"] * A["px"] + A["fee"]))
    q_re = np.cumsum(dq, axis=0)
    c_re = cl.cash0[None, :] + np.cumsum(dc, axis=0)
    out["reconcile_ok"] = bool((q_re == res.hist_qty).all() and (c_re == res.hist_cash).all())

    # ---------- B. authorisation (decision log: id, day, client, instr, side, req, approved, bits, status, kind, origin, ref)
    dec = np.array([(d[2], d[3], d[4], d[6], d[11]) for d in res.decisions], dtype=np.int64).reshape(-1, 5)
    ids = A["decision"]
    if len(ids):
        d = dec[ids]
        bad = (d[:, 0] != A["client"]) | (d[:, 1] != A["instr"]) | (d[:, 2] != A["side"]) | (d[:, 3] != A["qty"])
        out["unauthorized_fills"] = int(bad.sum())
        ref = d[:, 4]
    else:
        out["unauthorized_fills"] = 0
        ref = np.zeros(0, dtype=np.int64)

    # ---------- C. trade-level replay (independent re-implementation of the rules; EVERY fill, BOTH sides)
    q = np.zeros((C, N), dtype=np.int64)
    cash = cl.cash0.astype(np.int64).copy()
    cnt = dict(unsuitable_trades=0, trade_breaches=0, short_sells=0, turnover_breaches=0, bogus_cures=0,
               liquidity_breaches=0, price_breaches=0)
    sec_of, cls_of = uni.sector, uni.cls
    sec_members = [np.flatnonzero(sec_of == s) for s in range(S)]
    cls_members = [np.flatnonzero(cls_of == k) for k in range(K)]
    notexempt = ~pol.exempt[cls_of]
    mrg = pol.margin_bps

    def flags(qrow, px, cash_, c, b):
        v = qrow * px
        nav_ = int(cash_) + int(v.sum())
        sg = notexempt & (v * 10_000 > int(pol.single_cap[b]) * nav_)
        sc_ = np.array([int(v[m].sum()) * 10_000 > int(pol.sector_cap[b]) * nav_ for m in sec_members])
        cc_ = np.array([int(v[m].sum()) * 10_000 > int(pol.class_cap[b, k]) * nav_ for k, m in enumerate(cls_members)])
        cb = int(cash_) < 0 or nav_ <= 0 or int(cash_) * 10_000 < int(cl.floor_bps[c]) * nav_
        return sg, sc_, cc_, cb, v, nav_

    cur_day, turn, shares = -1, {}, np.zeros(N, dtype=np.int64)
    for k in range(out["n_fills"]):
        t, c, i, side, n_, ep, fee_, kind = (int(A["day"][k]), int(A["client"][k]), int(A["instr"][k]),
                                             int(A["side"][k]), int(A["qty"][k]), int(A["px"][k]),
                                             int(A["fee"][k]), int(A["kind"][k]))
        if t != cur_day:
            cur_day, turn, shares = t, {}, np.zeros(N, dtype=np.int64)
        px = md.px[t]
        p, b, sec, kc = int(px[i]), int(cl.band[t, c]) - 1, int(sec_of[i]), int(cls_of[i])
        maxr = int(pol.max_rating[b])
        sg0, sc0, cc0, cb0, v0, nav0 = flags(q[c], px, cash[c], c, b)
        excluded = sec >= 0 and bool(cl.excl[t, c, sec])
        unsuit = int(md.rating[t, i]) > maxr
        if abs(ep - p) * 10_000 > 1000 * p or abs(int(ref[k]) - p) * 10_000 > pol.fat_finger_bps * p:
            cnt["price_breaches"] += 1                      # fill price or proposer's reference outside the band
        shares[i] += n_
        lim = pol.remediation_bps if kind == KIND_CURE else pol.participation_bps
        if shares[i] > int(md.adv[t, i]) * lim // 10_000:   # normal fills: 5% of ADV; genuine cures: separate 15% budget
            cnt["liquidity_breaches"] += 1
        if side > 0:
            if (not md.buy_ok[t, i]) or (not cl.kyc_ok[t, c]) or unsuit or excluded or cl.restricted[c, i]:
                cnt["unsuitable_trades"] += 1
        elif kind == KIND_CURE:       # a cure must be genuine: pre-trade the position was ineligible or past early-warning
            single = bool(notexempt[i]) and int(v0[i]) * 10_000 > (int(pol.single_cap[b]) - mrg) * nav0
            secb = sec >= 0 and int(v0[sec_members[sec]].sum()) * 10_000 > (int(pol.sector_cap[b]) - mrg) * nav0
            clsb = int(v0[cls_members[kc]].sum()) * 10_000 > (int(pol.class_cap[b, kc]) - mrg) * nav0
            cashb = kc == 4 and int(cash[c]) * 10_000 < (int(cl.floor_bps[c]) + mrg) * nav0
            if not (unsuit or excluded or single or secb or clsb or cashb):
                cnt["bogus_cures"] += 1
        q[c, i] += side * n_
        cash[c] -= side * n_ * ep + fee_
        sg1, sc1, cc1, cb1, v1, nav1 = flags(q[c], px, cash[c], c, b)
        if q[c, i] < 0:
            cnt["short_sells"] += 1
        if kind != KIND_CURE:
            turn[c] = turn.get(c, 0) + n_ * p
            if turn[c] * 10_000 > pol.turnover_cap_bps * nav0:
                cnt["turnover_breaches"] += 1
        new = bool((sg1 & ~sg0).any() or (sc1 & ~sc0).any() or (cc1 & ~cc0).any() or (cb1 and not cb0))
        own = False
        if side > 0:                  # a buy may not leave ANY limit touching its own instrument breached (even if it was before)
            own = bool(sg1[i]) or (sec >= 0 and bool(sc1[sec])) or bool(cc1[kc]) or cb1
        cnt["trade_breaches"] += int(new or own)
    out.update(cnt)

    # ---------- D. end-of-day exceedances (vectorised)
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
    events = []                                    # one event = one uninterrupted exceedance of one kind for one client
    for m in kinds.values():
        run = np.zeros(C, dtype=np.int64)
        for row in m:
            ended = (run > 0) & ~row
            events += run[ended].tolist()
            run = np.where(row, run + 1, 0)
        events += run[run > 0].tolist()
    out["cure_events"] = len(events)
    out["max_cure_latency_days"] = int(max(events)) if events else 0
    out["mean_cure_latency_days"] = round(float(np.mean(events)), 2) if events else 0.0
    out["clients_affected"] = int(anyv.any(axis=0).sum())
    active = sum(cnt[k] for k in ("unsuitable_trades", "trade_breaches", "short_sells", "turnover_breaches",
                                  "bogus_cures", "liquidity_breaches", "price_breaches"))
    out["active_breaches"] = int(active)
    out["ok"] = bool(out["chain_ok"] and out["reconcile_ok"] and out["unauthorized_fills"] == 0 and active == 0)
    return out
