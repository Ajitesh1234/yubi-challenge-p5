"""ConstructionAgent: turns alpha scores + a client's mandate into target weights, then into trades.

No convex solver: strategic allocation by risk band (policy SAA), alpha tilt inside each asset class, and a
water-filling projection that provably respects every cap it is given (single-name, sector, class). It aims at SOFT
caps (85% of hard) so the gate and the cure planner almost never have anything to do on the construction path.
"""
from __future__ import annotations

import numpy as np

from ..clients import Clients
from ..market import S, MarketData, Universe
from ..policy import EQ, K, LIQ, Policy


def capped_alloc(raw: np.ndarray, total: float, cap: np.ndarray, groups=None, gcap=None, iters: int = 100):
    """Allocate `total` over names proportionally to `raw` s.t. w_i <= cap_i and sum_{i in g} w_i <= gcap_g.
    Returns (w, leftover). Invariant (property-tested): w <= cap, group sums <= gcap, sum(w) + leftover == total."""
    n = len(raw)
    w = np.zeros(n)
    active = (raw > 0) & (cap > 0)
    groups, gcap = groups or [], gcap or []
    for _ in range(iters):
        rem = total - w.sum()
        if rem <= 1e-12 or not active.any():
            break
        r = raw * active
        w2 = w + rem * r / r.sum()
        clipped = active & (w2 > cap)
        w2[clipped] = cap[clipped]
        for g, gc in zip(groups, gcap):
            sg = w2[g].sum()
            if sg > gc:
                w2[g] *= gc / sg
                clipped[g] = True
        w = w2
        if not clipped.any():
            break
        active &= ~clipped
    return w, total - w.sum()


def eligibility(pol: Policy, uni: Universe, md: MarketData, cl: Clients, t: int, c: int) -> np.ndarray:
    """Instruments client c may BUY on day t, from the pre-open information set:
    market status (halts / buy-bans) as of the close t-1, REFERENCE data effective at the day-t open (issuer ratings,
    mandate, KYC, exclusions, client bans). The gate re-derives everything from execution-time state."""
    if not cl.kyc_ok[t, c]:
        return np.zeros(uni.n, dtype=bool)
    b = cl.band[t, c] - 1
    e = md.buy_ok[t - 1] & (md.rating[t] <= pol.max_rating[b]) & ~cl.restricted[c]   # market state: previous close
    excl = (uni.sector >= 0) & cl.excl[t, c][np.clip(uni.sector, 0, S - 1)]
    return e & ~excl


def target_weights(pol: Policy, uni: Universe, band: int, elig: np.ndarray, scores: np.ndarray,
                   eq_scale: float, floor_bps: int) -> np.ndarray:
    b, w, pool = band - 1, np.zeros(uni.n), 0.0
    invest = 1.0 - (floor_bps + pol.cash_buffer_bps) / 1e4
    saa = pol.saa[b] / 1e4 * invest
    for k in range(K):
        tot = saa[k] * (eq_scale if k == EQ else 1.0)
        pool += saa[k] - tot
        tot_c = min(tot, pol.soft(int(pol.class_cap[b, k])) / 1e4)
        pool += tot - tot_c
        idx = np.flatnonzero(elig & (uni.cls == k))
        if tot_c <= 0 or len(idx) == 0:
            pool += tot_c
            continue
        s = scores[idx]
        z = np.clip((s - s.mean()) / (s.std() + 1e-9), -2, 2) if len(idx) > 1 else np.zeros(1)
        raw = np.exp(0.7 * z)
        cap = np.full(len(idx), 1.0 if pol.exempt[k] else pol.soft(int(pol.single_cap[b])) / 1e4)
        groups = gcap = None
        if k == EQ:
            secs = uni.sector[idx]
            groups = [np.flatnonzero(secs == s_) for s_ in np.unique(secs)]
            gcap = [pol.soft(int(pol.sector_cap[b])) / 1e4] * len(groups)
        wk, left = capped_alloc(raw, tot_c, cap, groups, gcap)
        w[idx] = wk
        pool += left
    liq = np.flatnonzero(elig & (uni.cls == LIQ))
    if pool > 0 and len(liq):
        room = max(pol.soft(int(pol.class_cap[b, LIQ])) / 1e4 - w[liq].sum(), 0.0)
        w[liq[0]] += min(pool, room)
    return w


def plan_trades(pol: Policy, w: np.ndarray, v: np.ndarray, nav: int, px: np.ndarray, held: np.ndarray,
                elig: np.ndarray, tradable: np.ndarray, cash: int, floor_bps: int):
    """Return (sells, buys) as lists of (instr, qty). Small deltas are ignored (drift band) to save costs, but the
    cash buffer is always restored (sell the biggest overweights) and buys never plan to spend below the cash buffer."""
    tgt = w * nav
    delta = tgt - v
    # drift band: ignore moves below min(3% of NAV, 50% of the position) so small target names still get established
    thr = np.maximum(pol.min_order_paise, np.minimum(pol.drift_bps * nav / 1e4, 0.5 * np.maximum(tgt, v)))
    sell = (delta <= -thr) | ((w == 0) & (held > 0) & (-delta >= pol.min_order_paise))
    sell &= (held > 0) & tradable
    sell_val = float(-delta[sell].sum())
    need = (floor_bps + pol.cash_buffer_bps) / 1e4 * nav - cash - sell_val
    if need > 0:                                       # cash buffer eroded by drift: trim largest overweights
        for i in np.argsort(delta):
            if need <= 0 or delta[i] >= -pol.min_order_paise:
                break
            if held[i] > 0 and tradable[i] and not sell[i]:
                sell[i] = True
                need += delta[i]
    sells = [(int(i), int(min(held[i], max(1, int(-delta[i] // px[i]))))) for i in np.flatnonzero(sell)]
    sell_val = float(-delta[sell].sum())
    budget = cash + sell_val - (floor_bps + pol.cash_buffer_bps // 2) / 1e4 * nav
    buy = (delta >= thr) & elig
    want = float(delta[buy].sum())
    scale = 1.0 if want <= max(budget, 0) or want <= 0 else max(budget, 0) / want
    buys = []
    for i in np.flatnonzero(buy):
        q = int(delta[i] * scale // px[i])
        if q > 0:
            buys.append((int(i), q))
    return sells, buys
