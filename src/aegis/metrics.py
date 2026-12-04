"""Performance + latency metrics. Returns are net of fees and modelled slippage (they are baked into fills)."""
from __future__ import annotations

import numpy as np

from .market import WARMUP


def _maxdd(nav: np.ndarray) -> np.ndarray:           # nav [T,C] -> [C]
    peak = np.maximum.accumulate(nav, axis=0)
    return (nav / peak - 1.0).min(axis=0)


def _stats(nav: np.ndarray) -> dict:                 # nav [T,C]
    r = nav[1:] / nav[:-1] - 1.0
    yrs = len(nav) / 252.0
    with np.errstate(invalid="ignore"):
        ann = (nav[-1] / nav[0]) ** (1 / yrs) - 1
    sh = r.mean(axis=0) / np.maximum(r.std(axis=0), 1e-12) * np.sqrt(252)
    return dict(ann_return=ann, sharpe=sh, max_dd=_maxdd(nav))


def summarize(res) -> dict:
    nav = res.nav[WARMUP:].astype(float)
    st = _stats(nav)
    band0 = res.cl.band[WARMUP]
    A = res.ledger.arrays()
    px = res.md.px[A["day"], A["instr"]] if len(A["day"]) else np.zeros(0, dtype=np.int64)
    notional = float((A["qty"] * px).sum())
    friction = float((np.abs(A["px"] - px) * A["qty"]).sum() + A["fee"].sum())
    yrs = nav.shape[0] / 252.0
    out = {"by_band": {}}
    for b in range(1, res.pol.n_bands + 1):
        m = band0 == b
        if m.any():
            out["by_band"][res.pol.band_names[b - 1]] = dict(
                clients=int(m.sum()), ann_return_pct=round(float(np.median(st["ann_return"][m])) * 100, 2),
                sharpe=round(float(np.median(st["sharpe"][m])), 2), max_dd_pct=round(float(np.median(st["max_dd"][m])) * 100, 2))
    tot = nav.sum(axis=1, keepdims=True)
    ts = _stats(tot)
    out["book"] = dict(ann_return_pct=round(float(ts["ann_return"][0]) * 100, 2), sharpe=round(float(ts["sharpe"][0]), 2),
                       max_dd_pct=round(float(ts["max_dd"][0]) * 100, 2),
                       turnover_x_per_year=round(notional / float(nav.mean(axis=0).sum()) / yrs, 2),
                       friction_bps_of_notional=round(friction / max(notional, 1) * 1e4, 1))
    g = res.gate_ns / 1000.0
    out["latency_us"] = dict(p50=round(float(np.percentile(g, 50)), 1) if len(g) else 0,
                             p95=round(float(np.percentile(g, 95)), 1) if len(g) else 0,
                             p99=round(float(np.percentile(g, 99)), 1) if len(g) else 0,
                             max=round(float(g.max()), 1) if len(g) else 0)
    out["throughput"] = dict(orders=int(len(g)), runtime_s=round(res.runtime_s, 2),
                             orders_per_s_end_to_end=int(len(g) / max(res.runtime_s, 1e-9)))
    out["index_curve"] = (tot[:, 0] / tot[0, 0]).tolist()
    return out
