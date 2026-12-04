"""50 synthetic client mandates + a per-day timeline of mandate changes (downgrades, new exclusions, KYC expiry)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .market import S, SECTORS, WARMUP, Scenario, Universe


@dataclass
class Clients:
    n: int
    names: tuple
    cash0: np.ndarray        # [C] int64 paise
    band: np.ndarray         # [T,C] int64 (changes over time on downgrade events)
    excl: np.ndarray         # [T,C,S] bool excluded sectors
    kyc_ok: np.ndarray       # [T,C] bool
    restricted: np.ndarray   # [C,N] bool client-specific buy ban (e.g. employer stock)
    floor_bps: np.ndarray    # [C] int64 minimum cash ratio
    n_events: int = 0


def generate_clients(seed: int, n: int, T: int, sc: Scenario, uni: Universe) -> Clients:
    rng = np.random.default_rng(seed + 202)
    band0 = rng.choice(np.arange(1, 6), size=n, p=[0.16, 0.20, 0.28, 0.24, 0.12])
    cash0 = (np.exp(rng.uniform(np.log(1e6), np.log(3e7), size=n)) // 1000 * 1000 * 100).astype(np.int64)  # Rs 10L..3Cr
    floor = rng.choice([100, 200, 300, 500], size=n).astype(np.int64)
    excl0 = np.zeros((n, S), dtype=bool)
    for name, p in (("TOBACCO", 0.30), ("ENERGY", 0.20), ("METALS", 0.10)):
        excl0[rng.random(n) < p, SECTORS.index(name)] = True
    restricted = np.zeros((n, uni.n), dtype=bool)
    eq_idx = np.flatnonzero(uni.sector >= 0)
    for c in np.flatnonzero(rng.random(n) < 0.2):
        restricted[c, rng.choice(eq_idx, size=int(rng.integers(1, 3)), replace=False)] = True
    band = np.tile(band0, (T, 1)).astype(np.int64)
    excl = np.tile(excl0, (T, 1, 1))
    kyc = np.ones((T, n), dtype=bool)
    ev = 0
    if sc.mandate_churn:
        lo, hi = WARMUP + 20, max(T - 30, WARMUP + 21)
        for c in rng.permutation(n)[: int(0.30 * n)]:          # risk-profile downgrades
            d = int(rng.integers(lo, hi))
            band[d:, c] = max(1, band[d, c] - 1 - int(rng.integers(0, 2))); ev += 1
        for c in rng.permutation(n)[: int(0.20 * n)]:          # new ESG exclusions
            d = int(rng.integers(lo, hi))
            excl[d:, c, int(rng.integers(0, S))] = True; ev += 1
        for c in rng.permutation(n)[: max(1, int(0.10 * n))]:  # KYC expiry => no new buys
            kyc[int(rng.integers(lo, hi)):, c] = False; ev += 1
    return Clients(n, tuple(f"CL{c + 1:03d}" for c in range(n)), cash0, band, excl, kyc, restricted, floor, ev)
