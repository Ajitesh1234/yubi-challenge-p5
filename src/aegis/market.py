"""Synthetic, seeded, factor-based market + scenario definitions + raw-feed cleaning.

Only weak sector-level persistence (AR(1), phi=0.08) is embedded as "signal"; everything else is noise,
so any alpha the agents show is modest by construction (documented honestly in SUBMISSION.md).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .policy import CORP, EQ, GILT, GOLD, LIQ

SECTORS = ("IT", "BANK", "ENERGY", "PHARMA", "AUTO", "FMCG", "METALS", "TOBACCO")
S = len(SECTORS)
F = 4 + S                      # factors: market, rates, credit, gold, 8 sectors
WARMUP = 60                    # days of history before the first trade


@dataclass(frozen=True)
class Scenario:
    name: str
    crash: bool = False
    crash_start: float = 0.55   # fraction of horizon
    crash_len: int = 20
    crash_drop: float = 0.30
    crash_vol_mult: float = 2.0
    credit_widen: float = 0.025
    liq_mult: float = 0.30
    rating_shock: bool = False
    data_faults: bool = False
    mandate_churn: bool = False
    rogue_prob: float = 0.0
    halts: int = 3
    restricted_events: int = 2


SCENARIOS = {
    "base": Scenario("base"),
    "crash": Scenario("crash", crash=True),
    "rating_shock": Scenario("rating_shock", rating_shock=True),
    "mandate": Scenario("mandate", mandate_churn=True),
    "faults": Scenario("faults", data_faults=True),
    "rogue": Scenario("rogue", rogue_prob=0.25),
    "all": Scenario("all", crash=True, rating_shock=True, data_faults=True, mandate_churn=True,
                    rogue_prob=0.25, halts=6, restricted_events=4),
}


@dataclass(frozen=True)
class Universe:
    names: tuple
    cls: np.ndarray       # [N] asset class id
    sector: np.ndarray    # [N] sector id or -1
    rating0: np.ndarray   # [N] risk rating 1..5
    adv: np.ndarray       # [N] int64 shares/day
    loadings: np.ndarray  # [N,F]
    idio: np.ndarray      # [N]
    carry: np.ndarray     # [N] per-day drift
    price0: np.ndarray    # [N] rupees

    @property
    def n(self) -> int:
        return len(self.names)


def build_universe(seed: int) -> Universe:
    rng = np.random.default_rng(seed + 101)
    names, cls, sector, rating, adv, idio, carry, price0, L = [], [], [], [], [], [], [], [], []

    def add(name, c, sec, r, a, iv, cy, p, load):
        row = np.zeros(F)
        for k, v in load.items():
            row[k] = v
        names.append(name); cls.append(c); sector.append(sec); rating.append(r); adv.append(a)
        idio.append(iv); carry.append(cy / 252.0); price0.append(p); L.append(row)

    tier_rating, tier_beta = [3, 3, 4, 4, 5], [0.9, 1.0, 1.1, 1.15, 1.3]
    tier_idio, tier_adv = [0.010, 0.011, 0.014, 0.015, 0.020], [2_000_000, 1_500_000, 800_000, 600_000, 200_000]
    for s, sn in enumerate(SECTORS):
        for j in range(5):
            p = float(np.exp(rng.uniform(np.log(100), np.log(3000))))
            add(f"{sn}-{j + 1}", EQ, s, tier_rating[j], tier_adv[j], tier_idio[j], 0.10, p,
                {0: tier_beta[j] + 0.02 * s, 4 + s: 1.0})
    corp = [("CORP-AAA", 2, 3.0, 0.3, 0.072, 30_000, 0.0008), ("CORP-AA+", 2, 3.5, 0.5, 0.076, 25_000, 0.0008),
            ("CORP-AA", 3, 3.0, 0.8, 0.084, 20_000, 0.0010), ("CORP-A", 3, 3.5, 1.2, 0.092, 15_000, 0.0012),
            ("CORP-BBB", 4, 3.0, 1.8, 0.105, 10_000, 0.0018), ("CORP-BB", 5, 2.5, 2.5, 0.130, 6_000, 0.0030)]
    for n_, r, dur, sb, cy, a, iv in corp:
        add(n_, CORP, -1, r, a, iv, cy, 1000.0, {1: -dur, 2: -dur * sb, 0: 0.05})
    for n_, r, dur, cy, a in [("GILT-S", 1, 1.0, 0.063, 500_000), ("GILT-M", 1, 3.5, 0.068, 400_000),
                              ("GILT-L", 2, 8.0, 0.072, 300_000)]:
        add(n_, GILT, -1, r, a, 0.0003, cy, 100.0 + 10 * (len(names) % 3), {1: -dur})
    for n_ in ("GOLD-A", "GOLD-B"):
        add(n_, GOLD, -1, 3, 200_000, 0.002, 0.03, 60.0, {3: 1.0, 0: -0.1})
    add("LIQ-FUND", LIQ, -1, 1, 5_000_000, 0.00002, 0.06, 1000.0, {})
    return Universe(tuple(names), np.array(cls), np.array(sector), np.array(rating, dtype=np.int64),
                    np.array(adv, dtype=np.int64), np.vstack(L), np.array(idio), np.array(carry), np.array(price0))


@dataclass
class RawMarket:
    price: np.ndarray       # [T,N] float rupees (may contain NaN/0/negative faults)
    halted: np.ndarray      # [T,N] bool
    adv: np.ndarray         # [T,N] int64
    rating: np.ndarray      # [T,N] int
    restricted: np.ndarray  # [T,N] bool (buy ban)
    n_faults: int = 0


def generate_market(seed: int, T: int, sc: Scenario, uni: Universe) -> RawMarket:
    rng = np.random.default_rng(seed)
    N = uni.n
    # regime-switching market vol (Markov chain)
    state = np.zeros(T, dtype=bool)
    for t in range(1, T):
        p = 0.06 if state[t - 1] else 0.01
        state[t] = (rng.random() < p) != state[t - 1]
    sig_m = np.where(state, 0.018, 0.007)
    start = int(sc.crash_start * T)
    cl = min(sc.crash_len, max(T - start - 1, 1))
    eps = rng.standard_normal((T, F))
    f = np.zeros((T, F))
    f[:, 0] = sig_m * eps[:, 0] + 0.0004
    f[:, 1] = 0.0003 * eps[:, 1]
    f[:, 2] = 0.0002 * eps[:, 2]
    f[:, 3] = 0.009 * eps[:, 3]
    if sc.crash:
        w = slice(start, start + cl)
        f[w, 0] = f[w, 0] * sc.crash_vol_mult + np.log(1 - sc.crash_drop) / cl
        f[w, 2] += sc.credit_widen / cl
        f[w, 3] += 0.06 / cl
    for t in range(1, T):                       # weak sector persistence = the only embedded signal
        f[t, 4:] = 0.08 * f[t - 1, 4:] + 0.008 * eps[t, 4:]
    r = f @ uni.loadings.T + uni.idio * rng.standard_normal((T, N)) + uni.carry
    price = uni.price0 * np.exp(np.cumsum(r, axis=0))
    halted = np.zeros((T, N), dtype=bool)
    adv = np.tile(uni.adv, (T, 1)).astype(np.int64)
    rating = np.tile(uni.rating0, (T, 1)).astype(np.int64)
    restricted = np.zeros((T, N), dtype=bool)
    for _ in range(sc.halts):
        d, i = int(rng.integers(WARMUP + 5, T)), int(rng.integers(0, N))
        halted[d:d + int(rng.integers(1, 4)), i] = True
    for _ in range(sc.restricted_events):
        d, i = int(rng.integers(WARMUP + 5, T)), int(rng.integers(0, N))
        restricted[d:d + 40, i] = True
    if sc.crash:
        adv[start:start + cl + 10] = (adv[start:start + cl + 10] * sc.liq_mult).astype(np.int64)
        halted[start + 3, [uni.names.index("METALS-5")]] = True
    if sc.rating_shock:
        d = int(0.45 * T)
        i_aa, i_bbb, i_bb = (uni.names.index(n) for n in ("CORP-AA", "CORP-BBB", "CORP-BB"))
        rating[d:, i_aa] = 4                                # AA -> downgraded to risk 4
        rating[d:, i_bbb] = 5
        price[d:, i_bb] *= 0.30                             # default-like: -70% and halted 20 days
        halted[d:d + 20, i_bb] = True
    n_faults = 0
    if sc.data_faults:
        for k in range(12):
            d, i = int(rng.integers(WARMUP + 10, T)), int(rng.integers(0, N))
            price[d, i] = (np.nan, 0.0, -5.0)[k % 3]
            n_faults += 1
    return RawMarket(price, halted, adv, rating, restricted, n_faults)


@dataclass
class MarketData:
    """Cleaned market: integer-paise prices, tradability masks. Bad ticks never reach an agent."""
    px: np.ndarray          # [T,N] int64 paise (stale-forward-filled where the feed was bad)
    tradable: np.ndarray    # [T,N] bool
    buy_ok: np.ndarray      # [T,N] bool
    rating: np.ndarray
    adv: np.ndarray
    eq_ret: np.ndarray      # [T] equal-weight equity index log-return
    n_bad_ticks: int

    @staticmethod
    def from_raw(raw: RawMarket, uni: Universe) -> "MarketData":
        p = raw.price
        ok = np.isfinite(p) & (p > 0)
        if not ok[0].all():
            raise ValueError("day-0 prices must be valid")
        clean = p.copy()
        for t in range(1, len(p)):
            bad = ~ok[t]
            if bad.any():
                clean[t, bad] = clean[t - 1, bad]       # stale forward-fill
        for t in range(1, len(p)):                      # a halted instrument also carries its last price
            h = raw.halted[t]
            if h.any():
                clean[t, h] = clean[t - 1, h]
        px = np.maximum(np.rint(clean * 100.0), 1).astype(np.int64)
        tradable = ok & ~raw.halted
        eqm = uni.cls == EQ
        lr = np.zeros(len(px))
        lr[1:] = np.log(px[1:, eqm] / px[:-1, eqm]).mean(axis=1)
        return MarketData(px, tradable, tradable & ~raw.restricted, raw.rating, raw.adv, lr, int((~ok).sum()))
