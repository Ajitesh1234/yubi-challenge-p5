"""AlphaAgent (cross-sectional risk-adjusted momentum) and RegimeAgent (EWMA equity-vol stress detector).

Both read price history up to and INCLUDING day t only; tests mutate prices after t and assert outputs do not change.
"""
from __future__ import annotations

import numpy as np

from ..market import MarketData
from ..policy import Policy


class AlphaAgent:
    def __init__(self, md: MarketData, enabled: bool = True, lookback: int = 60, skip: int = 5):
        self.md, self.enabled, self.lb, self.skip = md, enabled, lookback, skip

    def scores(self, t: int) -> np.ndarray:
        n = self.md.px.shape[1]
        if not self.enabled or t < self.lb:
            return np.zeros(n)
        hist = self.md.px[t - self.lb: t + 1].astype(float)             # rows t-lb .. t  (never beyond t)
        lr = np.diff(np.log(hist), axis=0)
        vol = np.maximum(lr.std(axis=0), 1e-4) * np.sqrt(self.lb)
        mom = np.log(hist[-1 - self.skip] / hist[0])                    # 60d momentum skipping the latest week
        s = mom / vol
        s[~self.md.tradable[t]] = -5.0                                  # stale / halted names are never favoured
        return np.nan_to_num(s, nan=-5.0)


class RegimeAgent:
    """CALM/STRESS with hysteresis from the EWMA volatility of the equal-weight equity index."""

    def __init__(self, pol: Policy, enabled: bool = True, lam: float = 0.94):
        self.pol, self.enabled, self.lam = pol, enabled, lam
        self.var, self.stress, self.flipped = 0.0001, False, False

    def update(self, eq_ret: float) -> None:
        self.var = self.lam * self.var + (1 - self.lam) * eq_ret ** 2
        vol_bps = np.sqrt(self.var) * 10_000
        prev = self.stress
        if self.enabled:
            if not self.stress and vol_bps > self.pol.stress_vol_bps:
                self.stress = True
            elif self.stress and vol_bps < self.pol.calm_vol_bps:
                self.stress = False
        self.flipped = self.stress != prev

    @property
    def equity_scale(self) -> float:
        return self.pol.eq_stress_pct / 100.0 if self.stress else 1.0
