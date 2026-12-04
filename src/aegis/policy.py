"""Policy-as-data. Loaded from config/policy.yaml, validated, and hashed (the digest is stamped on every run)."""
from __future__ import annotations

import hashlib
import os
import pathlib
from dataclasses import dataclass, replace

import numpy as np
import yaml

CLASSES = ("EQ", "CORP", "GILT", "GOLD", "LIQ")
CLS = {n: i for i, n in enumerate(CLASSES)}
K = len(CLASSES)
EQ, CORP, GILT, GOLD, LIQ = range(5)

DEFAULT_PATH = pathlib.Path(__file__).resolve().parents[2] / "config" / "policy.yaml"


@dataclass(frozen=True)
class Policy:
    version: str
    digest: str          # short, for display
    digest_full: str     # full SHA-256 of the policy file content
    n_bands: int
    band_names: tuple
    max_rating: np.ndarray       # [B]
    single_cap: np.ndarray       # [B] bps
    sector_cap: np.ndarray       # [B] bps
    class_cap: np.ndarray        # [B,K] bps
    saa: np.ndarray              # [B,K] bps
    exempt: np.ndarray           # [K] bool, classes exempt from single-name cap
    turnover_cap_bps: int
    participation_bps: int
    remediation_bps: int
    fat_finger_bps: int
    min_order_paise: int
    rebalance_every: int
    drift_bps: int
    soft_pct: int
    margin_bps: int
    cash_buffer_bps: int
    fee_bps: int
    base_slip_bps: int
    impact_per_pct: int
    stress_vol_bps: int
    calm_vol_bps: int
    eq_stress_pct: int

    @staticmethod
    def from_dict(d: dict) -> "Policy":
        g, bands = d["global"], d["bands"]
        keys = sorted(bands)
        B = len(keys)
        if keys != list(range(1, B + 1)):
            raise ValueError("bands must be numbered 1..B")
        arr = lambda f: np.array([bands[b][f] for b in keys], dtype=np.int64)
        mat = lambda f: np.array([[bands[b][f][c] for c in CLASSES] for b in keys], dtype=np.int64)
        exempt = np.zeros(K, dtype=bool)
        for c in g["single_name_exempt_classes"]:
            exempt[CLS[c]] = True
        full = hashlib.sha256(yaml.safe_dump(d, sort_keys=True).encode()).hexdigest()
        pol = Policy(
            version=str(d["version"]), digest=full[:12], digest_full=full, n_bands=B,
            band_names=tuple(bands[b]["name"] for b in keys),
            max_rating=arr("max_risk_rating"), single_cap=arr("single_cap_bps"),
            sector_cap=arr("sector_cap_bps"), class_cap=mat("class_cap_bps"), saa=mat("saa_bps"),
            exempt=exempt, turnover_cap_bps=g["turnover_cap_bps"], participation_bps=g["participation_bps"],
            remediation_bps=g["remediation_participation_bps"], fat_finger_bps=g["fat_finger_bps"],
            min_order_paise=g["min_order_paise"], rebalance_every=g["rebalance_every_days"],
            drift_bps=g["drift_trigger_bps"], soft_pct=g["soft_ratio_pct"], margin_bps=g["gate_margin_bps"],
            cash_buffer_bps=g["cash_buffer_bps"], fee_bps=g["fee_bps"], base_slip_bps=g["base_slip_bps"],
            impact_per_pct=g["impact_bps_per_adv_pct"], stress_vol_bps=g["stress_vol_bps"],
            calm_vol_bps=g["calm_vol_bps"], eq_stress_pct=g["equity_stress_scale_pct"])
        pol.validate()
        return pol

    def validate(self) -> None:
        if not (self.saa.sum(axis=1) == 10_000).all():
            raise ValueError("each band's saa_bps must sum to 10000")
        if (self.saa > self.class_cap).any():
            raise ValueError("saa_bps must not exceed class_cap_bps")
        if not (0 < self.soft_pct <= 100) or self.margin_bps < 0:
            raise ValueError("bad soft_ratio_pct / gate_margin_bps")

    def soft(self, bps):
        """Soft (construction / cure target) level for a hard cap given in bps."""
        return bps * self.soft_pct // 100

    def with_overrides(self, **kw) -> "Policy":
        return replace(self, **kw)


def load_policy(path: str | os.PathLike | None = None) -> Policy:
    p = pathlib.Path(path or os.environ.get("AEGIS_POLICY") or DEFAULT_PATH)
    with open(p, "r", encoding="utf-8") as fh:
        return Policy.from_dict(yaml.safe_load(fh))
