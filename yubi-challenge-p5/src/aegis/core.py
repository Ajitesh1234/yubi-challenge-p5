"""Core primitives: integer money cost model, order/decision types, append-only hash-chained ledger, book."""
from __future__ import annotations

import hashlib
import struct
from typing import NamedTuple

import numpy as np

from .policy import Policy

KIND_REBAL, KIND_CURE, KIND_EXT = 0, 1, 2   # rebalance / cure (forced remediation) / external untrusted proposal


class Order(NamedTuple):
    client: int
    instr: int
    side: int        # +1 buy, -1 sell
    qty: int
    ref_px: int      # proposer's belief of the price (paise); used for the fat-finger check
    kind: int


class Decision(NamedTuple):
    approved: int
    bits: int        # bitmask of rules that bound or rejected the order
    exempt_all: bool  # True when the whole fill is a genuine cure (turnover-exempt)
    status: str      # APPROVED | TRIMMED | REJECTED


def exec_price(px: int, side: int, q: int, adv: int, pol: Policy) -> int:
    """Deterministic integer fill price: base slippage + linear impact in %ADV. Buys round up, sells round down."""
    slip = min(pol.base_slip_bps + (q * 100 * pol.impact_per_pct) // max(adv, 1), 1000)
    if side > 0:
        return max(1, -(-px * (10_000 + slip) // 10_000))
    return max(1, px * (10_000 - slip) // 10_000)


def fee(q: int, ep: int, pol: Policy) -> int:
    return -(-q * ep * pol.fee_bps // 10_000)


class Book:
    """All 50 client accounts as dense int64 arrays. Money = paise, quantity = whole units. No floats."""

    def __init__(self, cash0: np.ndarray, n_instr: int):
        self.qty = np.zeros((len(cash0), n_instr), dtype=np.int64)
        self.cash = cash0.astype(np.int64).copy()

    def fill(self, c: int, i: int, side: int, q: int, ep: int, fee_: int) -> None:
        self.qty[c, i] += side * q
        self.cash[c] -= side * q * ep + fee_


class Ledger:
    """Append-only; every row is chained: head_n = sha256(head_{n-1} || row_n). Replay must reproduce the head."""
    COLS = ("seq", "day", "client", "instr", "side", "qty", "px", "fee", "decision", "kind")

    def __init__(self) -> None:
        self.rows: list[tuple] = []
        self.head = b"\x00" * 32

    def append(self, day, c, i, side, q, px, fee_, dec_id, kind) -> None:
        row = (len(self.rows), day, c, i, side, q, px, fee_, dec_id, kind)
        self.head = hashlib.sha256(self.head + struct.pack("<10q", *row)).digest()
        self.rows.append(row)

    def hexhead(self) -> str:
        return self.head.hex()

    def arrays(self) -> dict[str, np.ndarray]:
        a = np.array(self.rows, dtype=np.int64).reshape(-1, 10)
        return {n: a[:, k] for k, n in enumerate(self.COLS)}


def chain_head(arrs: dict[str, np.ndarray]) -> str:
    """Independent recomputation of the hash chain from the column arrays (used by the auditor)."""
    h = b"\x00" * 32
    mat = np.stack([arrs[n] for n in Ledger.COLS], axis=1) if len(arrs["seq"]) else np.zeros((0, 10), np.int64)
    for row in mat:
        h = hashlib.sha256(h + struct.pack("<10q", *[int(x) for x in row])).digest()
    return h.hex()
