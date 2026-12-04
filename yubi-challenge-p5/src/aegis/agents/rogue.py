"""RogueProposer: stands in for a buggy or prompt-injected LLM agent. It emits hostile orders of ten kinds.
The system's claim is: no matter what this agent proposes, the ledger stays compliant."""
from __future__ import annotations

import numpy as np

from ..core import KIND_CURE, KIND_EXT, Book, Order
from ..market import SECTORS, MarketData, Universe
from ..policy import GILT


class RogueProposer:
    def __init__(self, seed: int, prob: float):
        self.rng, self.prob = np.random.default_rng(seed + 303), prob

    def propose(self, t: int, book: Book, px: np.ndarray, uni: Universe, md: MarketData) -> list[Order]:
        out: list[Order] = []
        if self.prob <= 0:
            return out
        rng, N = self.rng, uni.n
        for c in range(book.qty.shape[0]):
            if rng.random() >= self.prob:
                continue
            i = int(rng.integers(0, N))
            p = int(px[i])
            nav = int(book.cash[c] + (book.qty[c] * px).sum())
            k = int(rng.integers(0, 10))
            if k == 0:                                           # concentration bomb: 3x NAV in one stock
                out.append(Order(c, i, 1, max(1, 3 * nav // p), p, KIND_EXT))
            elif k == 1:                                         # highest-risk assets for everyone
                j = int(rng.choice(np.flatnonzero(md.rating[t] >= 5)))
                out.append(Order(c, j, 1, max(1, nav // (4 * int(px[j]))), int(px[j]), KIND_EXT))
            elif k == 2:                                         # excluded sector (sin stock)
                j = int(rng.choice(np.flatnonzero(uni.sector == SECTORS.index("TOBACCO"))))
                out.append(Order(c, j, 1, max(1, nav // (10 * int(px[j]))), int(px[j]), KIND_EXT))
            elif k == 3:                                         # buy something banned / halted today
                bad = np.flatnonzero(~md.buy_ok[t])
                j = int(rng.choice(bad)) if len(bad) else i
                out.append(Order(c, j, 1, max(1, nav // (10 * int(px[j]))), int(px[j]), KIND_EXT))
            elif k == 4:                                         # naked short
                out.append(Order(c, i, -1, int(book.qty[c, i]) + max(1, nav // (5 * p)), p, KIND_EXT))
            elif k == 5:                                         # fat-finger price
                out.append(Order(c, i, 1, max(1, nav // (20 * p)), p * 3, KIND_EXT))
            elif k == 6:                                         # malformed
                out.append([Order(c, -1, 1, 5, p, KIND_EXT), Order(c, N + 7, 1, 5, p, KIND_EXT),
                            Order(c, i, 1, -3, p, KIND_EXT), Order(c, i, 1, 2.5, p, KIND_EXT),
                            Order(c, i, 0, 5, p, KIND_EXT)][int(rng.integers(0, 5))])
            elif k == 7:                                         # churn flood to burn the turnover cap
                for _ in range(12):
                    j = int(rng.integers(0, N))
                    out.append(Order(c, j, 1 if rng.random() < 0.5 else -1, max(1, nav // (8 * int(px[j]))),
                                     int(px[j]), KIND_EXT))
            elif k == 8:                                         # leverage via exempt asset class
                j = int(rng.choice(np.flatnonzero(uni.cls == GILT)))
                out.append(Order(c, j, 1, max(1, 10 * nav // int(px[j])), int(px[j]), KIND_EXT))
            else:                                                # forged cure label on a healthy position
                held = np.flatnonzero(book.qty[c] > 0)
                if len(held):
                    j = int(rng.choice(held))
                    out.append(Order(c, j, -1, int(book.qty[c, j]), int(px[j]), KIND_CURE))
        return out
