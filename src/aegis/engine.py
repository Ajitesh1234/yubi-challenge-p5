"""Orchestrator. One deterministic daily loop; agents talk through typed Orders; only the gate can touch the book.

Timeline of day t (explicit information and execution model):
  pre-open   Planners see MARKET data through the close of day t-1 only (prices, halts, buy-bans, ADV, holdings and NAV
             marked at t-1) plus REFERENCE data effective at the day-t open (mandates, KYC, exclusions, client bans,
             issuer ratings). Alpha and regime read history through t-1. The cure planner flags breaches from the t-1
             marks (or ineligibility from reference data) and sizes its sells from the t-1 marks.
  session    Every order (rebalance, cure, untrusted) goes through the ComplianceGate, which evaluates the EXECUTION-time
             state (day-t price, halt, liquidity) and fills at day t's price with modelled fees and slippage.
  close t    Positions are marked at day t's close. A breach that first appears here is queued for day t+1; it is never
             remediated at the same close that revealed it. Passive exceedances are therefore possible for at most the
             cure latency and are audited against the cure SLA (separately from execution invariants).
"""
from __future__ import annotations

import time
from typing import Callable
from dataclasses import dataclass, field

import numpy as np

from .agents.compliance import CASH_FLOOR, LIQUIDITY, TURNOVER, ComplianceGate
from .agents.construction import eligibility, plan_trades, target_weights
from .agents.rogue import RogueProposer
from .agents.signals import AlphaAgent, RegimeAgent
from .clients import Clients, generate_clients
from .core import KIND_CURE, KIND_REBAL, Book, Ledger, Order, exec_price, fee
from .market import SCENARIOS, WARMUP, MarketData, Universe, build_universe, generate_market
from .policy import Policy, load_policy


def prorate(orders: list, budget: np.ndarray):
    """Fair (pro-rata) split of a shared per-instrument share budget. Returns (orders, clients_that_were_cut, used)."""
    dem = np.zeros_like(budget)
    for o in orders:
        dem[o.instr] += o.qty
    out, cut = [], set()
    used = np.zeros_like(budget)
    for o in orders:
        d, b = int(dem[o.instr]), int(max(budget[o.instr], 0))
        q = o.qty if d <= b else (o.qty * b) // d
        if q < o.qty:
            cut.add(o.client)
        if q > 0:
            out.append(o._replace(qty=int(q)))
            used[o.instr] += q
    return out, cut, used


@dataclass
class RunResult:
    seed: int
    scenario: str
    T: int
    pol: Policy
    uni: Universe
    md: MarketData
    cl: Clients
    ledger: Ledger
    decisions: list
    nav: np.ndarray            # [T,C] int64 paise, end of day
    hist_qty: np.ndarray       # [T,C,N] int32 end of day
    hist_cash: np.ndarray      # [T,C] int64
    gate_ns: np.ndarray
    runtime_s: float
    proposals: dict = field(default_factory=dict)   # day -> rebalance proposals handed to the gate (causality tests)
    cure_proposals: dict = field(default_factory=dict)
    flags: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)


def run_simulation(seed: int = 7, n_clients: int = 50, T: int = 504, scenario: str = "base",
                   pol: Policy | None = None, gate: bool = True, alpha: bool = True, regime: bool = True,
                   rogue_prob: float | None = None, raw_hook: Callable | None = None,
                   cl_hook: Callable | None = None) -> RunResult:
    t_start = time.perf_counter()
    pol = pol or load_policy()
    sc = SCENARIOS[scenario]
    uni = build_universe(seed)
    raw = generate_market(seed, T, sc, uni)
    if raw_hook is not None:                           # test hook: perturb the raw feed (e.g. one day's prices)
        raw_hook(raw)
    md = MarketData.from_raw(raw, uni)
    cl = generate_clients(seed, n_clients, T, sc, uni)
    if cl_hook is not None:                            # test hook: perturb mandates / KYC / exclusions
        cl_hook(cl)
    C, N = n_clients, uni.n
    book = Book(cl.cash0, N)
    g = ComplianceGate(pol, uni, cl, md, book, enabled=gate)
    ledger = Ledger()
    alpha_ag, regime_ag = AlphaAgent(md, alpha), RegimeAgent(pol, regime)
    rogue_ag = RogueProposer(seed, sc.rogue_prob if rogue_prob is None else rogue_prob)
    mix = np.random.default_rng(seed + 404)           # decides where hostile orders are interleaved
    nav_h = np.zeros((T, C), dtype=np.int64)
    qty_h = np.zeros((T, C, N), dtype=np.int32)
    cash_h = np.zeros((T, C), dtype=np.int64)
    gate_ns: list[int] = []
    n_cure = n_rebal_orders = n_ext = 0
    retry: set[int] = set()
    proposals: dict[int, list] = {}
    cure_props: dict[int, list] = {}

    for t in range(T):
        if t > 0:
            regime_ag.update(float(md.eq_ret[t - 1]))     # regime knows returns through the PREVIOUS close only
        px = md.px[t]
        if t >= WARMUP:
            g.begin_day(t)
            # ---- TIMELINE of day t -----------------------------------------------------------------------------
            # pre-open  : planners (alpha, regime, construction, CURE) see market data through close t-1 only:
            #             prices, halts, buy-bans, ADV, holdings and NAV marked at t-1; plus REFERENCE data effective
            #             at the day-t open (mandates, KYC, exclusions, client bans, issuer ratings).
            # session   : orders -> ComplianceGate (execution-time state: day-t price/halt/liquidity) -> fills at day t
            # close t   : marks. A breach that first appears here is queued for day t+1 and is never "cured" at this
            #             same close.
            px0 = md.px[t - 1]
            v0 = book.qty * px0
            nav0 = book.cash + v0.sum(axis=1)
            cures: list[Order] = []
            cure_keys = set()
            for c in g.flagged_clients(px0):
                for i in np.flatnonzero(book.qty[c] > 0):
                    ex = g.cure_excess(int(c), int(i), v0[c], int(nav0[c]), px0)
                    if ex > 0 and md.tradable[t - 1, i]:
                        cures.append(Order(int(c), int(i), -1, ex, int(px0[i]), KIND_CURE))
                        cure_keys.add((int(c), int(i)))
            part = md.adv[t - 1] * pol.participation_bps // 10_000
            cures, _, cure_used = prorate(cures, md.adv[t - 1] * pol.remediation_bps // 10_000)
            n_cure += len(cures)
            cure_props[t] = [(o.client, o.instr, o.side, o.qty, o.ref_px) for o in cures]
            on_schedule = (t - WARMUP) % pol.rebalance_every == 0
            changed = (cl.band[t] != cl.band[t - 1]) | (cl.excl[t] != cl.excl[t - 1]).any(axis=1)
            who = sorted(range(C) if (on_schedule or regime_ag.flipped) else (set(np.flatnonzero(changed).tolist()) | retry))
            retry = set()
            sells: list[Order] = []
            buys: list[Order] = []
            if len(who):
                scores = alpha_ag.scores(t - 1)
                for c in who:
                    c = int(c)
                    if not cl.kyc_ok[t, c] or nav0[c] <= 0:
                        continue
                    elig = eligibility(pol, uni, md, cl, t, c)
                    w = target_weights(pol, uni, int(cl.band[t, c]), elig, scores, regime_ag.equity_scale,
                                       int(cl.floor_bps[c]))
                    s_, b_ = plan_trades(pol, w, v0[c], int(nav0[c]), px0, book.qty[c], elig, md.tradable[t - 1],
                                         int(book.cash[c]), int(cl.floor_bps[c]))
                    sells += [Order(c, i, -1, q, int(px0[i]), KIND_REBAL) for i, q in s_ if (c, i) not in cure_keys]
                    buys += [Order(c, i, 1, q, int(px0[i]), KIND_REBAL) for i, q in b_]
            sells, cut_s, used_s = prorate(sells, part - cure_used)
            buys, cut_b, _ = prorate(buys, part - cure_used - used_s)
            retry |= cut_s | cut_b
            proposals[t] = [(o.client, o.instr, o.side, o.qty, o.ref_px) for o in sells + buys]
            n_rebal_orders += len(sells) + len(buys)
            rot = lambda o: (o.client - t) % C           # rotating priority => no client is systematically first
            seq = [(o, 0) for o in sorted(cures, key=rot) + sorted(sells, key=rot) + sorted(buys, key=rot)]
            ext = rogue_ag.propose(t, book, px, uni, md)
            n_ext += len(ext)
            for o in ext:
                seq.insert(int(mix.integers(0, len(seq) + 1)), (o, 1))
            for o, origin in seq:
                t0 = time.perf_counter_ns()
                dec = g.review(o, origin)
                gate_ns.append(time.perf_counter_ns() - t0)
                if dec.approved > 0:
                    i, q = int(o.instr), int(dec.approved)
                    ep = exec_price(int(px[i]), o.side, q, int(md.adv[t, i]), pol)
                    f = fee(q, ep, pol)
                    book.fill(o.client, i, o.side, q, ep, f)
                    g.record_fill(o, q, dec)
                    ledger.append(t, o.client, i, o.side, q, ep, f, g.decision_id(),
                                  KIND_CURE if dec.exempt_all else (o.kind if o.kind != KIND_CURE else KIND_REBAL))
                if o.kind == KIND_REBAL and dec.approved < o.qty and dec.bits & (LIQUIDITY | TURNOVER | CASH_FLOOR):
                    retry.add(o.client)
        nav_h[t] = book.cash + (book.qty * px).sum(axis=1)
        qty_h[t] = book.qty
        cash_h[t] = book.cash

    res = RunResult(seed, scenario, T, pol, uni, md, cl, ledger, g.log, nav_h, qty_h, cash_h,
                    np.array(gate_ns, dtype=np.int64), time.perf_counter() - t_start, proposals, cure_props,
                    flags=dict(gate=gate, alpha=alpha, regime=regime, n_clients=C),
                    stats=dict(cure_orders=n_cure, rebalance_orders=n_rebal_orders, external_orders=n_ext,
                               bad_ticks=md.n_bad_ticks, mandate_events=cl.n_events))
    return res
