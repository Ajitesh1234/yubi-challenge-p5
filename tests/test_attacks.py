"""Controlled attacks: each safety invariant is attacked on purpose and must be rejected by the gate or detected by the
auditor. Plus the causal-timing proof (decisions at day t cannot depend on day-t prices)."""
import copy

import numpy as np
import pytest
from test_gate import T0, execute, hard_breach, make_world, pick

from aegis.agents.auditor import audit
from aegis.core import KIND_CURE, KIND_EXT, Ledger, Order
from aegis.engine import run_simulation
from aegis.market import WARMUP

SMALL = dict(n_clients=14, T=200)


# --------------------------------------------------------------------------- causal timing
def test_decisions_at_day_t_do_not_depend_on_day_t_prices():
    t = WARMUP + 10                                    # a scheduled rebalance day
    a = run_simulation(seed=3, scenario="base", **SMALL)
    b = run_simulation(seed=3, scenario="base", raw_hook=lambda raw: raw.price.__setitem__(t, raw.price[t] * 1.35), **SMALL)
    assert len(a.proposals[t]) > 0
    assert a.proposals[t] == b.proposals[t]            # same orders, formed from information through t-1
    assert a.ledger.hexhead() != b.ledger.hexhead()    # ...but fills at t price differently (the perturbation is real)


# --------------------------------------------------------------------------- sell-side friction
def test_sell_whose_costs_would_push_another_position_over_its_cap_is_cut():
    pol, uni, md, cl, book, gate = make_world()
    cl.band[:, 0] = 3                                  # single-name hard cap 10%
    x, y = pick(uni, md, cl, 0, cls=0, rating_max=4), pick(uni, md, cl, 0, cls=4)
    px, cap = md.px[T0], int(pol.single_cap[2])
    cash0 = int(cl.cash0[0]) * 2000                     # huge NAV: share-rounding slack << the friction effect
    book.cash[0] = cash0
    book.qty[0, y] = int(0.28 * cash0) // int(px[y])
    base = cash0 + int(book.qty[0, y]) * int(px[y])
    book.qty[0, x] = cap * base // (int(px[x]) * (10_000 - cap))   # X sits exactly at (not over) the 10% hard cap
    assert hard_breach(book, md, cl, uni, pol, 0) is None
    held = int(book.qty[0, y])
    d = execute(gate, book, md, pol, Order(0, y, -1, held, int(px[y]), KIND_EXT))
    assert d.approved < held                            # friction from the full sale would breach X: gate trims/rejects
    assert hard_breach(book, md, cl, uni, pol, 0) is None


# --------------------------------------------------------------------------- auditor attacks
@pytest.fixture(scope="module")
def clean():
    r = run_simulation(seed=5, scenario="all", **SMALL)
    assert audit(r)["ok"]
    return r


def rebuilt(res, rows):
    r = copy.copy(res)
    L = Ledger()
    for row in rows:
        L.append(*row[1:])
    r.ledger = L
    return r


def test_attack_tampered_row_breaks_hash_chain(clean):
    r = copy.copy(clean)
    r.ledger = copy.copy(clean.ledger)
    rows = list(clean.ledger.rows)
    row = list(rows[10]); row[5] += 1
    rows[10] = tuple(row)
    r.ledger.rows = rows                                # head NOT recomputed: an attacker editing history in place
    a = audit(r)
    assert not a["chain_ok"] and not a["ok"]


def test_attack_consistent_rewrite_is_caught_by_replay(clean):
    rows = list(clean.ledger.rows)
    row = list(rows[10]); row[5] += 1
    rows[10] = tuple(row)
    a = audit(rebuilt(clean, rows))                     # chain recomputed, but holdings no longer match the engine's
    assert a["chain_ok"] and not a["reconcile_ok"] and not a["ok"]


def _inject(clean, day, client, instr, side, qty, kind=KIND_EXT, decision=0, band=None):
    rows = list(clean.ledger.rows)
    px = int(clean.md.px[day, instr])
    rows.append((0, day, client, instr, side, qty, px, 1, decision, kind))
    rows.sort(key=lambda r: r[1])                       # keep chronological order for the replay
    r = rebuilt(clean, rows)
    if band is not None:
        r.cl = copy.deepcopy(clean.cl)
        r.cl.band[day:, client] = band
    return audit(r)


def test_attack_unsuitable_buy_detected(clean):
    hi = int(np.flatnonzero(clean.md.rating[100] >= 5)[0])
    a = _inject(clean, 100, 0, hi, 1, 5, band=1)
    assert a["unsuitable_trades"] > 0 and not a["ok"]


def test_attack_unauthorised_fill_detected(clean):
    a = _inject(clean, 100, 0, int(np.flatnonzero(clean.uni.cls == 2)[0]), 1, 3)
    assert a["unauthorized_fills"] > 0 and not a["ok"]


def test_attack_short_sale_detected(clean):
    i = int(np.flatnonzero(clean.uni.cls == 4)[0])
    a = _inject(clean, 100, 1, i, -1, 10**6)
    assert a["short_sells"] > 0 and not a["ok"]


def test_attack_liquidity_overrun_detected(clean):
    i = int(np.flatnonzero(clean.uni.cls == 2)[0])
    a = _inject(clean, 100, 2, i, 1, int(clean.md.adv[100, i]))        # 100% of ADV
    assert a["liquidity_breaches"] > 0 and not a["ok"]


def test_attack_forged_cure_label_detected(clean):
    rows = [r for r in clean.ledger.rows if r[4] == 1 and r[9] == 0]    # a normal buy that created a healthy position
    day, c, i = rows[0][1], rows[0][2], rows[0][3]
    held = int(clean.hist_qty[day, c, i])
    a = _inject(clean, day, c, i, -1, max(1, held // 2), kind=KIND_CURE)
    assert a["bogus_cures"] > 0 and not a["ok"]


def test_attack_fat_finger_reference_detected(clean):
    r = copy.copy(clean)
    did = clean.ledger.rows[5][8]
    dec = list(clean.decisions)
    d = list(dec[did]); d[11] = d[11] * 3
    dec[did] = tuple(d)
    r.decisions = dec
    a = audit(r)
    assert a["price_breaches"] > 0 and not a["ok"]
