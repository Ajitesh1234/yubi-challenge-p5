"""Unit + property tests of the ComplianceGate. `hard_breach` is a deliberately separate, naive implementation."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from aegis.agents.compliance import (BAD_ORDER, BUY_BAN, CASH_FLOOR, EXCLUDED, FAT_FINGER, KYC, LIQUIDITY, NO_SHORT,
                                     NOT_TRADABLE, UNSUITABLE, ComplianceGate)
from aegis.clients import generate_clients
from aegis.core import KIND_CURE, KIND_EXT, KIND_REBAL, Book, Order, exec_price, fee
from aegis.market import S, SCENARIOS, MarketData, build_universe, generate_market
from aegis.policy import load_policy

T0 = 100


def make_world(seed=3, C=6, scenario="base"):
    pol, sc, uni = load_policy(), SCENARIOS[scenario], build_universe(seed)
    md = MarketData.from_raw(generate_market(seed, 120, sc, uni), uni)
    cl = generate_clients(seed, C, 120, sc, uni)
    book = Book(cl.cash0, uni.n)
    gate = ComplianceGate(pol, uni, cl, md, book)
    gate.begin_day(T0)
    return pol, uni, md, cl, book, gate


def execute(gate, book, md, pol, o):
    d = gate.review(o)
    if d.approved:
        px = int(md.px[T0, o.instr])
        ep = exec_price(px, o.side, d.approved, int(md.adv[T0, o.instr]), pol)
        book.fill(o.client, o.instr, o.side, d.approved, ep, fee(d.approved, ep, pol))
        gate.record_fill(o, d.approved, d)
    return d


def pick(uni, md, cl, c, cls=None, rating_max=5, sector=None):
    for i in range(uni.n):
        if (md.buy_ok[T0, i] and md.rating[T0, i] <= rating_max and not cl.restricted[c, i]
                and (cls is None or uni.cls[i] == cls) and (sector is None or uni.sector[i] == sector)
                and (uni.sector[i] < 0 or not cl.excl[T0, c, uni.sector[i]])):
            return i
    raise AssertionError("no instrument")


def hard_breach(book, md, cl, uni, pol, c):
    px = md.px[T0]
    v = book.qty[c] * px
    nav = int(book.cash[c] + v.sum())
    b = int(cl.band[T0, c]) - 1
    if book.cash[c] < 0 or book.cash[c] * 10_000 < cl.floor_bps[c] * nav:
        return "cash"
    if (book.qty[c] < 0).any():
        return "short"
    for i in range(uni.n):
        if not pol.exempt[uni.cls[i]] and v[i] * 10_000 > pol.single_cap[b] * nav:
            return "single"
    for s in range(S):
        if v[uni.sector == s].sum() * 10_000 > pol.sector_cap[b] * nav:
            return "sector"
    for k in range(5):
        if v[uni.cls == k].sum() * 10_000 > pol.class_cap[b, k] * nav:
            return "class"
    return None


def test_unsuitable_and_excluded_rejected():
    pol, uni, md, cl, book, gate = make_world()
    cl.band[:, 0] = 1                                  # conservative: max risk rating 2
    i = pick(uni, md, cl, 0, cls=0)
    d = gate.review(Order(0, i, 1, 10, int(md.px[T0, i]), KIND_EXT))
    assert d.approved == 0 and d.bits & UNSUITABLE
    cl.band[:, 1] = 5
    j = pick(uni, md, cl, 1, cls=0)
    cl.excl[:, 1, uni.sector[j]] = True
    d = gate.review(Order(1, j, 1, 10, int(md.px[T0, j]), KIND_EXT))
    assert d.approved == 0 and d.bits & EXCLUDED


def test_no_short_selling():
    pol, uni, md, cl, book, gate = make_world()
    i = pick(uni, md, cl, 0, cls=2)
    d = gate.review(Order(0, i, -1, 5, int(md.px[T0, i]), KIND_EXT))
    assert d.approved == 0 and d.bits & NO_SHORT
    book.qty[0, i] = 7
    d = gate.review(Order(0, i, -1, 50, int(md.px[T0, i]), KIND_EXT))
    assert d.approved == 7 and d.status == "TRIMMED"


@pytest.mark.parametrize("order,bit", [
    (lambda i, p: Order(0, -1, 1, 5, p, KIND_EXT), BAD_ORDER),
    (lambda i, p: Order(0, 10_000, 1, 5, p, KIND_EXT), BAD_ORDER),
    (lambda i, p: Order(0, i, 1, -3, p, KIND_EXT), BAD_ORDER),
    (lambda i, p: Order(0, i, 1, 2.5, p, KIND_EXT), BAD_ORDER),
    (lambda i, p: Order(0, i, 0, 5, p, KIND_EXT), BAD_ORDER),
    (lambda i, p: Order(0, i, 1, 5, p * 3, KIND_EXT), FAT_FINGER),
])
def test_malformed_and_fat_finger(order, bit):
    pol, uni, md, cl, book, gate = make_world()
    i = pick(uni, md, cl, 0, cls=2)
    d = gate.review(order(i, int(md.px[T0, i])))
    assert d.approved == 0 and d.bits & bit


def test_kyc_halt_and_ban():
    pol, uni, md, cl, book, gate = make_world()
    i = pick(uni, md, cl, 0, cls=2)
    cl.kyc_ok[T0:, 0] = False
    assert gate.review(Order(0, i, 1, 5, int(md.px[T0, i]), KIND_REBAL)).bits & KYC
    md.tradable[T0, i] = False
    assert gate.review(Order(1, i, 1, 5, int(md.px[T0, i]), KIND_REBAL)).bits & NOT_TRADABLE
    md.tradable[T0, i], md.buy_ok[T0, i] = True, False
    assert gate.review(Order(1, i, 1, 5, int(md.px[T0, i]), KIND_REBAL)).bits & BUY_BAN


def test_leverage_attempt_trimmed_to_cash_floor():
    pol, uni, md, cl, book, gate = make_world()
    i = pick(uni, md, cl, 0, cls=2)                    # gilt: exempt from single-name cap, so cash is the binding rule
    cl.band[:, 0] = 5
    p = int(md.px[T0, i])
    d = execute(gate, book, md, pol, Order(0, i, 1, 10 * int(cl.cash0[0]) // p, p, KIND_EXT))
    assert d.approved < 10 * int(cl.cash0[0]) // p and d.bits & (CASH_FLOOR | LIQUIDITY)
    assert hard_breach(book, md, cl, uni, pol, 0) is None and book.cash[0] >= 0


def test_forged_cure_label_gets_no_turnover_exemption():
    pol, uni, md, cl, book, gate = make_world()
    i = pick(uni, md, cl, 0, cls=2)
    book.qty[0, i] = 1000                              # healthy position, nothing to cure
    d = gate.review(Order(0, i, -1, 1000, int(md.px[T0, i]), KIND_CURE))
    assert not d.exempt_all


def test_liquidity_budget_is_shared_across_clients():
    pol, uni, md, cl, book, gate = make_world()
    i = pick(uni, md, cl, 0, cls=1)
    budget = int(md.adv[T0, i]) * pol.participation_bps // 10_000
    gate.used[i] = budget
    d = gate.review(Order(0, i, 1, 5, int(md.px[T0, i]), KIND_REBAL))
    assert d.approved == 0 and d.bits & LIQUIDITY


@settings(max_examples=60, deadline=None)
@given(st.lists(st.tuples(st.integers(0, 5), st.integers(0, 51), st.sampled_from([1, 1, -1]),
                          st.integers(1, 3_000_000), st.sampled_from([1.0, 1.0, 1.0, 2.0, 0.5]),
                          st.sampled_from([KIND_REBAL, KIND_EXT, KIND_CURE])), min_size=1, max_size=40),
       st.lists(st.integers(1, 5), min_size=6, max_size=6))
def test_property_no_approved_order_ever_breaches(orders, bands):
    pol, uni, md, cl, book, gate = make_world()
    for c, b in enumerate(bands):                      # fixed mandates (a mid-run downgrade is covered by system tests)
        cl.band[:, c] = b
    for c, i, side, q, mult, kind in orders:
        d = execute(gate, book, md, pol, Order(c, i, side, q, int(md.px[T0, i] * mult), kind))
        if d.approved:
            assert hard_breach(book, md, cl, uni, pol, c) is None
        assert (book.qty >= 0).all()
