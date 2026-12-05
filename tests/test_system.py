"""End-to-end invariants, determinism, look-ahead, data faults, live-policy change, allocator properties."""
import copy

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from aegis.agents.auditor import audit
from aegis.agents.construction import capped_alloc
from aegis.agents.signals import AlphaAgent
from aegis.core import exec_price, fee
from aegis.engine import run_simulation
from aegis.market import SCENARIOS, MarketData, RawMarket, build_universe, generate_market
from aegis.policy import Policy, load_policy
import yaml, pathlib

SMALL = dict(n_clients=14, T=200)


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_zero_active_breaches_every_scenario(scenario):
    a = audit(run_simulation(seed=5, scenario=scenario, **SMALL))
    assert a["ok"], a
    assert a["active_breaches"] == 0 and a["unauthorized_fills"] == 0


def test_base_exceedances_if_any_are_cured_within_one_day():
    a = audit(run_simulation(seed=9, scenario="base", **SMALL))
    assert a["exec_invariants_ok"] and a["cure_sla_ok"] and a["max_cure_latency_days"] <= 1


def test_stress_exceedances_are_cured_quickly():
    a = audit(run_simulation(seed=11, scenario="all", n_clients=20, T=300))
    assert a["cure_sla_ok"] and a["exec_invariants_ok"]


def test_ablation_has_teeth_gate_off_is_caught_by_auditor():
    a = audit(run_simulation(seed=5, scenario="rogue", gate=False, **SMALL))
    assert not a["ok"] and a["active_breaches"] > 100          # the tests can fail: the auditor really detects breaches


def test_deterministic_replay_same_seed_same_ledger_hash():
    h1 = run_simulation(seed=4, scenario="all", **SMALL).ledger.hexhead()
    h2 = run_simulation(seed=4, scenario="all", **SMALL).ledger.hexhead()
    h3 = run_simulation(seed=5, scenario="all", **SMALL).ledger.hexhead()
    assert h1 == h2 and h1 != h3


def test_no_lookahead_alpha_ignores_the_future():
    uni = build_universe(2)
    md = MarketData.from_raw(generate_market(2, 150, SCENARIOS["base"], uni), uni)
    s1 = AlphaAgent(md).scores(100).copy()
    md2 = copy.deepcopy(md)
    md2.px[101:] = md2.px[101:] * 3 + 17
    assert np.array_equal(s1, AlphaAgent(md2).scores(100))


def test_bad_ticks_never_reach_agents():
    uni = build_universe(2)
    raw = generate_market(2, 150, SCENARIOS["base"], uni)
    raw.price[90, 3], raw.price[91, 4], raw.price[92, 5] = np.nan, 0.0, -9.0
    md = MarketData.from_raw(raw, uni)
    assert md.n_bad_ticks == 3 and (md.px >= 1).all() and md.px.dtype == np.int64
    assert not md.tradable[90, 3] and not md.tradable[91, 4] and not md.tradable[92, 5]
    assert md.px[90, 3] == md.px[89, 3]                         # stale forward-fill
    raw.price[0, 0] = np.nan
    with pytest.raises(ValueError):
        MarketData.from_raw(raw, uni)


def test_live_policy_change_tighten_limits_still_zero_breaches():
    """Defence scenario: reviewer halves every single-name cap at runtime. No code change, still zero breaches."""
    pol = load_policy()
    tight = pol.with_overrides(single_cap=pol.single_cap // 2)
    r = run_simulation(seed=6, scenario="all", pol=tight, **SMALL)
    assert audit(r)["ok"]


def test_policy_validation_rejects_bad_files():
    d = yaml.safe_load(open(pathlib.Path(__file__).parents[1] / "config" / "policy.yaml"))
    d["bands"][3]["saa_bps"]["EQ"] += 100
    with pytest.raises(ValueError):
        Policy.from_dict(d)


def test_integer_cost_model_is_monotone_and_side_correct():
    pol = load_policy()
    for px in (1, 99, 12_345, 987_654):
        for q in (1, 10, 5_000):
            b, s = exec_price(px, 1, q, 100_000, pol), exec_price(px, -1, q, 100_000, pol)
            assert b >= px >= s >= 1 and fee(q, b, pol) >= 0
    assert exec_price(1000, 1, 100, 10_000, pol) <= exec_price(1000, 1, 5_000, 10_000, pol)


@settings(max_examples=80, deadline=None)
@given(st.lists(st.floats(0.01, 5.0), min_size=2, max_size=12), st.floats(0.05, 1.0), st.floats(0.02, 0.5),
       st.floats(0.05, 0.9))
def test_capped_alloc_respects_all_caps(raw, total, cap, gcap):
    raw = np.array(raw)
    n = len(raw)
    groups = [np.arange(0, n // 2), np.arange(n // 2, n)]
    w, left = capped_alloc(raw, total, np.full(n, cap), groups, [gcap, gcap])
    assert (w <= cap + 1e-9).all() and all(w[g].sum() <= gcap + 1e-9 for g in groups)
    assert abs(w.sum() + left - total) < 1e-9 and left >= -1e-9
