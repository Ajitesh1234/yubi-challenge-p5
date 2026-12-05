"""Regression tests for every defect found in the final hardening pass. Each test names the defect it pins down."""
import copy
import csv
import gzip
import json
import pathlib

import numpy as np
import pytest
from test_gate import T0, execute, make_world, pick

from aegis import cli
from aegis.agents.auditor import audit
from aegis.agents.compliance import CLASS_CAP, SINGLE_NAME
from aegis.core import KIND_CURE, KIND_EXT, KIND_REBAL, Ledger, Order
from aegis.engine import run_simulation
from aegis.market import WARMUP
from aegis.metrics import summarize
from aegis.policy import load_policy

D = WARMUP + 10                                        # a scheduled rebalance day used by the timeline tests


# =============================================================== P1: exact violation-severity monotonicity
def violating_world():
    """Client 0 (band 3) already holds one equity at ~15% of NAV: an EXISTING single-name violation (hard cap 10%)."""
    pol, uni, md, cl, book, gate = make_world()
    cl.band[:, 0] = 3
    px = md.px[T0]
    x = pick(uni, md, cl, 0, cls=0, rating_max=4)
    book.cash[0] = int(cl.cash0[0]) * 50
    book.qty[0, x] = int(0.15 * int(book.cash[0]) / 0.85) // int(px[x])
    v = book.qty[0] * px
    assert gate._items(v, int(book.cash[0] + v.sum()), int(book.cash[0]), 0, 2).get(("S", x))
    return pol, uni, md, cl, book, gate, x


def test_buy_that_worsens_an_existing_violation_without_a_new_category_is_blocked():
    pol, uni, md, cl, book, gate, x = violating_world()
    z = pick(uni, md, cl, 0, cls=2)                    # gilt: exempt from single-name, within every other limit
    px = int(md.px[T0, z])
    d = gate.review(Order(0, z, 1, 50, px, KIND_EXT))     # tiny: only its fee/slippage touches NAV
    assert d.approved == 0 and d.bits & SINGLE_NAME     # friction alone would make the existing violation worse


def test_ordinary_sell_of_an_unrelated_holding_cannot_worsen_an_existing_violation():
    pol, uni, md, cl, book, gate, x = violating_world()
    z = pick(uni, md, cl, 0, cls=2)
    px = int(md.px[T0, z])
    book.qty[0, z] = 1000
    d = gate.review(Order(0, z, -1, 500, px, KIND_EXT))
    assert d.approved == 0 and d.bits & SINGLE_NAME


def test_selling_the_violating_position_itself_is_allowed_and_strictly_improves_it():
    pol, uni, md, cl, book, gate, x = violating_world()
    px = md.px[T0]
    v = book.qty[0] * px
    sev0 = gate._items(v, int(book.cash[0] + v.sum()), int(book.cash[0]), 0, 2)[("S", x)]
    d = execute(gate, book, md, pol, Order(0, x, -1, int(book.qty[0, x]) // 4, int(px[x]), KIND_REBAL))
    assert d.approved > 0
    v = book.qty[0] * px
    sev1 = gate._items(v, int(book.cash[0] + v.sum()), int(book.cash[0]), 0, 2).get(("S", x), (0, 1))
    assert sev1[0] * sev0[1] < sev0[0] * sev1[1]        # exact cross-multiplied comparison: strictly smaller


def test_two_simultaneous_violations_do_not_deadlock_genuine_cures():
    """With two violations every trade raises the other by friction; a strict global rule would block all cures."""
    pol, uni, md, cl, book, gate, x = violating_world()
    px = md.px[T0]
    y = next(j for j in range(uni.n) if uni.cls[j] == 0 and md.buy_ok[T0, j] and md.rating[T0, j] <= 4
             and uni.sector[j] != uni.sector[x] and not cl.restricted[0, j] and not cl.excl[T0, 0, uni.sector[j]])
    book.qty[0, y] = int(0.15 * int(book.cash[0]) / 0.70) // int(px[y])
    v = book.qty[0] * px
    items = gate._items(v, int(book.cash[0] + v.sum()), int(book.cash[0]), 0, 2)
    assert ("S", x) in items and ("S", y) in items
    ordinary = gate.review(Order(0, x, -1, int(book.qty[0, x]) // 5, int(px[x]), KIND_REBAL))
    assert ordinary.approved == 0                       # ordinary trading is frozen while any violation exists
    cure = gate.review(Order(0, x, -1, int(book.qty[0, x]) // 5, int(px[x]), KIND_CURE))
    assert cure.approved > 0 and cure.exempt_all        # ...but a genuine cure goes through


def _inject(res, fills):
    r = copy.copy(res)
    rows = list(res.ledger.rows) + [(0,) + tuple(f) for f in fills]
    rows.sort(key=lambda row: row[1])
    L = Ledger()
    for row in rows:
        L.append(*row[1:])
    r.ledger = L
    return audit(r)


@pytest.fixture(scope="module")
def clean():
    r = run_simulation(seed=5, scenario="all", n_clients=14, T=200)
    assert audit(r)["ok"]
    return r


def test_auditor_detects_worsening_of_an_existing_violation(clean):
    day, c = 100, 3
    x = int(np.flatnonzero((clean.uni.cls == 0) & clean.md.buy_ok[day])[0])
    z = int(np.flatnonzero(clean.uni.cls == 2)[0])
    px = clean.md.px[day]
    big = int(3 * clean.cl.cash0[c]) // int(px[x])
    a = _inject(clean, [(day, c, x, 1, big, int(px[x]), 1, 0, KIND_EXT),     # creates a violation
                        (day, c, z, 1, 10, int(px[z]), 1, 0, KIND_EXT)])     # then worsens it through costs alone
    assert a["worsened_breaches"] >= 1 and not a["ok"]


# =============================================================== P2: causal event + execution timeline
def run(**kw):
    return run_simulation(seed=3, scenario="base", n_clients=14, T=200, **kw)


def downgrade_at(day):
    return lambda cl: cl.band.__setitem__((slice(day, None), slice(0, 6)), 1)


def test_market_data_on_day_t_never_changes_day_t_proposals():
    """Prices, halts, buy-bans and liquidity of day t are NOT in the pre-open information set."""
    base = run(cl_hook=downgrade_at(D))
    assert len(base.cure_proposals[D]) > 0 and len(base.proposals[D]) > 0
    perturbations = {
        "prices x1.35": lambda raw: raw.price.__setitem__(D, raw.price[D] * 1.35),
        "halts": lambda raw: raw.halted.__setitem__((D, slice(0, 12)), True),
        "buy-bans": lambda raw: raw.restricted.__setitem__((D, slice(0, 10)), True),
        "liquidity /3": lambda raw: raw.adv.__setitem__(D, raw.adv[D] // 3),
    }
    for name, hook in perturbations.items():
        p = run(cl_hook=downgrade_at(D), raw_hook=hook)
        assert p.proposals[D] == base.proposals[D], name
        assert p.cure_proposals[D] == base.cure_proposals[D], name


def test_reference_data_effective_at_the_open_of_day_t_does_change_day_t_proposals():
    none = run()
    assert run(cl_hook=downgrade_at(D)).cure_proposals[D] != none.cure_proposals[D]     # mandate known pre-open
    rate = lambda day: (lambda raw: raw.rating.__setitem__((slice(day, None), slice(0, 40)), 5))
    assert run(raw_hook=rate(D)).cure_proposals[D] != none.cure_proposals[D]            # rating known pre-open


def test_mandate_or_rating_change_on_the_NEXT_day_cannot_leak_backwards():
    none = run()
    nxt = run(cl_hook=downgrade_at(D + 1))
    assert nxt.proposals[D] == none.proposals[D] and nxt.cure_proposals[D] == none.cure_proposals[D]
    rate = run(raw_hook=lambda raw: raw.rating.__setitem__((slice(D + 1, None), slice(0, 40)), 5))
    assert rate.proposals[D] == none.proposals[D] and rate.cure_proposals[D] == none.cure_proposals[D]


def test_breach_discovered_at_a_close_is_not_remediated_at_that_same_close():
    base = run()
    px, q = base.md.px[D - 1], base.hist_qty[D - 1].astype(np.int64)
    v = q * px
    nav = base.hist_cash[D - 1] + v.sum(axis=1)
    eq = np.where(base.uni.cls == 0, v / nav[:, None], 0.0)
    c, i = np.unravel_index(int(eq.argmax()), eq.shape)
    shock = run(raw_hook=lambda raw: raw.price.__setitem__((slice(D, None), i), raw.price[D:, i] * 3.0))
    assert (int(c), int(i)) not in {(o[0], o[1]) for o in shock.cure_proposals[D]}      # unknown at the pre-open of D
    assert (int(c), int(i)) in {(o[0], o[1]) for o in shock.cure_proposals[D + 1]}      # queued for the next day
    assert audit(shock)["eod_exceedances"]["single_name"] >= 1                           # and visible as an exceedance at close D
    assert not any(r for r in shock.ledger.rows if r[1] == D and r[2] == c and r[3] == i and r[9] == KIND_CURE)


# =============================================================== P3: independent audit hardening
def _rebuild(res, rows, decisions=None):
    r = copy.copy(res)
    L = Ledger()
    for row in rows:
        L.append(*row[1:])
    r.ledger = L
    if decisions is not None:
        r.decisions = decisions
    return r


@pytest.mark.parametrize("field,value", [(8, 10**9), (8, -1), (2, -1), (2, 10**6), (3, 10**6), (1, 10**6), (1, -4),
                                         (5, 0), (5, -3), (4, 0), (4, 2), (9, 7)])
def test_malformed_ledger_rows_fail_the_audit_instead_of_crashing(clean, field, value):
    rows = [list(r) for r in clean.ledger.rows]
    rows[7][field] = value
    a = audit(_rebuild(clean, [tuple(r) for r in rows]))
    assert a["ok"] is False and a["exec_invariants_ok"] is False and a["malformed_rows"] >= 1


def test_ragged_ledger_and_corrupt_decision_log_fail_the_audit(clean):
    r = copy.copy(clean)
    r.ledger = copy.copy(clean.ledger)
    r.ledger.rows = list(clean.ledger.rows)
    r.ledger.rows[3] = (1, 2, 3)
    a = audit(r)
    assert a["ok"] is False and a["error"]
    r2 = copy.copy(clean)
    r2.decisions = list(clean.decisions)
    r2.decisions[5] = r2.decisions[5][:6]
    a2 = audit(r2)
    assert a2["ok"] is False and a2["error"]


@pytest.mark.parametrize("idx,delta,counter", [(1, 1, "decision_mismatches"), (2, 1, "decision_mismatches"),
                                               (3, 1, "decision_mismatches"), (4, -2, "decision_mismatches"),
                                               (6, -1, "decision_mismatches")])
def test_tampered_decision_fields_are_detected(clean, idx, delta, counter):
    did = clean.ledger.rows[10][8]
    dec = list(clean.decisions)
    d = list(dec[did])
    d[idx] = d[idx] + delta
    dec[did] = tuple(d)
    a = audit(_rebuild(clean, clean.ledger.rows, dec))
    assert a[counter] > 0 and not a["ok"]


def test_decision_requested_below_approved_and_kind_origin_tampering_detected(clean):
    did = clean.ledger.rows[10][8]
    dec = list(clean.decisions)
    d = list(dec[did]); d[5] = d[6] - 1
    dec[did] = tuple(d)
    assert audit(_rebuild(clean, clean.ledger.rows, dec))["decision_mismatches"] > 0
    k = next(r for r in clean.ledger.rows if r[9] == 0)
    dec = list(clean.decisions)
    d = list(dec[k[8]]); d[9], d[10] = 2, 1
    dec[k[8]] = tuple(d)
    a = audit(_rebuild(clean, clean.ledger.rows, dec))
    assert a["kind_mismatches"] > 0 and not a["ok"]


def test_execution_price_and_fee_are_recomputed_independently(clean):
    rows = [list(r) for r in clean.ledger.rows]
    rows[20][6] += 1
    assert audit(_rebuild(clean, [tuple(r) for r in rows]))["price_recompute_mismatches"] > 0
    rows = [list(r) for r in clean.ledger.rows]
    rows[21][7] += 1
    assert audit(_rebuild(clean, [tuple(r) for r in rows]))["price_recompute_mismatches"] > 0


def test_duplicate_decision_use_and_approved_without_fill_detected(clean):
    rows = [list(r) for r in clean.ledger.rows]
    rows[9][8] = rows[8][8]
    assert audit(_rebuild(clean, [tuple(r) for r in rows]))["duplicate_decisions"] > 0
    rows = [tuple(r) for r in clean.ledger.rows]
    assert audit(_rebuild(clean, rows[:5] + rows[6:]))["approved_without_fill"] > 0


# =============================================================== P4: policy provenance + validation
def test_policy_override_gets_a_fresh_digest_and_full_validation():
    p = load_policy()
    q = p.with_overrides(single_cap=p.single_cap // 2)
    assert q.digest != p.digest and q.digest_full == q.content_digest() and len(q.digest_full) == 64
    assert p.with_overrides().digest == p.digest                       # identical content, identical digest
    with pytest.raises(ValueError):
        p.with_overrides(soft_pct=0)
    with pytest.raises(ValueError):
        p.with_overrides(saa=p.saa + 1)
    with pytest.raises(ValueError):
        p.with_overrides(max_rating=np.array([9, 9, 9, 9, 9]))
    with pytest.raises(ValueError):
        p.with_overrides(remediation_bps=1)


def test_policy_arrays_are_immutable_and_isolated_from_the_caller():
    p = load_policy()
    for name in ("max_rating", "single_cap", "sector_cap", "class_cap", "saa", "exempt"):
        with pytest.raises(ValueError):
            getattr(p, name)[0] = 0
    src = p.single_cap.copy()
    q = p.with_overrides(single_cap=src)
    src[0] = 1                                                          # caller mutates its own array afterwards
    assert q.single_cap[0] != 1


def test_run_stamps_the_effective_policy_digest():
    p = load_policy()
    q = p.with_overrides(single_cap=p.single_cap // 2)
    assert run_simulation(seed=2, n_clients=6, T=120, pol=q).pol.digest == q.digest != p.digest


# =============================================================== P5: CLI + evidence
def test_clean_serialises_non_finite_numbers_as_null():
    out = json.dumps(cli._clean({"a": float("nan"), "b": [float("inf"), 1.5], "c": {"d": -float("inf")}}), allow_nan=False)
    assert json.loads(out) == {"a": None, "b": [None, 1.5], "c": {"d": None}}


def test_cmd_run_emits_strictly_valid_json(capsys):
    cli.main(["run", "--scenario", "rogue", "--no-gate", "--clients", "8", "--days", "160"])
    def boom(token):
        raise ValueError(f"non-standard JSON constant {token}")
    assert json.loads(capsys.readouterr().out, parse_constant=boom)["audit"]


def test_cmd_bench_returns_non_zero_when_an_invariant_fails(tmp_path, monkeypatch):
    args = ["bench", "--sizes", "8", "--days", "130", "--out", str(tmp_path / "b.txt")]
    assert cli.main(args) == 0
    real = cli.audit
    monkeypatch.setattr(cli, "audit", lambda r: {**real(r), "exec_invariants_ok": False, "ok": False})
    assert cli.main(args) == 1


def _evidence(tmp_path):
    res = run_simulation(seed=11, scenario="all", n_clients=10, T=200)
    rec = cli._record("ALL stress + rogue agent (seed 11)", res, audit(res), summarize(res), 10, 200)
    rec.pop("curve")
    (tmp_path / "results.json").write_text(json.dumps(cli._clean(dict(runs=[rec])), allow_nan=False))
    cli.export_evidence(tmp_path, "stress_seed11", res)


def _rewrite(path, fn):
    with gzip.open(path, "rt", newline="") as fh:
        rows = list(csv.reader(fh))
    fn(rows)
    with gzip.open(path, "wt", newline="") as fh:
        csv.writer(fh).writerows(rows)


def test_verify_checks_decision_to_ledger_relationships_not_just_the_hash_chain(tmp_path):
    _evidence(tmp_path)
    assert cli.main(["verify", "--dir", str(tmp_path)]) == 0
    with gzip.open(tmp_path / "ledger_stress_seed11.csv.gz", "rt", newline="") as fh:
        did = int(list(csv.DictReader(fh))[0]["decision"])              # a decision that really has a fill
    # 1. alter ONLY the decisions file (the ledger hash chain stays intact): relationship check must catch it
    _rewrite(tmp_path / "decisions_stress_seed11.csv.gz",
             lambda rows: rows[did + 1].__setitem__(6, str(int(rows[did + 1][6]) + 5)))
    assert cli.main(["verify", "--dir", str(tmp_path)]) == 1
    # 2. alter ONLY a ledger row: hash chain must catch it
    _evidence(tmp_path)
    _rewrite(tmp_path / "ledger_stress_seed11.csv.gz", lambda rows: rows[3].__setitem__(5, str(int(rows[3][5]) + 1)))
    assert cli.main(["verify", "--dir", str(tmp_path)]) == 1


def test_demo_reports_separate_execution_and_sla_verdicts(tmp_path, capsys):
    code = cli.main(["demo", "--clients", "10", "--days", "200", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 0 and "EXECUTION INVARIANTS: PASS" in out and "PASSIVE CURE SLA" in out
    res = json.loads((tmp_path / "results.json").read_text())
    for r in res["runs"]:
        assert "exec_invariants_ok" in r["audit"] and "cure_sla_ok" in r["audit"] and len(r["ledger_head_sha256"]) == 64
    assert cli.main(["verify", "--dir", str(tmp_path)]) == 0


# =============================================================== cure scope: no unrelated-violation loophole
from aegis.agents.auditor import cure_events, cure_scope  # noqa: E402


def test_preemptive_early_warning_cure_cannot_worsen_an_unrelated_existing_violation():
    """A cure that cures nothing currently violated (early warning only) gets NO relaxation of the strict rule."""
    pol, uni, md, cl, book, gate, x = violating_world()          # X is an ACTUAL violation (15% vs 10% cap)
    px = md.px[T0]
    z = next(j for j in range(uni.n) if uni.cls[j] == 0 and md.buy_ok[T0, j] and md.rating[T0, j] <= 4
             and uni.sector[j] != uni.sector[x] and not cl.restricted[0, j] and not cl.excl[T0, 0, uni.sector[j]])
    base = int(book.cash[0]) + int(book.qty[0, x]) * int(px[x])
    book.qty[0, z] = int(0.099 * base / 0.901) // int(px[z])     # Z sits in the early-warning band (9.75% .. 10%)
    v = book.qty[0] * px
    nav = int(book.cash[0] + v.sum())
    assert 0.0975 < v[z] / nav < 0.10 and ("S", z) not in gate._items(v, nav, int(book.cash[0]), 0, 2)
    assert gate.cure_excess(0, z, v, nav) > 0                      # an entitled (pre-emptive) cure exists...
    d = gate.review(Order(0, z, -1, 50, int(px[z]), KIND_CURE))
    assert d.approved == 0 and d.bits & SINGLE_NAME                # ...but it may not worsen X, even by friction
    # contrast: with NO existing violation the same pre-emptive cure is allowed and exempt
    book.qty[0, x] = int(0.05 * base) // int(px[x])
    d2 = gate.review(Order(0, z, -1, 50, int(px[z]), KIND_CURE))
    assert d2.approved > 0 and d2.exempt_all


def test_cure_scope_rules():
    keys = {("S", 3)}
    assert cure_scope(KIND_CURE, -1, keys, False, False, 3, 1, 0) == {("S", 3), ("K", 0), ("C",), ("X", 1)}  # actual violation
    assert cure_scope(KIND_CURE, -1, set(), True, False, 3, 1, 0) is not None                                # unsuitable
    assert cure_scope(KIND_CURE, -1, set(), False, True, 3, 1, 0) is not None                                # excluded
    assert cure_scope(KIND_CURE, -1, {("S", 9)}, False, False, 3, 1, 0) is None     # violation elsewhere: strict
    assert cure_scope(KIND_CURE, -1, set(), False, False, 3, 1, 0) is None          # pre-emptive only: strict
    assert cure_scope(KIND_CURE, 1, keys, True, True, 3, 1, 0) is None              # a cure-labelled BUY: strict
    assert cure_scope(KIND_REBAL, -1, keys, True, True, 3, 1, 0) is None            # ordinary fill: strict


def test_auditor_flags_a_cure_labelled_buy(clean):
    i = int(np.flatnonzero(clean.uni.cls == 2)[0])
    px = int(clean.md.px[100, i])
    a = _inject(clean, [(100, 2, i, 1, 3, px, 1, 0, KIND_CURE)])
    assert a["bogus_cures"] > 0 and not a["ok"]


# =============================================================== cure SLA: pauses, open events, back-to-back events
def _m(rows):
    return np.array(rows, dtype=bool)


def test_cure_events_basic_pause_open_and_back_to_back():
    T = 8
    a = np.zeros((T, 2), dtype=bool); a[1:3, 0] = True                          # a 2-day event
    assert cure_events({"k": a}, {}) == ([2], [2], [])
    b = np.zeros((T, 2), dtype=bool); b[1:5, 0] = True                          # 4 raw days...
    pz = np.zeros((T, 2), dtype=bool); pz[2:4, 0] = True                        # ...of which 2 are halted (paused)
    raw, adj, op = cure_events({"k": b}, {"k": pz})
    assert raw == [4] and adj == [2] and op == []
    c = np.zeros((T, 2), dtype=bool); c[5:, 1] = True                           # still open at the horizon
    raw, adj, op = cure_events({"k": c}, {})
    assert raw == [3] and adj == [3] and op == [3]                              # never silently dropped
    pz_all = c.copy()                                                           # open AND halted the whole time
    raw, adj, op = cure_events({"k": c}, {"k": pz_all})
    assert raw == [3] and adj == [0] and op == [0]
    d = np.zeros((T, 2), dtype=bool); d[1, 0] = d[3, 0] = True                  # two events, one clean day between
    assert sorted(cure_events({"k": d}, {})[0]) == [1, 1]
    two = {"k1": a, "k2": a.copy()}                                             # same days, two kinds: two events
    assert len(cure_events(two, {})[0]) == 2


def test_position_halted_until_the_end_is_an_open_event_with_a_paused_clock():
    r = run(cl_hook=downgrade_at(D), raw_hook=lambda raw: raw.halted.__setitem__((slice(D, None), slice(None)), True))
    a = audit(r)
    assert a["exec_invariants_ok"]                                              # nothing could trade, nothing broke
    assert a["open_events_at_end"] >= 1 and a["halt_blocked_client_days"] > 0
    assert a["max_cure_latency_raw_days"] >= 100 and a["max_cure_latency_days"] <= a["cure_sla_days"]
    assert a["cure_sla_ok"]                                                     # the clock was paused, and it is reported


# =============================================================== untrusted agents hold NO cure privileges
from fractions import Fraction  # noqa: E402

from aegis.agents.auditor import cure_worsening  # noqa: E402


def early_warning_world():
    """Client 0 (band 3) holds one equity at 9.9% of NAV: inside the early-warning band, NOT a violation."""
    pol, uni, md, cl, book, gate = make_world()
    cl.band[:, 0] = 3
    px = md.px[T0]
    x = pick(uni, md, cl, 0, cls=0, rating_max=4)
    book.cash[0] = int(cl.cash0[0]) * 50
    book.qty[0, x] = int(0.099 * int(book.cash[0]) / 0.901) // int(px[x])
    v = book.qty[0] * px
    nav = int(book.cash[0] + v.sum())
    assert 0.0975 < v[x] / nav < 0.10 and gate.cure_excess(0, x, v, nav) > 0
    return pol, uni, md, cl, book, gate, x


def test_external_agent_cannot_obtain_cure_privileges_on_an_early_warning_holding():
    pol, uni, md, cl, book, gate, x = early_warning_world()
    o = Order(0, x, -1, 100, int(md.px[T0, x]), KIND_CURE)
    internal = gate.review(o, origin=0)
    external = gate.review(o, origin=1)
    assert internal.approved > 0 and internal.exempt_all                 # the internal cure planner gets the privilege
    assert external.approved > 0 and not external.exempt_all             # an impersonator gets an ordinary sell


def test_external_agent_cannot_obtain_cure_privileges_on_an_actually_unsuitable_holding():
    pol, uni, md, cl, book, gate = make_world()
    cl.band[:, 0] = 1                                                    # conservative: equities are unsuitable
    x = pick(uni, md, cl, 0, cls=0, rating_max=5)
    px = int(md.px[T0, x])
    book.cash[0] = int(cl.cash0[0]) * 2000                               # huge NAV: turnover is not what binds
    adv = int(md.adv[T0, x])
    book.qty[0, x] = int(0.10 * adv)                                     # 10% of ADV: above the normal 5% budget
    o = Order(0, x, -1, int(0.10 * adv), px, KIND_CURE)
    internal = gate.review(o, origin=0)
    external = gate.review(o, origin=1)
    assert internal.approved == int(0.10 * adv) and internal.exempt_all  # cure budget (15% of ADV)
    normal_room = adv * pol.participation_bps // 10_000
    assert external.approved == normal_room < internal.approved          # normal 5% budget only
    assert not external.exempt_all


def test_auditor_rejects_a_cure_ledger_entry_whose_decision_came_from_an_external_proposer(clean):
    row = next(r for r in clean.ledger.rows if r[9] == 1)
    dec = list(clean.decisions)
    d = list(dec[row[8]])
    d[10] = 1                                                            # claim the cure decision was external-origin
    dec[row[8]] = tuple(d)
    a = audit(_rebuild(clean, clean.ledger.rows, dec))
    assert a["kind_mismatches"] > 0 and not a["ok"]


# =============================================================== a genuine cure may not create a NEW unrelated violation
def test_genuine_cure_that_would_push_another_position_over_its_cap_is_cut():
    pol, uni, md, cl, book, gate = make_world()
    cl.band[:, 0] = 3                                                    # single-name hard cap 10%
    px = md.px[T0]
    cap = int(pol.single_cap[2])
    x = pick(uni, md, cl, 0, cls=0, rating_max=4)
    z = next(j for j in range(uni.n) if uni.cls[j] == 0 and md.buy_ok[T0, j] and md.rating[T0, j] <= 4
             and uni.sector[j] != uni.sector[x] and not cl.restricted[0, j] and not cl.excl[T0, 0, uni.sector[j]])
    book.cash[0] = int(cl.cash0[0]) * 2000                               # huge NAV: share rounding << friction
    cash = int(book.cash[0])
    book.qty[0, x] = int(0.15 * cash / 0.85) // int(px[x])               # X genuinely violates (15% vs 10%)
    base = cash + int(book.qty[0, x]) * int(px[x])
    book.qty[0, z] = cap * base // (int(px[z]) * (10_000 - cap))         # Z sits an eyelash below its own 10% cap
    v = book.qty[0] * px
    nav = int(book.cash[0] + v.sum())
    pre = gate._items(v, nav, int(book.cash[0]), 0, 2)
    assert ("S", x) in pre and ("S", z) not in pre and v[z] * 10_000 <= cap * nav
    ex = gate.cure_excess(0, x, v, nav)
    assert ex > 0
    d = execute(gate, book, md, pol, Order(0, x, -1, ex, int(px[x]), KIND_CURE))
    assert d.approved < ex                                               # costs from the full cure would breach Z
    v = book.qty[0] * px
    post = gate._items(v, int(book.cash[0] + v.sum()), int(book.cash[0]), 0, 2)
    assert ("S", z) not in post                                          # no new violation, anywhere


def test_cure_worsening_separates_new_violations_from_friction_on_existing_ones():
    X, Y, Z = ("S", 1), ("S", 2), ("S", 3)
    scope = {X, ("K", 0), ("C",)}
    # new unrelated violation created by a cure: NOT allowed
    assert cure_worsening({X: Fraction(1)}, {X: Fraction(9, 10), Z: Fraction(1, 10**6)}, scope) == (1, 0)
    # existing unrelated violation nudged by friction: allowed, but counted and reported
    assert cure_worsening({X: Fraction(1), Y: Fraction(1)}, {X: Fraction(9, 10), Y: Fraction(1) + Fraction(1, 10**6)}, scope) == (0, 1)
    # the cured violation itself worsening: NOT allowed
    assert cure_worsening({X: Fraction(1)}, {X: Fraction(11, 10)}, scope) == (1, 0)
    # ordinary fill (scope None): any increase anywhere is not allowed
    assert cure_worsening({Y: Fraction(1)}, {Y: Fraction(1) + Fraction(1, 10**9)}, None) == (1, 0)
    # a clean cure
    assert cure_worsening({X: Fraction(1)}, {X: Fraction(1, 2)}, scope) == (0, 0)


def test_quick_demo_is_the_default_container_command_and_is_self_verifying(tmp_path, capsys):
    code = cli.main(["demo", "--quick", "--clients", "10", "--days", "200", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 0 and "EXECUTION INVARIANTS: PASS" in out
    names = [r["name"] for r in json.loads((tmp_path / "results.json").read_text())["runs"]]
    assert len(names) == 3 and any(n.startswith("ABLATION") for n in names)
    assert cli.main(["verify", "--dir", str(tmp_path)]) == 0
    assert 'CMD ["python", "-m", "aegis", "demo", "--quick"' in (pathlib.Path(__file__).parents[1] / "Dockerfile").read_text()
