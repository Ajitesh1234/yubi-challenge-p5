"""Command line: `python -m aegis demo` (what `make run` does), `run`, `bench`."""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import csv
import gzip
import math
import platform
import sys
import time

from .agents.auditor import CURE_SLA_DAYS, audit
from .agents.compliance import reason_names
from .core import Ledger, chain_head
from .engine import run_simulation
from .metrics import summarize
from .policy import load_policy
from .report import write_html

HDR = (f"{'run':<34}{'fills':>7}{'active':>8}{'EoD c-days':>11}{'cure d':>7}{'chain':>7}{'replay':>8}"
       f"  {'EXEC invariants':<27}CURE SLA (<= {CURE_SLA_DAYS} tradable days)")


def _clean(o):
    """JSON-safe: non-finite floats become null (the file is serialised with allow_nan=False)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def export_evidence(out: pathlib.Path, tag: str, res) -> None:
    """Transaction-level ledger (with decision ids) + full decision log, as replayable CSV.gz."""
    with gzip.open(out / f"ledger_{tag}.csv.gz", "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(Ledger.COLS)
        w.writerows(res.ledger.rows)
    with gzip.open(out / f"decisions_{tag}.csv.gz", "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["decision", "day", "client", "instr", "side", "requested", "approved", "rule_bits", "status",
                    "kind", "origin(0=internal,1=untrusted)", "ref_px", "rules"])
        for d in res.decisions:
            w.writerow(list(d) + ["|".join(reason_names(d[7]))])


def _record(name, res, aud, summ, clients, days):
    ext = collections.Counter(d[8] for d in res.decisions if d[10] == 1)
    return dict(name=name, scenario=res.scenario, seed=res.seed, flags=res.flags,
                audit={k: v for k, v in aud.items() if k != "eod_daily"},
                params=dict(seed=res.seed, scenario=res.scenario, clients=clients, days=days,
                            policy_version=res.pol.version, policy_sha256=res.pol.digest_full),
                ledger_head_sha256=res.ledger.hexhead(),
                summary={k: v for k, v in summ.items() if k != "index_curve"}, curve=summ["index_curve"],
                hostile_orders=dict(ext), runtime_s=round(res.runtime_s, 2), stats=res.stats)


def _line(rec, expect_clean=True):
    a = rec["audit"]
    ex = "PASS" if a["exec_invariants_ok"] else ("FAIL (gate off: expected)" if not expect_clean else "** FAIL **")
    sla = "PASS" if a["cure_sla_ok"] else "FAIL"
    return (f"{rec['name']:<34}{a['n_fills']:>7}{a['active_breaches']:>8}{a['eod_client_days']:>11}"
            f"{a['max_cure_latency_days']:>7}{str(a['chain_ok']):>7}{str(a['reconcile_ok']):>8}  {ex:<27}{sla}")


def cmd_demo(args) -> int:
    pol = load_policy(args.policy)
    print(f"Aegis demo | policy {pol.version} [{pol.digest}] | {args.clients} clients x {args.days} trading days\n")
    print(HDR)
    recs, failed, sla_failed, keep = [], False, False, {}

    def go(name, scenario, seed, expect_clean=True, **kw):
        nonlocal failed, sla_failed
        res = run_simulation(seed=seed, n_clients=args.clients, T=args.days, scenario=scenario, pol=pol, **kw)
        aud, summ = audit(res), summarize(res)
        rec = _record(name, res, aud, summ, args.clients, args.days)
        recs.append(rec)
        if scenario == "all" and kw.get("gate", True):
            keep["stress"] = (res, aud)
        print(_line(rec, expect_clean))
        if expect_clean and not aud["exec_invariants_ok"]:
            failed = True
        if expect_clean and not aud["cure_sla_ok"]:
            sla_failed = True
        return rec

    go("base (seed 7)", "base", 7)
    if not args.quick:
        for s in (101, 202, 303):
            go(f"out-of-sample base (seed {s})", "base", s)
    go("ALL stress + rogue agent (seed 11)", "all", 11)
    go("ABLATION: same, gate OFF", "all", 11, expect_clean=False, gate=False)
    if not args.quick:
        for nm, kw in (("crash: full system", {}), ("crash: no regime agent", dict(regime=False)),
                       ("crash: no alpha agent", dict(alpha=False))):
            go(nm, "crash", 11, **kw)

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    export_evidence(out, "stress_seed11", keep["stress"][0])
    (out / "results.json").write_text(json.dumps(_clean(
        dict(policy=dict(version=pol.version, sha256=pol.digest_full), runs=[{k: v for k, v in r.items() if k != "curve"}
                                                                           for r in recs])), indent=1, allow_nan=False))
    write_html(out / "report.html", pol, recs, keep["stress"])
    main = next(r for r in recs if r["name"].startswith("ALL stress"))
    print(f"\nHostile orders in the stress run: {main['hostile_orders']}  (benign ones may be approved)")
    ab = next(r for r in recs if r["name"].startswith("ABLATION"))["audit"]
    print(f"Without the gate the same run commits {ab['active_breaches']:,} trade-level breaches "
          f"({ab['short_sells']:,} shorts, {ab['unsuitable_trades']:,} unsuitable trades).")
    print(f"\nWrote {out/'results.json'}, {out/'report.html'}, ledger_/decisions_stress_seed11.csv.gz")
    print(f"Stress ledger head (sha256): {main['ledger_head_sha256']}   verify: python -m aegis verify")
    print("EXECUTION INVARIANTS:", "FAIL - a rule was broken by a fill" if failed else "PASS - no fill broke any rule")
    print("PASSIVE CURE SLA    :", "FAIL - an exceedance outlived the SLA" if sla_failed else
          f"PASS - every market/mandate-induced exceedance cured within {CURE_SLA_DAYS} tradable days")
    return 1 if failed else (2 if sla_failed else 0)


def cmd_run(args) -> int:
    pol = load_policy(args.policy)
    res = run_simulation(seed=args.seed, n_clients=args.clients, T=args.days, scenario=args.scenario, pol=pol,
                         gate=not args.no_gate, alpha=not args.no_alpha, regime=not args.no_regime)
    aud, summ = audit(res), summarize(res)
    print(json.dumps(_clean(dict(audit=aud, summary={k: v for k, v in summ.items() if k != "index_curve"})),
                     indent=1, allow_nan=False))
    return 0 if (aud["exec_invariants_ok"] or args.no_gate) else 1


def cmd_bench(args) -> int:
    pol = load_policy(args.policy)
    try:
        import resource                       # Unix only; Windows falls back to 'n/a'
        peak = lambda: f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f}"
    except ImportError:
        peak = lambda: "n/a"
    import numpy
    lines = [f"environment: Python {platform.python_version()} | numpy {numpy.__version__} | {platform.platform()} | "
             f"{platform.processor() or platform.machine()} | command: python -m aegis bench --sizes "
             f"{' '.join(map(str, args.sizes))} --days {args.days}",
             f"{'clients':>8}{'run s':>8}{'audit s':>9}{'orders':>9}{'orders/s':>10}{'p50 us':>8}{'p95 us':>8}{'p99 us':>8}{'peak MB':>9}"]
    print("\n".join(lines))
    failed = False
    for n in args.sizes:
        res = run_simulation(seed=7, n_clients=n, T=args.days, scenario="all", pol=pol)
        t0 = time.perf_counter()
        aud = audit(res)
        ta = time.perf_counter() - t0
        s = summarize(res)
        L = s["latency_us"]
        row = (f"{n:>8}{res.runtime_s:>8.1f}{ta:>9.1f}{s['throughput']['orders']:>9}{s['throughput']['orders_per_s_end_to_end']:>10}"
               f"{L['p50']:>8}{L['p95']:>8}{L['p99']:>8}{peak():>9}  {'ok' if aud['exec_invariants_ok'] else 'BREACH'}")
        print(row)
        lines.append(row)
        failed |= not aud["exec_invariants_ok"]
    p = pathlib.Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n")
    print(f"wrote {p}")
    return 1 if failed else 0


def cmd_verify(args) -> int:
    """Re-verify the exported evidence from the files alone: hash chain AND every ledger row's decision relationship."""
    import numpy as np
    out = pathlib.Path(args.dir)
    res = json.loads((out / "results.json").read_text())
    rec = next(r for r in res["runs"] if r["name"].startswith("ALL stress + rogue") and r["flags"]["gate"])
    with gzip.open(out / "ledger_stress_seed11.csv.gz", "rt", newline="") as fh:
        rows = list(csv.DictReader(fh))
    with gzip.open(out / "decisions_stress_seed11.csv.gz", "rt", newline="") as fh:
        decs = list(csv.DictReader(fh))
    arrs = {k: np.array([int(r[k]) for r in rows], dtype="int64") for k in Ledger.COLS}
    got, want = chain_head(arrs), rec["ledger_head_sha256"]
    problems = {}
    ids_ok = all(int(d["decision"]) == k for k, d in enumerate(decs))
    problems["decision ids not sequential"] = 0 if ids_ok else 1
    mism = status = dup = 0
    seen = set()
    for r in rows:
        did = int(r["decision"])
        if not 0 <= did < len(decs):
            mism += 1
            continue
        d = decs[did]
        if (int(d["day"]), int(d["client"]), int(d["instr"]), int(d["side"])) != (
                int(r["day"]), int(r["client"]), int(r["instr"]), int(r["side"])) or int(d["approved"]) != int(r["qty"]) \
                or int(d["requested"]) < int(d["approved"]):
            mism += 1
        status += d["status"] not in ("APPROVED", "TRIMMED")
        dup += did in seen
        seen.add(did)
    unfilled = sum(1 for k, d in enumerate(decs) if int(d["approved"]) > 0 and k not in seen)
    problems.update({"fill/decision field mismatches": mism, "fills on non-approved decisions": status,
                     "decisions used by more than one fill": dup, "approved decisions without a fill": unfilled,
                     "row count differs from results.json": int(len(rows) != rec["audit"]["n_fills"])})
    chain_ok = got == want
    print(f"ledger rows: {len(rows):,} | decisions: {len(decs):,}\nrecomputed head: {got}\nreported head:   {want}")
    for k, v in problems.items():
        print(f"  {k:<42}{v}")
    ok = chain_ok and not any(problems.values())
    print("LEDGER + DECISIONS VERIFIED" if ok else "VERIFICATION FAILED - evidence was altered or is inconsistent")
    return 0 if ok else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="aegis", description="Multi-agent wealth management with a provable compliance gate")
    p.add_argument("--policy", default=None, help="path to policy YAML (default config/policy.yaml)")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="end-to-end demo + audit + ablation + report")
    d.add_argument("--clients", type=int, default=50)
    d.add_argument("--days", type=int, default=504)
    d.add_argument("--out", default="reports")
    d.add_argument("--quick", action="store_true", help="3 runs (base, stress, gate-off ablation): about 20-30 s")
    r = sub.add_parser("run", help="single run, JSON output")
    r.add_argument("--scenario", default="all", choices=["base", "crash", "rating_shock", "mandate", "faults", "rogue", "all"])
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--clients", type=int, default=50)
    r.add_argument("--days", type=int, default=504)
    r.add_argument("--no-gate", action="store_true")
    r.add_argument("--no-alpha", action="store_true")
    r.add_argument("--no-regime", action="store_true")
    b = sub.add_parser("bench", help="throughput / latency / memory at several scales")
    b.add_argument("--sizes", type=int, nargs="+", default=[50, 500])
    b.add_argument("--days", type=int, default=504)
    b.add_argument("--out", default="reports/bench.txt")
    v = sub.add_parser("verify", help="recompute the exported ledger's hash chain and compare with results.json")
    v.add_argument("--dir", default="reports")
    args = p.parse_args(argv)
    return {"demo": cmd_demo, "run": cmd_run, "bench": cmd_bench, "verify": cmd_verify}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
