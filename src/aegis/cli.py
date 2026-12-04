"""Command line: `python -m aegis demo` (what `make run` does), `run`, `bench`."""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import resource
import sys
import time

from .agents.auditor import audit
from .engine import run_simulation
from .metrics import summarize
from .policy import load_policy
from .report import write_html

HDR = f"{'run':<34}{'fills':>7}{'active':>8}{'EoD c-days':>11}{'cure d':>7}{'chain':>7}{'replay':>8}  verdict"


def _record(name, res, aud, summ):
    ext = collections.Counter(d[8] for d in res.decisions if d[9] == 2)
    return dict(name=name, scenario=res.scenario, seed=res.seed, flags=res.flags, audit=aud,
                summary={k: v for k, v in summ.items() if k != "index_curve"}, curve=summ["index_curve"],
                hostile_orders=dict(ext), runtime_s=round(res.runtime_s, 2), stats=res.stats)


def _line(rec, expect_clean=True):
    a = rec["audit"]
    verdict = "PASS" if a["ok"] else ("EXPECTED FAIL (gate off)" if not expect_clean else "** FAIL **")
    return (f"{rec['name']:<34}{a['n_fills']:>7}{a['active_breaches']:>8}{a['eod_client_days']:>11}"
            f"{a['max_cure_latency_days']:>7}{str(a['chain_ok']):>7}{str(a['reconcile_ok']):>8}  {verdict}")


def cmd_demo(args) -> int:
    pol = load_policy(args.policy)
    print(f"Aegis demo | policy {pol.version} [{pol.digest}] | {args.clients} clients x {args.days} trading days\n")
    print(HDR)
    recs, failed = [], False

    def go(name, scenario, seed, expect_clean=True, **kw):
        nonlocal failed
        res = run_simulation(seed=seed, n_clients=args.clients, T=args.days, scenario=scenario, pol=pol, **kw)
        aud, summ = audit(res), summarize(res)
        rec = _record(name, res, aud, summ)
        recs.append(rec)
        print(_line(rec, expect_clean))
        if expect_clean and not aud["ok"]:
            failed = True
        return rec

    go("base (seed 7)", "base", 7)
    for s in (101, 202, 303):
        go(f"out-of-sample base (seed {s})", "base", s)
    go("ALL stress + rogue agent (seed 11)", "all", 11)
    go("ABLATION: same, gate OFF", "all", 11, expect_clean=False, gate=False)
    for nm, kw in (("crash: full system", {}), ("crash: no regime agent", dict(regime=False)),
                   ("crash: no alpha agent", dict(alpha=False))):
        go(nm, "crash", 11, **kw)

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(
        dict(policy=dict(version=pol.version, digest=pol.digest), runs=[{k: v for k, v in r.items() if k != "curve"}
                                                                     for r in recs]), indent=1))
    write_html(out / "report.html", pol, recs)
    main = recs[4]
    print(f"\nHostile orders in the stress run: {main['hostile_orders']}  (benign ones may be approved)")
    ab = recs[5]["audit"]
    print(f"Without the gate the same run commits {ab['active_breaches']:,} trade-level breaches "
          f"({ab['short_sells']:,} shorts, {ab['unsuitable_trades']:,} unsuitable trades).")
    print(f"\nWrote {out/'results.json'} and {out/'report.html'}")
    print("RESULT:", "FAIL - invariant violated" if failed else "PASS - all invariants hold")
    return 1 if failed else 0


def cmd_run(args) -> int:
    pol = load_policy(args.policy)
    res = run_simulation(seed=args.seed, n_clients=args.clients, T=args.days, scenario=args.scenario, pol=pol,
                         gate=not args.no_gate, alpha=not args.no_alpha, regime=not args.no_regime)
    aud, summ = audit(res), summarize(res)
    print(json.dumps(dict(audit=aud, summary={k: v for k, v in summ.items() if k != "index_curve"}), indent=1))
    return 0 if (aud["ok"] or args.no_gate) else 1


def cmd_bench(args) -> int:
    pol = load_policy(args.policy)
    print(f"{'clients':>8}{'run s':>8}{'audit s':>9}{'orders':>9}{'orders/s':>10}{'gate p50 us':>13}{'p99 us':>9}{'peak MB':>9}")
    for n in args.sizes:
        res = run_simulation(seed=7, n_clients=n, T=args.days, scenario="all", pol=pol)
        t0 = time.perf_counter()
        aud = audit(res)
        ta = time.perf_counter() - t0
        s = summarize(res)
        mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        print(f"{n:>8}{res.runtime_s:>8.1f}{ta:>9.1f}{s['throughput']['orders']:>9}{s['throughput']['orders_per_s_end_to_end']:>10}"
              f"{s['latency_us']['p50']:>13}{s['latency_us']['p99']:>9}{mb:>9.0f}  {'ok' if aud['ok'] else 'BREACH'}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="aegis", description="Multi-agent wealth management with a provable compliance gate")
    p.add_argument("--policy", default=None, help="path to policy YAML (default config/policy.yaml)")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="end-to-end demo + audit + ablation + report")
    d.add_argument("--clients", type=int, default=50)
    d.add_argument("--days", type=int, default=504)
    d.add_argument("--out", default="reports")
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
    args = p.parse_args(argv)
    return {"demo": cmd_demo, "run": cmd_run, "bench": cmd_bench}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
