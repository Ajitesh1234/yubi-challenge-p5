"""Self-contained HTML audit dashboard (no JS, no external assets). Every number and chart is computed from the actual
simulation records of the stress run (ledger, decisions, holdings, audit); nothing is hard-coded or decorative."""
from __future__ import annotations

import collections
import html

import numpy as np

from .agents.compliance import reason_names
from .market import S, SECTORS, WARMUP

COLORS = ["#2563eb", "#dc2626", "#16a34a", "#9333ea"]
E = html.escape


def _svg_lines(curves: dict, w=640, h=220) -> str:
    lo = min(min(c) for c in curves.values())
    hi = max(max(c) for c in curves.values())
    pad = 28
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Book NAV index, crash scenario">']
    for k in range(5):
        y = pad + (h - 2 * pad) * k / 4
        parts.append(f'<line x1="{pad}" x2="{w - 6}" y1="{y:.0f}" y2="{y:.0f}" stroke="currentColor" opacity=".12"/>')
        parts.append(f'<text x="2" y="{y + 4:.0f}" font-size="10" fill="currentColor">{hi - (hi - lo) * k / 4:.2f}</text>')
    for n, (name, c) in enumerate(curves.items()):
        step = 3 if len(c) > 300 else 1
        pts = " ".join(f"{pad + (w - pad - 6) * (i * step) / (len(c) - 1):.1f},{pad + (h - 2 * pad) * (hi - v) / (hi - lo + 1e-12):.1f}"
                       for i, v in enumerate(c[::step]))
        parts.append(f'<polyline fill="none" stroke="{COLORS[n % 4]}" stroke-width="1.6" points="{pts}"/>')
        parts.append(f'<text x="{pad + 8 + 190 * n}" y="{h - 6}" font-size="11" fill="{COLORS[n % 4]}">{E(name)}</text>')
    return "".join(parts) + "</svg>"


def _timeline(daily: list, T: int, w=640, h=150) -> str:
    """Client-days in exceedance per trading day (passive exceedances), with the scenario's known shock days marked."""
    if not daily:
        return "<p class='mut'>No data.</p>"
    mx, pad = max(max(daily), 1), 24
    bw = (w - pad - 6) / len(daily)
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Clients in exceedance per day">']
    parts.append(f'<text x="2" y="{pad - 8}" font-size="10" fill="currentColor">max {mx}</text>')
    for i, v in enumerate(daily):
        if v:
            bh = (h - 2 * pad) * v / mx
            parts.append(f'<rect x="{pad + i * bw:.1f}" y="{h - pad - bh:.1f}" width="{max(bw, 1.2):.1f}" height="{bh:.1f}" fill="#dc2626"/>')
    for label, day in (("rating shock / default", int(0.45 * T)), ("crash window start", int(0.55 * T))):
        x = pad + (day - WARMUP) * bw
        parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{pad - 6}" y2="{h - pad}" stroke="currentColor" stroke-dasharray="3 3" opacity=".5"/>')
        parts.append(f'<text x="{x + 3:.1f}" y="{pad + 6}" font-size="10" fill="currentColor">{label}</text>')
    parts.append(f'<line x1="{pad}" x2="{w - 6}" y1="{h - pad}" y2="{h - pad}" stroke="currentColor" opacity=".4"/>')
    parts.append(f'<text x="{pad}" y="{h - 8}" font-size="10" fill="currentColor">trading day {WARMUP}</text>'
                 f'<text x="{w - 80}" y="{h - 8}" font-size="10" fill="currentColor">day {T}</text>')
    return "".join(parts) + "</svg>"


def _client_table(res) -> str:
    pol, uni, md, cl = res.pol, res.uni, res.md, res.cl
    t = res.T - 1
    px, q, cash = md.px[t], res.hist_qty[t].astype(np.int64), res.hist_cash[t]
    v = q * px
    nav = cash + v.sum(axis=1)
    m = pol.margin_bps
    rows = []
    for c in range(cl.n):
        b, nv = int(cl.band[t, c]) - 1, int(nav[c])
        vc = v[c]
        ne = ~pol.exempt[uni.cls]
        single = max((int(x) for x in vc[ne]), default=0)
        sector = max(int(vc[uni.sector == s].sum()) for s in range(S))
        eq = int(vc[uni.cls == 0].sum())
        held = q[c] > 0
        unsuit = bool((held & (md.rating[t] > pol.max_rating[b])).any())
        excl = bool((held & (uni.sector >= 0) & cl.excl[t, c][np.clip(uni.sector, 0, S - 1)]).any())
        caps = (int(pol.single_cap[b]), int(pol.sector_cap[b]), int(pol.class_cap[b, 0]))
        vals = (single, sector, eq)
        over = any(x * 10_000 > cap * nv for x, cap in zip(vals, caps))
        near = any(x * 10_000 > (cap - m) * nv for x, cap in zip(vals, caps))
        status = ("UNSUITABLE (exiting)" if (unsuit or excl) else "EXCEEDS" if over else "NEAR CAP" if near else "OK")
        cls = "bad" if status != "OK" and status != "NEAR CAP" else ("warn" if status == "NEAR CAP" else "ok")
        pct = lambda x: f"{x / nv * 100:.1f}%"
        rows.append(f"<tr><td>{E(cl.names[c])}</td><td>{E(pol.band_names[b])}</td><td>{nv / 1e9:.2f} Cr</td>"
                    f"<td>{pct(int(cash[c]))}</td><td>{pct(single)} / {caps[0] / 100:.0f}%</td>"
                    f"<td>{pct(sector)} / {caps[1] / 100:.0f}%</td><td>{pct(eq)} / {caps[2] / 100:.0f}%</td>"
                    f"<td class='{cls}'>{status}</td></tr>")
    return ("<table><tr><th>Client</th><th>Risk band</th><th>NAV</th><th>Cash</th><th>Max single / cap</th>"
            "<th>Max sector / cap</th><th>Equity / cap</th><th>Status at final close</th></tr>" + "".join(rows) + "</table>")


def _trace(res) -> tuple[str, str]:
    agents = collections.OrderedDict([("Rebalance planner (alpha, regime, construction)", lambda d: d[10] == 0 and d[9] == 0),
                                      ("Cure planner", lambda d: d[10] == 0 and d[9] == 1),
                                      ("Untrusted proposer (hostile)", lambda d: d[10] == 1)])
    rows = ""
    for name, f in agents.items():
        sel = [d for d in res.decisions if f(d)]
        cnt = collections.Counter(d[8] for d in sel)
        rows += (f"<tr><td>{E(name)}</td><td>{len(sel):,}</td><td>{cnt['APPROVED']:,}</td><td>{cnt['TRIMMED']:,}</td>"
                 f"<td>{cnt['REJECTED']:,}</td><td>{sum(1 for d in sel if d[6] > 0):,}</td></tr>")
    trace = ("<table><tr><th>Proposer</th><th>Orders</th><th>Approved</th><th>Trimmed</th><th>Rejected</th>"
             "<th>Reached the ledger</th></tr>" + rows + "</table>")
    reasons = collections.defaultdict(lambda: [0, 0])
    for d in res.decisions:
        if d[8] != "APPROVED":
            for r in reason_names(d[7]):
                reasons[r][d[10]] += 1
    mx = max((sum(v) for v in reasons.values()), default=1)
    body = ""
    for r, (internal, ext) in sorted(reasons.items(), key=lambda kv: -sum(kv[1])):
        body += (f"<tr><td>{E(r)}</td><td>{internal:,}</td><td>{ext:,}</td>"
                 f"<td><div style='background:#2563eb;height:10px;width:{100 * internal / mx:.1f}%;display:inline-block'></div>"
                 f"<div style='background:#dc2626;height:10px;width:{100 * ext / mx:.1f}%;display:inline-block'></div></td></tr>")
    why = ("<table><tr><th>Rule that bound the order</th><th>Internal agents</th><th>Untrusted</th><th></th></tr>"
           + body + "</table>")
    return trace, why


def write_html(path, pol, recs, stress=None) -> None:
    """recs: run records from the CLI; stress: (RunResult, audit dict) of the gate-on stress run."""
    rows = ""
    for r in recs:
        a = r["audit"]
        ex, sla = a["exec_invariants_ok"], a["cure_sla_ok"]
        rows += (f"<tr><td>{E(r['name'])}</td><td>{a['n_fills']:,}</td><td>{a['active_breaches']:,}</td>"
                 f"<td>{a['eod_client_days']}</td><td>{a['max_cure_latency_days']}</td>"
                 f"<td>{'yes' if a['chain_ok'] and a['reconcile_ok'] else 'NO'}</td>"
                 f"<td class='{'ok' if ex else 'bad'}'>{'PASS' if ex else 'FAIL'}</td>"
                 f"<td class='{'ok' if sla else 'bad'}'>{'PASS' if sla else 'FAIL'}</td></tr>")
    perf = ""
    base = recs[0]["summary"]
    for name, v in base["by_band"].items():
        perf += (f"<tr><td>{E(name)}</td><td>{v['clients']}</td><td>{v['ann_return_pct']}%</td>"
                 f"<td>{v['sharpe']}</td><td>{v['max_dd_pct']}%</td></tr>")
    crash = {r["name"].replace("crash: ", ""): r["curve"] for r in recs if r["name"].startswith("crash:")}
    bk, lat = base["book"], recs[0]["summary"]["latency_us"]
    stress_html = ""
    if stress is not None:
        res, aud = stress
        trace, why = _trace(res)
        srec = next(r for r in recs if r["name"].startswith("ALL stress"))
        stress_html = f"""
<h2>Stress run: verification status</h2>
<table><tr><td>Execution invariants</td><td class="{'ok' if aud['exec_invariants_ok'] else 'bad'}">{'PASS' if aud['exec_invariants_ok'] else 'FAIL'}</td></tr>
<tr><td>Cure SLA (&le; {aud['cure_sla_days']} tradable days)</td><td class="{'ok' if aud['cure_sla_ok'] else 'bad'}">{'PASS' if aud['cure_sla_ok'] else 'FAIL'}</td></tr>
<tr><td>Ledger hash chain / replay</td><td>{'intact' if aud['chain_ok'] else 'BROKEN'} / {'reconciled to the paisa' if aud['reconcile_ok'] else 'MISMATCH'}</td></tr>
<tr><td>Ledger head (SHA-256)</td><td><code>{srec['ledger_head_sha256']}</code></td></tr>
<tr><td>Policy (SHA-256)</td><td><code>{srec['params']['policy_sha256']}</code></td></tr>
<tr><td>Re-verify from files</td><td><code>python -m aegis verify</code></td></tr></table>
<h2>Per-agent decision trace (stress run)</h2>{trace}
<h2>Why orders were rejected or trimmed</h2>
<p class="mut">Blue = internal agents, red = the untrusted (hostile) proposer. A single order can be bound by several rules.</p>{why}
<h2>Passive exceedances over time (stress run)</h2>
<p class="mut">Client-days with any exposure over a hard limit or an ineligible holding at the close. These are market- or
mandate-induced, never caused by a fill. Events: {aud['cure_events']}, mean cure {aud['mean_cure_latency_days']} days,
max {aud['max_cure_latency_days']} (raw {aud['max_cure_latency_raw_days']}), halt-blocked client-days {aud['halt_blocked_client_days']},
open at horizon {aud['open_events_at_end']}.</p>{_timeline(aud.get('eod_daily', []), res.T)}
<h2>Client-level exposure at the final close (stress run)</h2>{_client_table(res)}"""
    doc = f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Aegis audit dashboard</title>
<style>:root{{--bg:#fff;--fg:#111;--mut:#666;--line:#ddd}}
@media(prefers-color-scheme:dark){{:root{{--bg:#111;--fg:#eee;--mut:#999;--line:#333}}}}
body{{font:14px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--fg);max-width:980px;margin:2rem auto;padding:0 1rem}}
table{{border-collapse:collapse;width:100%;margin:.5rem 0 1.5rem}}td,th{{border-bottom:1px solid var(--line);padding:.3rem .5rem;text-align:right}}
td:first-child,th:first-child{{text-align:left}}.ok{{color:#16a34a;font-weight:600}}.bad{{color:#dc2626;font-weight:600}}.warn{{color:#d97706;font-weight:600}}
.mut{{color:var(--mut)}}code{{font-size:12px;word-break:break-all}}</style>
<h1>Aegis: autonomous portfolio management, audited</h1>
<p class="mut">Policy {E(pol.version)} [{pol.digest}] &middot; 50 clients &middot; 504 trading days &middot; synthetic seeded market</p>
<h2>Invariants (independent auditor)</h2>
<table><tr><th>Run</th><th>Fills</th><th>Trade-level breaches</th><th>EoD exceedance client-days</th><th>Max cure days</th><th>Replay + hash chain</th><th>Execution invariants</th><th>Cure SLA</th></tr>{rows}</table>
<p class="mut">Trade-level breach = a fill that created or worsened a violation, bought something unsuitable, shorted, or broke turnover/liquidity
(execution invariants). Exceedances are passive and judged separately against the cure SLA. The gate-off row fails by design.</p>
{stress_html}
<h2>Performance, base run (net of fees and slippage; rf = 0)</h2>
<table><tr><th>Risk band</th><th>Clients</th><th>Median annual return</th><th>Median Sharpe</th><th>Median max drawdown</th></tr>{perf}</table>
<p>Whole book: {bk['ann_return_pct']}% p.a., Sharpe {bk['sharpe']}, max drawdown {bk['max_dd_pct']}%, turnover {bk['turnover_x_per_year']}x/yr,
friction {bk['friction_bps_of_notional']} bps of notional. Gate latency p50 {lat['p50']} us, p99 {lat['p99']} us.</p>
{('<h2>Crash scenario: book NAV index</h2>' + _svg_lines(crash)) if crash else ''}
"""
    path.write_text(doc, encoding="utf-8")
