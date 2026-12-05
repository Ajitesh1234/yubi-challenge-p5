"""Self-contained HTML report (no JS, no external assets): invariants table, ablation, performance, equity curves."""
from __future__ import annotations

import html

COLORS = ["#2563eb", "#dc2626", "#16a34a", "#9333ea"]


def _svg(curves: dict[str, list[float]], w=640, h=220) -> str:
    lo = min(min(c) for c in curves.values())
    hi = max(max(c) for c in curves.values())
    pad = 28
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Book NAV index, crash scenario">']
    for k in range(5):
        y = pad + (h - 2 * pad) * k / 4
        parts.append(f'<line x1="{pad}" x2="{w - 6}" y1="{y:.0f}" y2="{y:.0f}" stroke="currentColor" opacity=".12"/>')
        parts.append(f'<text x="2" y="{y + 4:.0f}" font-size="10" fill="currentColor">{hi - (hi - lo) * k / 4:.2f}</text>')
    for n, (name, c) in enumerate(curves.items()):
        pts = " ".join(f"{pad + (w - pad - 6) * i / (len(c) - 1):.1f},{pad + (h - 2 * pad) * (hi - v) / (hi - lo + 1e-12):.1f}"
                       for i, v in enumerate(c[::3] if len(c) > 300 else c) for i in [i * (3 if len(c) > 300 else 1)])
        parts.append(f'<polyline fill="none" stroke="{COLORS[n % 4]}" stroke-width="1.6" points="{pts}"/>')
        parts.append(f'<text x="{pad + 8 + 190 * n}" y="{h - 6}" font-size="11" fill="{COLORS[n % 4]}">{html.escape(name)}</text>')
    return "".join(parts) + "</svg>"


def write_html(path, pol, recs) -> None:
    rows = ""
    for r in recs:
        a = r["audit"]
        ok = "PASS" if a["exec_invariants_ok"] else "FAIL"
        cls = "ok" if a["exec_invariants_ok"] else "bad"
        sla = "PASS" if a["cure_sla_ok"] else "FAIL"
        rows += (f"<tr><td>{html.escape(r['name'])}</td><td>{a['n_fills']:,}</td><td>{a['active_breaches']:,}</td>"
                 f"<td>{a['eod_client_days']}</td><td>{a['max_cure_latency_days']}</td>"
                 f"<td>{'yes' if a['chain_ok'] and a['reconcile_ok'] else 'NO'}</td><td class='{cls}'>{ok}</td>"
                 f"<td class='{'ok' if a['cure_sla_ok'] else 'bad'}'>{sla}</td></tr>")
    perf = ""
    base = recs[0]["summary"]
    for name, v in base["by_band"].items():
        perf += (f"<tr><td>{html.escape(name)}</td><td>{v['clients']}</td><td>{v['ann_return_pct']}%</td>"
                 f"<td>{v['sharpe']}</td><td>{v['max_dd_pct']}%</td></tr>")
    crash = {r["name"].replace("crash: ", ""): r["curve"] for r in recs if r["name"].startswith("crash:")}
    bk = base["book"]
    lat = recs[0]["summary"]["latency_us"]
    doc = f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Aegis report</title>
<style>:root{{--bg:#fff;--fg:#111;--mut:#666;--line:#ddd}}
@media(prefers-color-scheme:dark){{:root{{--bg:#111;--fg:#eee;--mut:#999;--line:#333}}}}
body{{font:14px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--fg);max-width:860px;margin:2rem auto;padding:0 1rem}}
table{{border-collapse:collapse;width:100%;margin:.5rem 0 1.5rem}}td,th{{border-bottom:1px solid var(--line);padding:.35rem .5rem;text-align:right}}
td:first-child,th:first-child{{text-align:left}}.ok{{color:#16a34a;font-weight:600}}.bad{{color:#dc2626;font-weight:600}}
.mut{{color:var(--mut)}}</style>
<h1>Aegis: autonomous portfolio management, audited</h1>
<p class="mut">Policy {html.escape(pol.version)} [{pol.digest}] &middot; 50 clients &middot; 504 trading days &middot; synthetic seeded market</p>
<h2>Invariants (independent auditor)</h2>
<table><tr><th>Run</th><th>Fills</th><th>Trade-level breaches</th><th>EoD exceedance client-days</th><th>Max cure days</th><th>Replay + hash chain</th><th>Execution invariants</th><th>Cure SLA</th></tr>{rows}</table>
<p class="mut">Trade-level = a fill that created or worsened a breach, bought something unsuitable, shorted, or broke turnover/liquidity.
EoD exceedances are market- or mandate-induced (price jump, rating downgrade, risk-profile cut) and are cured by forced sells.</p>
<h2>Performance, base run (net of fees and slippage; rf = 0)</h2>
<table><tr><th>Risk band</th><th>Clients</th><th>Median annual return</th><th>Median Sharpe</th><th>Median max drawdown</th></tr>{perf}</table>
<p>Whole book: {bk['ann_return_pct']}% p.a., Sharpe {bk['sharpe']}, max drawdown {bk['max_dd_pct']}%, turnover {bk['turnover_x_per_year']}x/yr,
friction {bk['friction_bps_of_notional']} bps of notional. Gate latency p50 {lat['p50']} us, p99 {lat['p99']} us.</p>
<h2>Crash scenario: book NAV index</h2>{_svg(crash)}
"""
    path.write_text(doc, encoding="utf-8")
