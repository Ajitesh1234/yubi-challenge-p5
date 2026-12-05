# Problem 5: Autonomous Portfolio Management System
**Candidate Name:** Ajitesh Mohapatra
**Institution & Roll Identifier:** VIT Amaravati | 23BCB7178
**GitHub Repository Link:** https://github.com/Ajitesh1234/yubi-challenge-p5
**Target Commit Hash:** [SHA]

## 1. Problem Definition
Run 50 client mandates for two simulated years with cooperating agents, with zero compliance breaches and zero unsuitable trades, even when an agent misbehaves (bug, prompt injection) or markets break.

## 2. Solution Approach with use case
1. Each client has a risk band (1-5), exclusions, banned symbols, cash floor, KYC status. Mandates change mid-run (downgrades, exclusions, KYC expiry).
2. Alpha, regime, construction and cure agents plan **before the open from information through the previous close**; reference data (mandates, KYC, ratings) is effective at the open. Orders fill at day t's price. A breach first seen at a close is cured the next day, never at that same close.
3. Every order, from any proposer, passes one **ComplianceGate**; only approved quantities reach the ledger.
4. An independent **Auditor** replays the ledger and re-checks every fill and client-day.

Trade-offs: deterministic gate, not an LLM (provable; LLM proposals are untrusted). Water-filling, not a convex solver (exact feasibility). Integer paise, not floats.

## 3. User Interface
`reports/report.html`, `results.json`, replayable ledger and decision CSVs. CLI: `python -m aegis demo|run|bench|verify`.

## 4. System Architecture & Technical Approach
Policy is data (`config/policy.yaml`): per band max risk rating, single-name, sector, asset-class caps, strategic mix; global turnover, 5%-of-ADV liquidity, fat-finger band. Validated, read-only, content-hashed (overrides get a fresh hash).
Gate: largest buy q such that all rules hold on the **post-trade** portfolio at exact fill cost (binary search; rules monotone in q). For **every fill**, the exact severity of each violation (excess over cap divided by NAV, integer cross-multiplication) must not increase, fees and slippage included. Ordinary fills: all violations; a genuine cure: the violations it trades. A strict global rule is impossible for cures: every trade shrinks NAV, so two coexisting violations would deadlock.
Cure entitlement is re-derived by the gate; a forged "cure" label buys nothing. Pro-rata liquidity, rotating priority.

## 5. Invariants, Concurrency & Edge Conditions
(I1) every fill traces to one gate decision; (I2) no fill, either side, worsens any violation; (I3) no unsuitable, excluded, banned, KYC-blocked or halted buy; (I4) no shorts, cash above floor; (I5) replay equals state to the paisa, hash chain intact; (I6) same seed, same ledger hash; (I7) day-t market data cannot change day-t orders (tested for prices, halts, bans, liquidity).
Two separate verdicts: **execution invariants** and **cure SLA** (market/mandate-induced exceedances cured within 2 tradable days; halted positions pause the clock).
Single-threaded deterministic loop; clients independent except the shared liquidity budget.
Attacks tested: 10 hostile order types, downgrades, exclusions, KYC expiry, -30% crash, bond default, bad ticks; tampered ledgers, malformed rows, forged decisions, altered prices and fees (audit fails, never crashes); gate-off ablation.

## 6. Empirical Benchmarks & Performance Metrics
Python 3.12.3, numpy 2.5.4, one thread; 50 clients x 504 days; synthetic seeded data; Sharpe rf=0, net of costs. All numbers from the final commit.
- **Gate on, 8 runs: 0 execution breaches; SLA pass.** Stress: 34,215 fills; 11,558 hostile orders: 5,906 rejected, 5,087 trimmed, 565 benign approved.
- **Gate off: 199,765 breaches.**
- Passive exceedances (price jumps, downgrades): stress 29 events, mean 1.4 days, max 2.
- Base 9.1% p.a., Sharpe 1.79, drawdown -4.2%; unseen seeds 9.5-13.5%, Sharpe 1.74-2.15.
- Crash: regime agent cuts drawdown -14.2% to -9.5%; alpha adds 1.5 pts for 3.2x turnover. Signal is weak by construction: not evidence of real alpha.
- Gate latency p50 31 us, p95 87 us, p99 142 us (`reports/bench.txt`); about 12k orders/s. Demo 38 s; 78 tests pass in about 20 s.

## 7. Trade-Off Analysis & Scalability Limits
Exact severity checks cost latency; dense arrays cost memory; margins cost invested capital.
At 10x (500 clients): 81 s, 1.17M orders (26x: shared liquidity forces retries), 1.1 GB, audit 22 s, p99 107 us. Bottlenecks: Python per-order gate, dense history, retry storms. Fix: shard clients across processes with a central liquidity allocator; carry residual demand; vectorise or port the gate; stream the ledger.

## 8. AI Assistance Audit Log
Tools: Claude (design, code), ChatGPT (independent review), pytest, Hypothesis.
Flawed AI logic, found and fixed:
1. Planner ignored shared liquidity and cash: 57% of orders rejected. Fixed with pro-rata splitting and cash-aware planning.
2. A 3%-of-NAV drift band meant small names were never bought; a baseline held 63% cash with a fake-looking Sharpe 6.09.
3. Review found sells unchecked post-trade, orders filled at the close they observed, and boolean breach flags that missed worsening. My stricter auditor then caught the gate skipping its global check on fully-approved buys (4 fills). All fixed, each with a regression test.
