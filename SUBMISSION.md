# Problem 5: Autonomous Portfolio Management System
**Candidate Name:** Ajitesh Mohapatra
**Institution & Roll Identifier:** VIT Amaravati | 23BCB7178
**GitHub Repository Link:** https://github.com/Ajitesh1234/yubi-challenge-p5
**Target Commit Hash:** [SHA]

## 1. Problem Definition
Run 50 client mandates for two simulated years with cooperating agents: zero compliance breaches and zero unsuitable trades, even when an agent misbehaves (bug, prompt injection) or markets break.

## 2. Solution Approach with use case
1. Each client has a risk band (1-5), exclusions, banned symbols, cash floor, KYC status. Mandates change mid-run (downgrades, exclusions, KYC expiry).
2. Alpha, regime, construction and cure agents plan **pre-open from market data through the previous close**; reference data (mandates, KYC, ratings) is effective at the open. Orders fill at day t's price. A breach first seen at a close is cured the next day.
3. Every order, from any proposer, passes one **ComplianceGate**; only approved quantities reach the ledger.
4. An independent **Auditor** replays the ledger and re-checks every fill and client-day.

Trade-offs: deterministic gate, not an LLM (provable; LLM proposals untrusted); water-filling, not a convex solver (exact feasibility); integer paise, not floats.

## 3. User Interface
`reports/report.html`: dashboard from real run records (verdicts, agent trace, rejection reasons, exceedance timeline, client exposures, ledger hashes). CLI: `python -m aegis demo|run|bench|verify`.

## 4. System Architecture & Technical Approach
Policy is data (`config/policy.yaml`): per band risk rating, single-name, sector and asset-class caps, strategic mix; global turnover, 5%-of-ADV liquidity, fat-finger band. Validated, read-only, hashed.
Gate: largest buy q such that all rules hold on the **post-trade** portfolio at exact fill cost (binary search; rules monotone in q). For **every fill**, the exact severity of each violation (excess over cap / NAV, integer cross-multiplication) must not increase, fees and slippage included. Ordinary fills: all violations. A **genuine cure** (a sell of an ineligible position or one in actual violation) is judged on the violations it trades; a strict global rule would deadlock cures, since every trade shrinks NAV. A pre-emptive early-warning cure gets no relaxation.
The gate re-derives cure entitlement; forged labels buy nothing. Liquidity splits pro-rata.

## 5. Invariants, Concurrency & Edge Conditions
**Two kinds of events, judged separately.** *Active breach*: a fill that did something wrong (execution invariants). *Passive exceedance*: a price jump or downgrade pushes a client past a limit between trades; it is cured next day and audited against a 2-tradable-day SLA (halts pause the clock; unresolved events are reported). "Zero breaches" means zero active breaches; passive exceedances are counted below.
(I1) every fill traces to one gate decision; (I2) no fill worsens any violation; (I3) no unsuitable, excluded, banned, KYC-blocked or halted buy; (I4) no shorts, cash above floor; (I5) replay equals state to the paisa, hash chain intact; (I6) same seed, same ledger; (I7) day-t market data cannot change day-t orders.
Attacks tested: 10 hostile order types, downgrades, KYC expiry, -30% crash, bond default, bad ticks; tampered ledgers, forged decisions, altered prices; gate-off ablation. Deterministic loop.

## 6. Empirical Benchmarks & Performance Metrics
Python 3.12.3, numpy 2.5.4, one thread; 50 clients x 504 days; synthetic seeded data; Sharpe rf=0, net of costs; timings vary ~40% per run.
- **Gate on, 8 runs: 0 active breaches, SLA pass.** Stress: 34,023 fills; 11,558 hostile orders: 5,895 rejected, 5,098 trimmed, 565 benign approved.
- **Gate off: 199,765 breaches.**
- **Passive exceedances:** base 2 events (1 day each); stress 35 client-days, 25 events, mean 1.4 days, max 2.
- Base 9.1% p.a., Sharpe 1.79, drawdown -4.2%; unseen seeds 9.5-13.5%, Sharpe 1.74-2.15.
- Crash: regime agent cuts drawdown -14.2% to -9.5%; alpha adds 1.5 pts for 3.2x turnover. Signal is weak by construction: not evidence of real alpha.
- Gate latency p50 44 us, p99 202 us (`reports/bench.txt`). Demo 40-55 s; 83 tests pass in ~27 s.

## 7. Trade-Off Analysis & Scalability Limits
At 10x (500 clients): 113 s, 1.17M orders (26x: shared liquidity forces retries), 1.16 GB, audit 33 s, p99 153 us. Bottlenecks: Python gate, dense history, retries. Fix: shard clients with a central liquidity allocator; carry residual demand; port the gate; stream the ledger.

## 8. AI Assistance Audit Log
Tools: Claude (design, code), ChatGPT (independent review), pytest, Hypothesis.
Flawed AI logic, found and fixed:
1. Planner ignored shared liquidity and cash: 57% of orders rejected. Fixed: pro-rata split, cash-aware planning.
2. A 3%-of-NAV drift band meant small names were never bought: 63% cash, a fake-looking Sharpe 6.09.
3. Review found sells unchecked post-trade, orders filled at the close they observed, boolean flags missing worsening, and cure relaxations reachable by unrelated or mislabelled orders. My stricter auditor then caught the gate skipping its global check on fully approved buys. All fixed, with regression tests.
