# Problem 5: Autonomous Portfolio Management System
**Candidate Name:** Ajitesh Mohapatra
**Institution & Roll Identifier:** VIT Amaravati | 23BCB7178
**GitHub Repository Link:** https://github.com/Ajitesh1234/yubi-challenge-p5
**Target Commit Hash:** 28ca684506247d7ff90079aaa0cf31325a6e80f7 (code commit; last commit only adds this line)

## 1. Problem Definition
Run 50 client mandates for two simulated years with cooperating agents, with zero compliance breaches and zero unsuitable trades, even when an agent misbehaves (bug, prompt injection) or markets break.

## 2. Solution Approach with use case
1. Each client has a risk band (1-5), exclusions, banned symbols, cash floor, KYC status. Mandates change mid-run (downgrades, exclusions, KYC expiry).
2. Alpha agent ranks instruments, regime agent detects stress, construction agent builds targets, a cure planner sells whatever became illegal. All decide on the **previous close** and fill at the next day's price.
3. Every order, from any proposer, passes one **ComplianceGate**; only approved quantities reach the ledger.
4. An independent **Auditor** replays the ledger and re-checks every fill and client-day.

Trade-offs: deterministic gate, not an LLM (provable; LLM proposals are untrusted). Water-filling, not a convex solver (exact feasibility). Integer paise, not floats (exact reconciliation).

## 3. User Interface
`reports/report.html` plus exported evidence (`results.json`, ledger and decision CSVs). CLI: `python -m aegis demo|run|bench|verify`.

## 4. System Architecture & Technical Approach
Policy is data (`config/policy.yaml`, SHA-256 stamped): per band max risk rating, single-name, sector and asset-class caps (bps of NAV), strategic mix; global turnover cap, 5%-of-ADV liquidity, fat-finger band.
Gate: largest buy quantity q such that all rules hold on the **post-trade** portfolio at exact fill cost (binary search; rules are monotone in q), then a global new-breach check. **Every sell** is also checked post-trade, including its fee and slippage hit on NAV. A 25 bps margin absorbs same-day friction.
Cure: forced sells to 85% of a cap, triggered 25 bps early. The gate re-derives cure entitlement, so a forged "cure" label buys nothing.
Fairness: pro-rata liquidity split, rotating client priority. Bad ticks (NaN/0/negative) are forward-filled and untradable.

## 5. Invariants, Concurrency & Edge Conditions
(I1) every fill traces to a gate decision; (I2) no fill, either side, creates a breach; (I3) no unsuitable, excluded, banned, KYC-blocked or halted buy; (I4) no shorts, cash above floor; (I5) replay equals state to the paisa, hash chain intact; (I6) same seed, same ledger hash; (I7) causality: day-t decisions cannot depend on day-t prices.
Single-threaded deterministic loop; clients are independent except the shared liquidity budget (the sharding point).
Attacks tested: 10 hostile order types, 30% downgrades, new exclusions, KYC expiry, -30% crash with 70% liquidity loss, bond downgrade/default, bad ticks. Each invariant has a controlled attack: tampered ledger, forged cure, injected short or unsuitable fill, liquidity overrun, fat-finger, sell-cost breach. A gate-off ablation proves tests can fail. Limits can be changed live (tested).

## 6. Empirical Benchmarks & Performance Metrics
Environment: Python 3.12.3, numpy 2.5.4, one thread, Linux x86_64; 50 clients x 504 days; synthetic seeded data; Sharpe rf=0, net of costs.
- **Gate on, 9 runs: 0 trade-level breaches.** Stress: 34,812 fills; 11,558 hostile orders: 5,856 rejected, 5,141 trimmed, 561 benign approved.
- **Gate off: 131,692 breaches.**
- Stress: 12 passive events (downgraded illiquid bond), 23 client-days, cured in 1.9 days on average, 2 max.
- Base: 9.1% p.a., Sharpe 1.79, max drawdown -4.2%; unseen seeds 9.4-13.5%, Sharpe 1.75-2.14.
- Crash: regime agent cuts drawdown -14.2% to -9.6%; alpha adds 1.5 pts for 3.2x turnover. Signal is weak by construction, so returns are not evidence of real alpha.
- Gate latency p50 21 us, p95 49 us, p99 83 us; about 12k orders/s end to end. Demo 40 s; 40 tests pass in about 10 s.

## 7. Trade-Off Analysis & Scalability Limits
Dense arrays are fast but memory-hungry; margins cost invested capital.
At 10x (500 clients, `reports/bench.txt`): 83 s, 1.18M orders (26x: shared liquidity forces retries), 1.26 GB, audit 26 s. Bottlenecks: Python per-order gate, dense history, retry storms. Fix: shard clients across processes with a central liquidity allocator; carry residual demand; vectorise or port the gate; stream the ledger.

## 8. AI Assistance Audit Log
Tools: Claude (design, code), ChatGPT (independent code review), pytest, Hypothesis.
Flawed AI logic, found and fixed:
1. Planner ignored shared liquidity and cash: 57% of orders rejected. Fixed with pro-rata splitting, retries, cash-aware planning.
2. A 3%-of-NAV drift band meant small names were never bought; baseline sat at 63% cash with a fake-looking Sharpe 6.09. Fixed with a relative band.
3. Review found sells unchecked post-trade and decisions filled at the same close they observed. Fixed: all-fill checks, previous-close decisions, plus tests.
