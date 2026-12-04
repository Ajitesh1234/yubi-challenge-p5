# Problem 5: Autonomous Portfolio Management System
Name: Ajitesh Mohapatra | Roll No: 23BCB7178
Problem 5 – Autonomous Portfolio Management System
Repo: https://github.com/Ajitesh1234/yubi-challenge-p5
Commit SHA: 
## 1. Problem Definition
Run 50 client mandates for two simulated years with multiple agents, with zero compliance breaches and zero unsuitable trades, even when an agent misbehaves (bugs, prompt injection) or markets break.

## 2. Solution Approach with use case
1. Each client has a risk band (1-5), exclusions, banned symbols, cash floor, KYC status. Mandates change mid-run (downgrades, new exclusions, KYC expiry).
2. Alpha agent ranks instruments; regime agent detects stress; construction agent builds targets; a cure planner sells whatever became illegal.
3. Every order, from any proposer, passes one **ComplianceGate**; only approved quantities reach the ledger.
4. An independent **Auditor** replays the ledger and re-checks every fill and every client-day.

Trade-offs: the gate is deterministic code, not an LLM (provable, reproducible; LLM proposals are untrusted). Water-filling instead of a convex solver: exact feasibility, no solver failures. Integer paise instead of floats: exact reconciliation.

## 3. User Interface
`reports/report.html`: invariants table, ablation, per-band performance, crash curves. CLI: `python -m aegis demo|run|bench`.

## 4. System Architecture & Technical Approach
Policy is data (`config/policy.yaml`, hashed). Per band: max risk rating, single-name/sector/asset-class caps (bps of NAV), strategic mix. Global: turnover cap, liquidity (5% of ADV book-wide), fat-finger band.
Gate: for a buy, find the largest q such that all rules hold on the **post-trade** portfolio at the exact fill cost (binary search; all rules are monotone in q). Sells: no shorts. Caps are enforced with a 25 bps margin that absorbs same-day friction.
Cure: hard breach or ineligible holding forces sells down to 85% of the cap. The gate recomputes entitlement itself, so a forged "cure" label buys no exemption.
Fairness: book-wide liquidity is split pro-rata, with rotating client priority.
Data: seeded factor market (regimes, sector persistence only), halts, bad ticks (NaN/0/negative) forward-filled and made untradable.

## 5. Invariants, Concurrency & Edge Conditions
Guaranteed: (I1) no fill without a gate decision at least that large; (I2) no fill creates or worsens a breach; (I3) no unsuitable, excluded, banned, KYC-blocked or halted buy; (I4) no short, cash never below floor; (I5) ledger replay equals state to the paisa, hash chain intact; (I6) same seed gives the same ledger hash; (I7) no look-ahead.
Concurrency: single-threaded deterministic loop; clients are independent except the shared liquidity budget (the sharding point at scale).
Tested adversaries: 10 hostile order types (concentration bomb, shorts, fat finger, malformed, churn flood, leverage, forged cure...), 30% downgrades, new exclusions, KYC expiry, 20-day -30% crash with 70% liquidity loss, bond downgrade/default with halt, bad ticks. Hypothesis property tests run random order streams; a gate-off ablation proves the tests can fail. Any limit can be changed live (tested).

## 6. Empirical Benchmarks & Performance Metrics
Environment: Python 3.12, numpy 2.5.4, one CPU thread; 50 clients x 504 days; synthetic data, seeds 7/101/202/303 (out-of-sample), 11 (stress); Sharpe uses rf=0, net of fees and slippage.
- **Gate on, all scenarios: 0 trade-level breaches.** Stress run: 32,896 fills; 11,558 hostile orders: 5,952 rejected, 4,988 trimmed, 77 approved (benign).
- Same run, **gate off: 105,831 breaches**.
- Stress: 23 client-days of passive unsuitable holdings (downgraded illiquid bond), cured within 2 days.
- Base: 8.9% p.a., Sharpe 1.75, max drawdown -4.4%; out-of-sample seeds 9.4-13.7% p.a., Sharpe 1.7-2.2.
- Crash: regime agent cuts drawdown -14.1% to -9.7% (Sharpe 1.83 to 2.12). Alpha adds +1.6 pts p.a. for 3x turnover. Caveat: signal is weak by construction; returns are not evidence of real alpha.
- Gate latency p50 8 us, p99 about 30 us; about 16k orders/s end to end. Demo: 28 s. Tests: 30 pass in 6 s.

## 7. Trade-Off Analysis & Scalability Limits
Dense arrays are fast but cost memory; the soft-cap buffer costs some invested capital.
At 10x (500 clients): 71 s, 1.16M orders (27x, not 10x: shared liquidity forces retries), 1.1 GB peak. Bottlenecks: pure-Python per-order gate, dense history arrays, retry storms. Remediation: shard clients across processes with a central liquidity allocator; carry residual demand instead of re-planning; vectorise or port the gate (Rust/numba); stream the ledger instead of dense history.

## 8. AI Assistance Audit Log
Tools: Claude (Anthropic) for design and code; pytest and Hypothesis for verification.
Flawed AI logic, found and fixed:
1. First planner ignored shared liquidity and cash: 57% of orders rejected. Diagnosed with a per-reason histogram; fixed with pro-rata splitting, retries, a cash-aware planner.
2. A 3%-of-NAV drift band meant 1% equal-weight names were never bought; the no-alpha baseline sat at 63% cash and reported a suspicious Sharpe of 6.09 / drawdown -0.1%. Fixed with a relative band (50% of position).
