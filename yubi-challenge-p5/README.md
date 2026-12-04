# Aegis: autonomous portfolio management with a provable compliance gate
Yubi Engineering Campus Challenge, **Problem 5: Autonomous Portfolio Management System**.
50 client accounts, 504 simulated trading days, several cooperating agents, zero compliance breaches.

## Run it (one command, about 30 seconds)
```bash
make run            # docker build + run, writes reports/results.json and reports/report.html
```
Without Docker: `pip install -r requirements.txt && make run-local`. Tests: `make test` (30 tests, about 6 s). Scale benchmark: `make bench`.
Exit code is 1 if any gated run violates an invariant.

## How it works (plain words)
```
 market (seeded, faults, halts)      clients (50 mandates, changing over time)
            │                                   │
   AlphaAgent ─► RegimeAgent ─► ConstructionAgent ─► rebalance orders ─┐
   CurePlanner (hard breach / ineligible holding ─► forced sells) ─────┤
   RogueProposer (untrusted, hostile orders) ──────────────────────────┤
                                                                       ▼
                                   ComplianceGate  (only path to the ledger; integer-exact)
                                                                       ▼
                         execution (cost model) ─► append-only hash-chained Ledger
                                                                       ▼
                       Auditor (independent re-implementation: replay + every fill + every client-day)
```
* **Policy is data:** `config/policy.yaml`. Change a limit, re-run, the guarantees still hold.
* **Money is integer paise.** No floats on the money path.
* **Gate** approves the largest quantity that keeps every rule true on the post-trade portfolio.
* **Auditor** shares no rule code with the gate (differential verification).

## Layout
```
README.md  SUBMISSION.md  Dockerfile  Makefile  requirements.txt (pinned)  config/policy.yaml
src/aegis/   policy.py market.py clients.py core.py engine.py metrics.py report.py cli.py
src/aegis/agents/   signals.py construction.py compliance.py rogue.py auditor.py
tests/       test_gate.py (unit + property)   test_system.py (end-to-end invariants, determinism, look-ahead, faults)
```
## Useful commands
```bash
python -m aegis run --scenario all --seed 7            # single run, JSON audit
python -m aegis run --scenario rogue --no-gate         # ablation: watch the auditor catch the breaches
python -m aegis --policy my_policy.yaml demo           # live change of constraints
```
Scenarios: base, crash, rating_shock, mandate, faults, rogue, all.

## Honest limits
Synthetic market (no real data); the only embedded signal is weak sector persistence, so reported returns do not prove real alpha. Same-seed determinism holds for the pinned environment. Passive exceedances (a bond downgraded while illiquid) are cured by forced sells within days and are reported separately from trade-level breaches.
