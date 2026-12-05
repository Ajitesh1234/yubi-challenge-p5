# Aegis: autonomous portfolio management with a provable compliance gate
Yubi Engineering Campus Challenge, **Problem 5: Autonomous Portfolio Management System**.
50 client accounts, 504 simulated trading days, several cooperating agents, zero active compliance breaches (market-induced exceedances are tracked separately and cured within 2 tradable days).

## Run it (one command)
```bash
make run            # docker build + quick demo (about 30 s): base, stress with hostile agent, gate-off ablation, audit
make run-full       # adds 3 unseen seeds and the crash baselines (about 1 minute)
```
Without Docker (Windows, macOS, Linux): `pip install --require-hashes -r requirements.txt -r requirements-dev.txt && make run-local` (or `PYTHONPATH=src python -m aegis demo --quick`; drop `--quick` for the full demo).
Tests: `make test` (89 tests, about 35 s). Scale benchmark: `make bench` (writes `reports/bench.txt`). Ledger check: `make verify`.
Exit codes: `0` all good, `1` an execution invariant was broken, `2` only the passive cure SLA was missed.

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
* **Timing is causal:** planners (alpha, regime, construction, cure) see market data through the previous close plus reference data effective at the open (mandates, KYC, ratings); fills happen at day t's price; the gate checks the execution-time state. A breach first seen at a close is cured the next day.
* **Ordinary fills may not worsen any violation** (exact integer severity, fees and slippage included). Genuine cures are judged on the violations they trade, because a strict global rule would deadlock when two violations coexist.
* **Privileges:** only internal agents can hold cure privileges; an external order labelled "cure" is an ordinary sell (the auditor enforces it from the decision's origin).
* **Cures:** a genuine cure (sell of an ineligible position or one in actual violation) is judged on the violations it trades, and may never create a NEW violation anywhere (nudging an unrelated existing one by friction is counted and reported); a pre-emptive early-warning cure gets no relaxation; the gate re-derives entitlement, so labels are not trusted.
* **Two verdicts:** execution invariants (what the system did) and cure SLA (market-induced exceedances cured within 2 tradable days; a halted position pauses the clock).
* **Policy is data:** `config/policy.yaml`. Change a limit, re-run, the guarantees still hold.
* **Money is integer paise.** No floats on the money path.
* **Gate** approves the largest quantity that keeps every rule true on the post-trade portfolio.
* **Auditor** shares no rule code with the gate (differential verification).

## Layout
```
README.md  SUBMISSION.md  Dockerfile  Makefile  requirements.txt (pinned)  config/policy.yaml
src/aegis/   policy.py market.py clients.py core.py engine.py metrics.py report.py cli.py
src/aegis/agents/   signals.py construction.py compliance.py rogue.py auditor.py
tests/       test_gate.py (unit + property)  test_system.py (end-to-end invariants, determinism, faults, live policy change)
             test_attacks.py (one controlled attack per invariant)  test_hardening.py (severity, timeline, audit validation, policy, CLI/evidence)
reports/     results.json  report.html (audit dashboard)  bench.txt  ledger_/decisions_stress_seed11.csv.gz (replayable evidence)
```
## Useful commands
```bash
python -m aegis run --scenario all --seed 7            # single run, JSON audit
python -m aegis run --scenario rogue --no-gate         # ablation: watch the auditor catch the breaches
python -m aegis --policy my_policy.yaml demo           # live change of constraints
```
Scenarios: base, crash, rating_shock, mandate, faults, rogue, all.

## Reproducibility and evidence
`requirements.txt` / `requirements-dev.txt` are hash-locked (every transitive package). `python -m aegis verify` recomputes the exported ledger's SHA-256 hash chain AND checks every ledger row against its decision record (day, client, instrument, side, quantity, approval status, no reuse, no unfilled approvals), against `reports/results.json`, which also records the policy SHA-256, seeds and parameters of every run.

## Honest limits
Synthetic market (no real data); the only embedded signal is weak sector persistence, so reported returns do not prove real alpha. Same-seed determinism holds for the pinned environment. Passive exceedances (a bond downgraded while illiquid) are cured by forced sells within days and are reported separately from trade-level breaches.
