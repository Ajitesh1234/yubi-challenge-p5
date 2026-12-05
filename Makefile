PY ?= python3
.PHONY: run run-full run-local run-local-full test bench verify clean

run:            ## build the container and run the quick end-to-end demo (build + run well under 3 minutes)
	docker build -t aegis . && docker run --rm -v "$(CURDIR)/reports:/app/reports" aegis

run-full:       ## full demo in the container (adds out-of-sample seeds and crash baselines, about 1 minute)
	docker build -t aegis . && docker run --rm -v "$(CURDIR)/reports:/app/reports" aegis python -m aegis demo --out /app/reports

run-local:      ## quick demo without Docker (needs: pip install --require-hashes -r requirements.txt)
	PYTHONPATH=src $(PY) -m aegis demo --quick

run-local-full: ## full demo without Docker
	PYTHONPATH=src $(PY) -m aegis demo

test:
	PYTHONPATH=src $(PY) -m pytest

bench:          ## 1x and 10x client scale; writes reports/bench.txt (about 2 minutes)
	PYTHONPATH=src $(PY) -m aegis bench --sizes 50 500

clean:
	rm -rf reports .pytest_cache .hypothesis __pycache__ src/aegis/__pycache__ src/aegis/agents/__pycache__

verify:         ## recompute the exported stress ledger's hash chain and compare with reports/results.json
	PYTHONPATH=src $(PY) -m aegis verify
