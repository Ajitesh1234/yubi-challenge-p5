PY ?= python3
.PHONY: run run-local test bench verify clean

run:            ## build the container and run everything end to end (about 1 minute)
	docker build -t aegis . && docker run --rm -v "$(CURDIR)/reports:/app/reports" aegis

run-local:      ## same without Docker (needs: pip install --require-hashes -r requirements.txt)
	PYTHONPATH=src $(PY) -m aegis demo

test:
	PYTHONPATH=src $(PY) -m pytest

bench:          ## 1x and 10x client scale; writes reports/bench.txt (about 2 minutes)
	PYTHONPATH=src $(PY) -m aegis bench --sizes 50 500

clean:
	rm -rf reports .pytest_cache .hypothesis __pycache__ src/aegis/__pycache__ src/aegis/agents/__pycache__

verify:         ## recompute the exported stress ledger's hash chain and compare with reports/results.json
	PYTHONPATH=src $(PY) -m aegis verify
