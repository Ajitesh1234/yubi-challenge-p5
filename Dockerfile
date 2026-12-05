# Reproducibility: exact Python patch version + hash-locked dependencies (every transitive package, every file hash).
# For an immutable base image also pin the digest:  docker pull python:3.12.3-slim && docker inspect --format '{{index .RepoDigests 0}}' python:3.12.3-slim
FROM python:3.12.3-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
WORKDIR /app
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir --require-hashes -r requirements.txt -r requirements-dev.txt
COPY . .
# one command: quick demo (base + stress with hostile agent + gate-off ablation) with independent audit.
# Exit code: 0 ok, 1 an execution invariant broke, 2 only the cure SLA was missed. Full demo: python -m aegis demo
CMD ["python", "-m", "aegis", "demo", "--quick", "--out", "/app/reports"]
