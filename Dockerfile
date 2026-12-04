# Reproducibility: exact Python patch version + hash-locked dependencies (every transitive package, every file hash).
# For an immutable base image also pin the digest:  docker pull python:3.12.3-slim && docker inspect --format '{{index .RepoDigests 0}}' python:3.12.3-slim
FROM python:3.12.3-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
WORKDIR /app
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir --require-hashes -r requirements.txt -r requirements-dev.txt
COPY . .
# one command: full demo (base + out-of-sample + stress + ablation) with independent audit; exit code 1 on any breach
CMD ["python", "-m", "aegis", "demo", "--out", "/app/reports"]
