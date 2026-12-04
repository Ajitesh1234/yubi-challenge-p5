FROM python:3.12.3-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# one command: full demo (base + out-of-sample + stress + ablation) with independent audit; exit code 1 on any breach
CMD ["python", "-m", "aegis", "demo", "--out", "/app/reports"]
