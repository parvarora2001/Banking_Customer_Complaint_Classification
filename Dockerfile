# ── Stage 1: Python dependencies ─────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build
COPY requirements.txt .

RUN pip install --upgrade pip \
 && pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: Runtime image ────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

LABEL org.opencontainers.image.title="Complaint Classifier API"
LABEL org.opencontainers.image.description="Banking consumer complaint classifier — FastAPI + sklearn"

# Non-root user for security
RUN useradd -m -u 1001 appuser

WORKDIR /app

# Copy installed packages from builder (keeps final image lean)
COPY --from=builder /install /usr/local

# Copy application source
COPY config/   config/
COPY ml/       ml/
COPY api/      api/

# Model artefacts are volume-mounted at runtime (see docker-compose.yml).
# This directory must exist so the path resolves even before mount.
RUN mkdir -p ml/models && chown -R appuser:appuser /app

# NLTK data — download at build time so runtime startup is instant
RUN python -c "import nltk; nltk.download('vader_lexicon', quiet=True)"

USER appuser

EXPOSE 8000

# Readiness probe: wait for /ready to return 200 before routing traffic.
# Interval generous because model loading can take 2–4s.
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/ready')"

CMD ["uvicorn", "api.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "2", \
     "--log-level", "info"]
