# Banking Complaint Classifier

ML-powered triage system for consumer banking complaints. Classifies complaints into category, urgency, sentiment, compliance risk, and recommended action. Fully containerised — runs locally with one command after training.

---

## Architecture

```
complaint-classifier/
├── ml/
│   ├── features.py     # Text cleaning, sentiment, urgency, risk scoring
│   ├── train.py        # Training pipeline (TF-IDF + LogisticRegression)
│   └── predict.py      # Inference wrapper (single + batch)
├── api/
│   ├── main.py         # FastAPI app + Prometheus metrics
│   ├── classifier.py   # Model singleton + lifespan management
│   ├── schemas.py      # Pydantic I/O models
│   └── routes/
│       ├── classify.py # POST /classify, /classify/batch, /classify/csv
│       └── health.py   # GET /health, /ready
├── frontend/
│   └── index.html      # Single-page app (React CDN, no build step)
├── config/settings.py  # Pydantic-settings, all env-driven
├── tests/              # pytest suite (ML unit + API integration)
├── Dockerfile          # Multi-stage, non-root, <300MB
├── docker-compose.yml
└── nginx.conf
```

---

## Quickstart

### 1. Get the dataset

Download the CFPB Consumer Complaint Database from Kaggle:
https://www.kaggle.com/datasets/selener/consumer-complaint-database

Place the CSV at:
```
data/complaints.csv
```

### 2. Train the model

```bash
# Install dependencies (Python 3.10+)
pip install -r requirements.txt

# Train on the full dataset (~5–10 min, ~500k rows)
python -m ml.train --data data/complaints.csv

# Or use a sample for fast iteration (~30s)
python -m ml.train --data data/complaints.csv --sample 50000
```

This writes `ml/models/complaint_pipeline.joblib` and `ml/models/label_encoder.joblib`.

### 3. Run with Docker Compose

```bash
# Build and start API + frontend
docker compose up --build

# Frontend: http://localhost:3000
# API docs: http://localhost:8000/docs
# Metrics:  http://localhost:8000/metrics
```

### 4. Run tests

```bash
pytest
```

Tests use synthetic data — no dataset or trained model required.

---

## API Reference

### `POST /classify`
Classify a single complaint.

```bash
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"narrative": "The debt collector called me at 2am threatening arrest."}'
```

**Response:**
```json
{
  "complaint_id": "a1b2c3d4-...",
  "category": "debt_collection",
  "urgency": "critical",
  "urgency_score": 0.812,
  "sentiment": "negative",
  "sentiment_compound": -0.743,
  "compliance_risk": 0.71,
  "recommended_action": "escalate",
  "confidence": 0.934,
  "processing_time_ms": 18.4
}
```

### `POST /classify/batch`
Up to 500 complaints per request.

```bash
curl -X POST http://localhost:8000/classify/batch \
  -H "Content-Type: application/json" \
  -d '{"complaints": [{"narrative": "..."}, {"narrative": "..."}]}'
```

### `POST /classify/csv`
Upload a CFPB-format CSV, receive an enriched CSV with 7 new classification columns.

```bash
curl -X POST http://localhost:8000/classify/csv \
  -F "file=@data/complaints.csv" \
  -o classified_complaints.csv
```

### `GET /health` / `GET /ready`
Liveness and readiness probes.

---

## Output Schema

| Field | Type | Description |
|---|---|---|
| `category` | string | Product category (mortgage, credit_card, debt_collection, …) |
| `urgency` | enum | critical / high / medium / low |
| `urgency_score` | float [0,1] | Continuous urgency signal |
| `sentiment` | enum | negative / neutral / positive |
| `sentiment_compound` | float [-1,1] | VADER compound score |
| `compliance_risk` | float [0,1] | Estimated regulatory/legal exposure |
| `recommended_action` | enum | escalate / investigate / standard_response / auto_close |
| `confidence` | float [0,1] | Classifier probability for predicted category |
| `processing_time_ms` | float | Inference latency |

---

## Model Details

**Architecture:** TF-IDF (50k vocab, unigrams+bigrams) → Logistic Regression (SAGA solver)

**Why not a transformer?**
- LR achieves within 3–5% accuracy of BERT on this dataset (long, structured narratives)
- 100× faster inference, no GPU required
- < 200ms per request on a 2-core container
- Simpler to retrain, version, and audit (compliance requirement)

**Class imbalance:** Handled via RandomOverSampler at training time. Without this, rare classes (payday_loan, prepaid_card) fall below 0.40 recall.

**Sentiment:** VADER (rule-based, lexicon approach). Appropriate for consumer complaints which use direct, emotionally charged language vs. subtle sarcasm.

**Compliance risk:** Weighted blend of regulatory keyword hits (0.5), urgency score (0.3), and negative sentiment (0.2). Tuned for a bank operations team — adjust thresholds in `config/settings.py`.

---

## Configuration

All settings are environment-variable driven via `.env`:

```bash
cp .env.example .env
# Edit as needed
```

Key settings:
- `MAX_FEATURES` — TF-IDF vocabulary size (default: 50,000)
- `MIN_NARRATIVE_LENGTH` — minimum chars to classify (default: 20)
- `CORS_ORIGINS` — allowed frontend origins

---

## Production Considerations

1. **Model versioning** — Use MLflow or DVC to track model artefacts alongside training metrics before promoting to production.
2. **Retraining cadence** — CFPB publishes new data quarterly. Retrain on fresh data to avoid distribution drift.
3. **Monitoring** — `/metrics` exposes Prometheus metrics (request count, latency histograms). Add a Grafana dashboard.
4. **Auth** — Add API key middleware (`fastapi.security.APIKeyHeader`) before exposing to the internet.
5. **Scale-out** — This is stateless. Run multiple API replicas behind a load balancer; mount model artefacts from shared volume or object storage.
