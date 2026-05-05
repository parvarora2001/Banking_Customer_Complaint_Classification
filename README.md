# Banking Customer Complaint Classifier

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
├── config/
│   └── settings.py     # Pydantic-settings, all env-driven
├── tests/              # pytest suite — 28 tests, ML unit + API integration
├── Dockerfile          # Multi-stage, non-root, <300MB
├── docker-compose.yml
├── nginx.conf
├── .env.example        # Environment variable template — copy to .env
└── requirements.txt
```

> **Note:** `data/complaints.csv` and `ml/models/*.joblib` are excluded from the
> repository via `.gitignore`. Download the dataset manually (see step 1 below)
> and train the model locally before running the API.

---

## Quickstart

### 1. Get the dataset

Download the CFPB Consumer Complaint Database from Kaggle:
https://www.kaggle.com/datasets/selener/consumer-complaint-database

Place the downloaded file at:
```
data/complaints.csv
```

### 2. Install dependencies

This project uses [uv](https://github.com/astral-sh/uv) for dependency management.

```bash
# Install uv if you don't have it
pip install uv

# Create virtual environment and install all dependencies
uv venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```

Or with plain pip:
```bash
pip install -r requirements.txt
```

### 3. Configure environment

```bash
cp .env.example .env
# Edit .env if you need to override any defaults
```

### 4. Train the model

```bash
# Full dataset (~5–10 min, ~500k rows)
python -m ml.train --data data/complaints.csv

# Fast iteration with a sample (~30s)
python -m ml.train --data data/complaints.csv --sample 50000
```

This writes two artefacts:
- `ml/models/complaint_pipeline.joblib`
- `ml/models/label_encoder.joblib`

### 5. Run with Docker Compose

```bash
docker compose up --build

# Frontend: http://localhost:3000
# API docs: http://localhost:8000/docs
# Metrics:  http://localhost:8000/metrics
```

### 6. Run tests

```bash
uv run pytest
```

Tests use synthetic training data — no dataset or trained model required. All 28 tests should pass.

---

## API Reference

### `GET /health`
Liveness probe — returns 200 if the API process is running.

### `GET /ready`
Readiness probe — returns 503 until the model is fully loaded. Use this for Docker `HEALTHCHECK` and load-balancer configuration.

---

### `POST /classify`
Classify a single complaint narrative.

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

---

### `POST /classify/batch`
Classify up to 500 complaints in a single request. Uses one vectoriser pass internally — significantly faster than looping over `/classify`.

```bash
curl -X POST http://localhost:8000/classify/batch \
  -H "Content-Type: application/json" \
  -d '{
    "complaints": [
      {"narrative": "Credit card fees were not disclosed at signup."},
      {"narrative": "Debt collector called me at midnight threatening arrest."}
    ]
  }'
```

---

### `POST /classify/csv`
Upload a CFPB-format CSV, receive an enriched CSV with 7 new classification columns appended.

Accepted column name: `Consumer complaint narrative`

```bash
curl -X POST http://localhost:8000/classify/csv \
  -F "file=@data/complaints.csv" \
  -o classified_complaints.csv
```

New columns added to the output CSV:

| Column | Description |
|---|---|
| `predicted_category` | Product category |
| `urgency` | critical / high / medium / low |
| `urgency_score` | Continuous score [0, 1] |
| `sentiment` | negative / neutral / positive |
| `sentiment_compound` | VADER compound score [-1, 1] |
| `compliance_risk` | Regulatory risk score [0, 1] |
| `recommended_action` | escalate / investigate / standard_response / auto_close |
| `confidence` | Classifier confidence [0, 1] |

---

## Output Schema

| Field | Type | Description |
|---|---|---|
| `complaint_id` | string | Caller-supplied ID or auto-generated UUID |
| `category` | string | mortgage / credit_card / debt_collection / credit_reporting / student_loan / bank_account / consumer_loan / payday_loan / money_transfer / prepaid_card / other |
| `urgency` | enum | critical / high / medium / low |
| `urgency_score` | float [0,1] | Continuous urgency signal |
| `sentiment` | enum | negative / neutral / positive |
| `sentiment_compound` | float [-1,1] | VADER compound score |
| `compliance_risk` | float [0,1] | Estimated regulatory/legal exposure |
| `recommended_action` | enum | escalate / investigate / standard_response / auto_close |
| `confidence` | float [0,1] | Classifier probability for predicted category |
| `processing_time_ms` | float | End-to-end inference latency |

---

## Model Details

**Architecture:** TF-IDF (50k vocab, unigrams + bigrams) → Logistic Regression (SAGA solver)

**Why not a transformer?**
- LR achieves within 3–5% accuracy of BERT on this dataset (long, structured narratives)
- 100× faster inference, no GPU required
- Under 200ms per request on a 2-core container
- Simpler to retrain, version, and audit — important for compliance environments

**Class imbalance:** Handled via `RandomOverSampler` at training time. Without this, rare classes (`payday_loan`, `prepaid_card`) fall below 0.40 recall because CFPB data is heavily skewed toward debt collection and credit reporting.

**Sentiment:** VADER (rule-based lexicon). Appropriate for consumer complaints which use direct, emotionally charged language rather than subtle sarcasm.

**Compliance risk score:** Weighted blend of regulatory keyword hits (0.5), urgency score (0.3), and negative sentiment (0.2). Thresholds are tunable in `config/settings.py`.

**Text preprocessing:** Lowercasing → CFPB `XX` redaction token removal → 4+ digit number normalisation (`num`) → punctuation removal → whitespace normalisation.

---

## Configuration

All settings are environment-variable driven. No hardcoded paths or secrets anywhere in the codebase.

```bash
cp .env.example .env
```

| Variable | Default | Description |
|---|---|---|
| `API_HOST` | `0.0.0.0` | Uvicorn bind host |
| `API_PORT` | `8000` | Uvicorn port |
| `API_WORKERS` | `2` | Uvicorn worker count |
| `CORS_ORIGINS` | `["http://localhost:3000"]` | Allowed frontend origins |
| `MAX_FEATURES` | `50000` | TF-IDF vocabulary cap |
| `MIN_NARRATIVE_LENGTH` | `20` | Minimum characters to classify |
| `TEST_SIZE` | `0.2` | Train/test split ratio |
| `RANDOM_STATE` | `42` | Reproducibility seed |

---

## Project Setup Notes

- **Python version:** 3.10+ required (3.12 tested and passing)
- **Package manager:** `uv` recommended. Always run tests with `uv run pytest` to ensure the correct virtual environment is used — not the system Python or a conda base environment
- **Dataset:** Not committed to the repository (702MB). Download from Kaggle and place at `data/complaints.csv`
- **Model artefacts:** Not committed (`ml/models/*.joblib`). Generated by running `python -m ml.train`
- **`.env`:** Never committed. Copy from `.env.example` and edit locally

---

## Production Considerations

1. **Model versioning** — Use MLflow or DVC to track artefacts alongside training metrics before promoting to production.
2. **Retraining cadence** — CFPB publishes new complaint data quarterly. Retrain on fresh data to avoid distribution drift.
3. **Monitoring** — `/metrics` exposes Prometheus metrics (request count, latency histograms). Wire up a Grafana dashboard for production visibility.
4. **Authentication** — Add API key middleware (`fastapi.security.APIKeyHeader`) before exposing the API to the internet.
5. **Scale-out** — The API is stateless. Run multiple replicas behind a load balancer and mount model artefacts from a shared volume or object storage (S3/GCS).

---

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Run tests before committing: `uv run pytest`
4. Commit: `git commit -m 'feat: description'`
5. Push and open a Pull Request

---

## License

MIT License
