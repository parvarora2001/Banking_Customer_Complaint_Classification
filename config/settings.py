"""
Application settings — all values overridable via environment variables or .env file.
Never hardcode paths or secrets; import this module everywhere config is needed.
"""
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        protected_namespaces=(),
    )

    # ── Paths ─────────────────────────────────────────────────────────────────
    base_dir: Path = Path(__file__).resolve().parent.parent
    model_dir: Path = base_dir / "ml" / "models"
    data_dir: Path = base_dir / "data"

    # ── Model artefact names ──────────────────────────────────────────────────
    pipeline_filename: str = "complaint_pipeline.joblib"
    label_encoder_filename: str = "label_encoder.joblib"

    # ── API ───────────────────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 2
    cors_origins: list[str] = ["http://localhost:3000", "http://frontend:3000"]

    # ── ML training ───────────────────────────────────────────────────────────
    test_size: float = 0.2
    random_state: int = 42
    min_narrative_length: int = 20   # chars; shorter rows are noise
    max_features: int = 50_000       # TF-IDF vocab cap

    # ── Compliance keyword list (drives risk scoring) ─────────────────────────
    high_risk_keywords: list[str] = [
        "fraud", "unauthorized", "identity theft", "discrimination",
        "illegal", "lawsuit", "attorney", "fdcpa", "fcra", "udap",
        "regulatory", "violation", "cfpb", "complaint filed",
    ]

    # ── Urgency keyword signals ───────────────────────────────────────────────
    urgency_keywords: list[str] = [
        "immediately", "urgent", "emergency", "threatening",
        "foreclosure", "eviction", "wage garnishment", "seizure",
        "cannot pay", "medical", "dying", "suicide",
    ]

    @property
    def pipeline_path(self) -> Path:
        return self.model_dir / self.pipeline_filename

    @property
    def label_encoder_path(self) -> Path:
        return self.model_dir / self.label_encoder_filename


settings = Settings()