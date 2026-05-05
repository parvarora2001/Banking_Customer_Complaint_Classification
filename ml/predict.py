"""
Inference module — wraps the trained sklearn Pipeline for single + batch prediction.

This module is imported by the API layer. It intentionally knows nothing about
FastAPI/HTTP so it can also be called from scripts, notebooks, or tests.
"""
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import settings
from ml.features import (
    analyse_sentiment,
    compute_compliance_risk,
    compute_recommended_action,
    compute_urgency_score,
    urgency_label,
)

logger = logging.getLogger(__name__)


@dataclass
class ComplaintPrediction:
    """Structured output for a single complaint."""
    category: str
    urgency: str
    urgency_score: float
    sentiment: str
    sentiment_compound: float
    compliance_risk: float
    recommended_action: str
    confidence: float
    processing_time_ms: float


class ComplaintClassifier:
    """
    Singleton-safe wrapper around the trained pipeline.

    Load once at API startup via `ComplaintClassifier.load()`;
    call `predict()` or `predict_batch()` thereafter.
    """

    def __init__(self, pipeline: Pipeline, label_encoder: LabelEncoder) -> None:
        self._pipeline = pipeline
        self._le = label_encoder
        logger.info(
            "ComplaintClassifier ready — %d classes: %s",
            len(self._le.classes_),
            self._le.classes_.tolist(),
        )

    @classmethod
    def load(
        cls,
        pipeline_path: Path | None = None,
        label_encoder_path: Path | None = None,
    ) -> "ComplaintClassifier":
        """
        Deserialise and return a ComplaintClassifier.

        Args:
            pipeline_path:      Override default model path (useful in tests).
            label_encoder_path: Override default encoder path.

        Raises:
            FileNotFoundError: If model artefacts are missing (train first).
        """
        p_path = pipeline_path or settings.pipeline_path
        le_path = label_encoder_path or settings.label_encoder_path

        for path in (p_path, le_path):
            if not path.exists():
                raise FileNotFoundError(
                    f"Model artefact not found: {path}. "
                    "Run `python -m ml.train` first."
                )

        logger.info("Loading pipeline from %s", p_path)
        pipeline = joblib.load(p_path)
        le = joblib.load(le_path)
        return cls(pipeline, le)

    def predict(self, narrative: str) -> ComplaintPrediction:
        """
        Classify a single complaint narrative.

        Args:
            narrative: Raw complaint text from the consumer.

        Returns:
            ComplaintPrediction with all derived fields populated.
        """
        t0 = time.perf_counter()

        proba = self._pipeline.predict_proba([narrative])[0]
        class_idx = int(np.argmax(proba))
        confidence = float(proba[class_idx])
        category = self._le.inverse_transform([class_idx])[0]

        sentiment = analyse_sentiment(narrative)
        urgency_score = compute_urgency_score(narrative)
        compliance_risk = compute_compliance_risk(
            narrative,
            sentiment_compound=sentiment["compound"],
            urgency_score=urgency_score,
        )
        recommended_action = compute_recommended_action(
            urgency=urgency_score,
            compliance_risk=compliance_risk,
            sentiment_compound=sentiment["compound"],
            confidence=confidence,
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000

        return ComplaintPrediction(
            category=category,
            urgency=urgency_label(urgency_score),
            urgency_score=round(urgency_score, 4),
            sentiment=sentiment["label"],
            sentiment_compound=round(sentiment["compound"], 4),
            compliance_risk=round(compliance_risk, 4),
            recommended_action=recommended_action,
            confidence=round(confidence, 4),
            processing_time_ms=round(elapsed_ms, 2),
        )

    def predict_batch(self, narratives: list[str]) -> list[ComplaintPrediction]:
        """
        Classify a list of narratives efficiently (single vectoriser pass).

        Args:
            narratives: List of raw complaint texts.

        Returns:
            List of ComplaintPrediction in the same order as input.
        """
        if not narratives:
            return []

        t0 = time.perf_counter()
        proba_matrix = self._pipeline.predict_proba(narratives)
        class_indices = np.argmax(proba_matrix, axis=1)
        confidences = proba_matrix[np.arange(len(narratives)), class_indices]
        categories = self._le.inverse_transform(class_indices)

        results: list[ComplaintPrediction] = []
        for i, narrative in enumerate(narratives):
            sentiment = analyse_sentiment(narrative)
            urgency_score = compute_urgency_score(narrative)
            compliance_risk = compute_compliance_risk(
                narrative,
                sentiment_compound=sentiment["compound"],
                urgency_score=urgency_score,
            )
            recommended_action = compute_recommended_action(
                urgency=urgency_score,
                compliance_risk=compliance_risk,
                sentiment_compound=sentiment["compound"],
                confidence=float(confidences[i]),
            )
            results.append(ComplaintPrediction(
                category=categories[i],
                urgency=urgency_label(urgency_score),
                urgency_score=round(urgency_score, 4),
                sentiment=sentiment["label"],
                sentiment_compound=round(sentiment["compound"], 4),
                compliance_risk=round(compliance_risk, 4),
                recommended_action=recommended_action,
                confidence=round(float(confidences[i]), 4),
                processing_time_ms=0.0,   # populated below
            ))

        total_ms = (time.perf_counter() - t0) * 1000
        per_item_ms = round(total_ms / len(narratives), 2)
        for r in results:
            r.processing_time_ms = per_item_ms

        logger.info(
            "Batch of %d classified in %.1fms (%.2fms/item)",
            len(narratives), total_ms, per_item_ms,
        )
        return results
