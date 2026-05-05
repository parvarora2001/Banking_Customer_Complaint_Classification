"""
Feature engineering for the complaint classifier.

All logic lives here so train.py and predict.py share identical transforms —
train/serve skew is the #1 cause of silent production failures.
"""
import logging
import re
import string
from typing import Any

import numpy as np
import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.base import BaseEstimator, TransformerMixin

from config.settings import settings

logger = logging.getLogger(__name__)

# ── CFPB product → canonical category mapping ─────────────────────────────────
PRODUCT_CATEGORY_MAP: dict[str, str] = {
    "mortgage": "mortgage",
    "credit card": "credit_card",
    "credit card or prepaid card": "credit_card",
    "debt collection": "debt_collection",
    "credit reporting": "credit_reporting",
    "credit reporting, credit repair services, or other personal consumer reports": "credit_reporting",
    "student loan": "student_loan",
    "bank account or service": "bank_account",
    "checking or savings account": "bank_account",
    "consumer loan": "consumer_loan",
    "vehicle loan or lease": "consumer_loan",
    "payday loan": "payday_loan",
    "payday loan, title loan, or personal loan": "payday_loan",
    "money transfer": "money_transfer",
    "money transfer, virtual currency, or money service": "money_transfer",
    "prepaid card": "prepaid_card",
    "other financial service": "other",
}


def normalize_product(product: str) -> str:
    """Map raw CFPB product string to a canonical category label."""
    return PRODUCT_CATEGORY_MAP.get(product.lower().strip(), "other")


def clean_text(text: str) -> str:
    """
    Minimal but effective text cleaning.

    Deliberately avoids stemming/lemmatization — the TF-IDF vectorizer
    handles vocabulary size via max_features; aggressive pre-processing
    hurts recall on domain-specific terms like 'foreclos*'.
    """
    if not isinstance(text, str):
        return ""
    # CFPB redacts PII with XX tokens — remove them, they add noise
    text = re.sub(r"\bXX+\b", " ", text)
    text = text.lower()
    text = re.sub(r"\b\d{4,}\b", " num ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compute_urgency_score(text: str) -> float:
    """
    Rule-based urgency score in [0, 1].

    Combines keyword hits + narrative length heuristic (very short = vague
    complaint; very long = detailed grievance, often higher stakes).
    """
    if not text:
        return 0.0
    lower = text.lower()
    hits = sum(1 for kw in settings.urgency_keywords if kw in lower)
    keyword_score = min(hits / 3.0, 1.0)   # cap at 3 hits → 1.0
    length_score = min(len(text) / 1500.0, 1.0)  # longer = more urgent
    return round(0.6 * keyword_score + 0.4 * length_score, 4)


def compute_compliance_risk(
    text: str,
    sentiment_compound: float,
    urgency_score: float,
) -> float:
    """
    Compliance risk score in [0, 1].

    Weighted blend of:
    - Regulatory keyword hits (highest weight — direct legal exposure)
    - Urgency signal
    - Negative sentiment (proxy for consumer harm)
    """
    if not text:
        return 0.0
    lower = text.lower()
    hits = sum(1 for kw in settings.high_risk_keywords if kw in lower)
    keyword_score = min(hits / 4.0, 1.0)
    # Compound sentiment is in [-1, 1]; flip so negative → high risk
    sentiment_risk = max(0.0, -sentiment_compound)
    score = (
        0.5 * keyword_score
        + 0.3 * urgency_score
        + 0.2 * sentiment_risk
    )
    return round(min(score, 1.0), 4)


def compute_recommended_action(
    urgency: float,
    compliance_risk: float,
    sentiment_compound: float,
    confidence: float,
) -> str:
    """
    Deterministic action recommendation from derived scores.

    Thresholds tuned for a bank operations team:
    - escalate: legal/regulatory exposure or distressed consumer
    - investigate: unusual pattern warrants human review
    - standard_response: normal processing
    - auto_close: high-confidence, low-risk, neutral sentiment
    """
    if compliance_risk >= 0.65 or urgency >= 0.75:
        return "escalate"
    if compliance_risk >= 0.35 or urgency >= 0.45 or sentiment_compound <= -0.6:
        return "investigate"
    if confidence >= 0.80 and sentiment_compound >= -0.2 and compliance_risk < 0.2:
        return "auto_close"
    return "standard_response"


def urgency_label(score: float) -> str:
    """Convert continuous urgency score to a human-readable label."""
    if score >= 0.75:
        return "critical"
    if score >= 0.45:
        return "high"
    if score >= 0.20:
        return "medium"
    return "low"


# ── Sklearn-compatible transformer ───────────────────────────────────────────

class TextCleaner(BaseEstimator, TransformerMixin):
    """Sklearn transformer wrapping clean_text for use inside a Pipeline."""

    def fit(self, X: Any, y: Any = None) -> "TextCleaner":  # noqa: ANN401
        return self

    def transform(self, X: pd.Series | list[str]) -> list[str]:
        """Apply clean_text to every element in X."""
        if isinstance(X, pd.Series):
            return X.map(clean_text).tolist()
        return [clean_text(t) for t in X]


# ── Sentiment analyser singleton ──────────────────────────────────────────────

_sia: SentimentIntensityAnalyzer | None = None


def get_sentiment_analyser() -> SentimentIntensityAnalyzer:
    """Lazy-load VADER; download lexicon once if missing."""
    global _sia
    if _sia is None:
        import nltk
        nltk.download("vader_lexicon", quiet=True)
        _sia = SentimentIntensityAnalyzer()
    return _sia


def analyse_sentiment(text: str) -> dict[str, float]:
    """
    Return VADER scores for a complaint narrative.

    Returns:
        {compound, pos, neu, neg}  — compound is the primary signal.
    """
    sia = get_sentiment_analyser()
    scores = sia.polarity_scores(text if text else "")
    label = (
        "negative" if scores["compound"] <= -0.05
        else "positive" if scores["compound"] >= 0.05
        else "neutral"
    )
    return {**scores, "label": label}
