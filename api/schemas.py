"""
Pydantic schemas for API request / response validation.

Keep all HTTP-layer types here — never import FastAPI models into ml/.
"""
from enum import Enum
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator


# ── Enumerations ──────────────────────────────────────────────────────────────

class Category(str, Enum):
    mortgage = "mortgage"
    credit_card = "credit_card"
    debt_collection = "debt_collection"
    credit_reporting = "credit_reporting"
    student_loan = "student_loan"
    bank_account = "bank_account"
    consumer_loan = "consumer_loan"
    payday_loan = "payday_loan"
    money_transfer = "money_transfer"
    prepaid_card = "prepaid_card"
    other = "other"


class Urgency(str, Enum):
    critical = "critical"
    high = "high"
    medium = "medium"
    low = "low"


class Sentiment(str, Enum):
    negative = "negative"
    neutral = "neutral"
    positive = "positive"


class RecommendedAction(str, Enum):
    escalate = "escalate"
    investigate = "investigate"
    standard_response = "standard_response"
    auto_close = "auto_close"


# ── Request models ────────────────────────────────────────────────────────────

class ClassifyRequest(BaseModel):
    """Single complaint classification request."""
    narrative: str = Field(
        ...,
        min_length=10,
        max_length=10_000,
        description="Raw consumer complaint text",
        examples=["The bank charged me fees without notice and refuses to refund them."],
    )
    complaint_id: str | None = Field(
        default=None,
        description="Optional caller-supplied ID for correlation",
    )

    @field_validator("narrative")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        return v.strip()


class BatchClassifyRequest(BaseModel):
    """Batch classification request — up to 500 complaints per call."""
    complaints: list[ClassifyRequest] = Field(
        ...,
        min_length=1,
        max_length=500,
        description="List of complaint narratives to classify",
    )


# ── Response models ───────────────────────────────────────────────────────────

class ClassificationResult(BaseModel):
    """Full classification output for a single complaint."""
    complaint_id: str = Field(description="Echo of caller-supplied ID or auto-generated UUID")
    category: str = Field(description="Predicted complaint product category")
    urgency: str = Field(description="Urgency level: critical | high | medium | low")
    urgency_score: float = Field(description="Continuous urgency score [0, 1]")
    sentiment: str = Field(description="Consumer sentiment: negative | neutral | positive")
    sentiment_compound: float = Field(description="VADER compound score [-1, 1]")
    compliance_risk: float = Field(description="Estimated compliance/legal risk [0, 1]")
    recommended_action: str = Field(
        description="Suggested handling: escalate | investigate | standard_response | auto_close"
    )
    confidence: float = Field(description="Classifier confidence in category prediction [0, 1]")
    processing_time_ms: float = Field(description="End-to-end inference latency in milliseconds")


class BatchClassificationResult(BaseModel):
    """Batch classification response."""
    total: int
    results: list[ClassificationResult]
    total_processing_time_ms: float


class HealthResponse(BaseModel):
    """API health check response."""
    status: str
    model_loaded: bool
    version: str = "1.0.0"


class ErrorResponse(BaseModel):
    """Standard error envelope."""
    detail: str
    error_type: str
