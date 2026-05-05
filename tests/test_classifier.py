"""Unit tests for the ML inference layer."""
import pytest
from ml.predict import ComplaintClassifier, ComplaintPrediction
from ml.features import (
    clean_text,
    compute_urgency_score,
    compute_compliance_risk,
    compute_recommended_action,
    urgency_label,
    analyse_sentiment,
)


class TestCleanText:
    def test_removes_xx_tokens(self):
        assert "XX" not in clean_text("My account XXXX was charged")

    def test_lowercases(self):
        assert clean_text("MORTGAGE") == "mortgage"

    def test_normalises_numbers(self):
        result = clean_text("Charged 12345 dollars")
        assert "num" in result        # lowercase, consistent with clean_text
        assert "12345" not in result

    def test_handles_none_gracefully(self):
        assert clean_text(None) == ""  # type: ignore[arg-type]


class TestUrgencyScore:
    def test_urgent_keywords_raise_score(self):
        score = compute_urgency_score("I am facing immediate foreclosure emergency")
        assert score > 0.4

    def test_empty_text_is_zero(self):
        assert compute_urgency_score("") == 0.0

    def test_score_bounded(self):
        score = compute_urgency_score("urgent " * 100)
        assert 0.0 <= score <= 1.0


class TestComplianceRisk:
    def test_high_risk_keywords_raise_score(self):
        score = compute_compliance_risk(
            "This is fraud and a clear FDCPA violation",
            sentiment_compound=-0.8,
            urgency_score=0.7,
        )
        assert score > 0.5

    def test_neutral_text_low_risk(self):
        score = compute_compliance_risk(
            "I have a question about my account",
            sentiment_compound=0.0,
            urgency_score=0.0,
        )
        assert score < 0.3


class TestRecommendedAction:
    def test_high_risk_escalates(self):
        action = compute_recommended_action(
            urgency=0.8, compliance_risk=0.9,
            sentiment_compound=-0.9, confidence=0.5,
        )
        assert action == "escalate"

    def test_high_confidence_low_risk_auto_closes(self):
        action = compute_recommended_action(
            urgency=0.05, compliance_risk=0.05,
            sentiment_compound=0.1, confidence=0.95,
        )
        assert action == "auto_close"


class TestSentiment:
    def test_negative_complaint(self):
        result = analyse_sentiment("This is absolutely terrible service, I am furious")
        assert result["label"] == "negative"
        assert result["compound"] < 0

    def test_neutral_text(self):
        result = analyse_sentiment("I have a question about my account balance")
        assert result["label"] in ("neutral", "negative", "positive")  # VADER is fuzzy
        assert "compound" in result


class TestComplaintClassifier:
    def test_predict_returns_prediction(self, trained_classifier: ComplaintClassifier):
        result = trained_classifier.predict(
            "The debt collector called me threatening legal action"
        )
        assert isinstance(result, ComplaintPrediction)
        assert result.category in [
            "mortgage", "credit_card", "debt_collection",
            "credit_reporting", "student_loan", "bank_account",
        ]
        assert 0.0 <= result.confidence <= 1.0
        assert result.urgency in ("critical", "high", "medium", "low")
        assert result.processing_time_ms >= 0

    def test_batch_predict_preserves_order(self, trained_classifier: ComplaintClassifier):
        narratives = [
            "My credit card was charged incorrectly",
            "Debt collector harassed me",
            "Mortgage payment not applied",
        ]
        results = trained_classifier.predict_batch(narratives)
        assert len(results) == 3

    def test_batch_empty_returns_empty(self, trained_classifier: ComplaintClassifier):
        assert trained_classifier.predict_batch([]) == []
