"""Integration tests for the FastAPI endpoints."""
import io
import pytest


class TestHealth:
    def test_health_returns_200(self, api_client):
        resp = api_client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True

    def test_ready_returns_200_when_model_loaded(self, api_client):
        resp = api_client.get("/ready")
        assert resp.status_code == 200


class TestClassifySingle:
    def test_valid_narrative(self, api_client):
        resp = api_client.post("/classify", json={
            "narrative": "The debt collector called me threatening a lawsuit over an old account."
        })
        assert resp.status_code == 200
        data = resp.json()
        assert "category" in data
        assert "urgency" in data
        assert "compliance_risk" in data
        assert "recommended_action" in data
        assert "confidence" in data
        assert 0.0 <= data["confidence"] <= 1.0

    def test_complaint_id_echoed(self, api_client):
        resp = api_client.post("/classify", json={
            "narrative": "My mortgage payment was applied incorrectly by the servicer.",
            "complaint_id": "test-123",
        })
        assert resp.status_code == 200
        assert resp.json()["complaint_id"] == "test-123"

    def test_auto_uuid_when_no_id(self, api_client):
        resp = api_client.post("/classify", json={
            "narrative": "Unauthorized charge appeared on my credit card statement."
        })
        assert resp.status_code == 200
        assert resp.json()["complaint_id"] is not None

    def test_too_short_narrative_rejected(self, api_client):
        resp = api_client.post("/classify", json={"narrative": "bad"})
        assert resp.status_code == 422

    def test_empty_narrative_rejected(self, api_client):
        resp = api_client.post("/classify", json={"narrative": ""})
        assert resp.status_code == 422


class TestClassifyBatch:
    def test_batch_returns_correct_count(self, api_client):
        resp = api_client.post("/classify/batch", json={
            "complaints": [
                {"narrative": "Credit card fees were not disclosed at signup."},
                {"narrative": "Debt collector called me at midnight threatening arrest."},
                {"narrative": "Wrong information appears on my Equifax credit report."},
            ]
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 3
        assert len(data["results"]) == 3

    def test_empty_batch_rejected(self, api_client):
        resp = api_client.post("/classify/batch", json={"complaints": []})
        assert resp.status_code == 422


class TestClassifyCSV:
    def _make_csv(self, rows: list[str]) -> bytes:
        header = "Consumer complaint narrative\n"
        body = "\n".join(f'"{r}"' for r in rows)
        return (header + body).encode()

    def test_valid_csv_returns_enriched_csv(self, api_client):
        csv_bytes = self._make_csv([
            "The bank charged me overdraft fees without notice.",
            "Debt collector used abusive language on the phone.",
        ])
        resp = api_client.post(
            "/classify/csv",
            files={"file": ("complaints.csv", io.BytesIO(csv_bytes), "text/csv")},
        )
        assert resp.status_code == 200
        assert "text/csv" in resp.headers["content-type"]
        content = resp.content.decode()
        assert "predicted_category" in content
        assert "compliance_risk" in content

    def test_non_csv_rejected(self, api_client):
        resp = api_client.post(
            "/classify/csv",
            files={"file": ("data.txt", io.BytesIO(b"some text"), "text/plain")},
        )
        assert resp.status_code == 422

    def test_csv_missing_narrative_column_rejected(self, api_client):
        bad_csv = b"complaint_text\nsome text here\n"
        resp = api_client.post(
            "/classify/csv",
            files={"file": ("bad.csv", io.BytesIO(bad_csv), "text/csv")},
        )
        assert resp.status_code == 422
