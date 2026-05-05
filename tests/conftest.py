"""
Pytest fixtures shared across the test suite.

The model fixture creates a lightweight trained pipeline from synthetic data
so tests run in CI without the full CFPB dataset.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.features import TextCleaner
from ml.predict import ComplaintClassifier


SYNTHETIC_TRAIN = [
    # (text, label)
    ("My mortgage payment was applied incorrectly", "mortgage"),
    ("The bank foreclosed on my home without notice", "mortgage"),
    ("I was charged interest on my credit card unfairly", "credit_card"),
    ("Credit card fee not disclosed at signup", "credit_card"),
    ("Debt collector called me at 3am threatening lawsuit", "debt_collection"),
    ("Collector used abusive language and violated FDCPA", "debt_collection"),
    ("Wrong information on my credit report from Equifax", "credit_reporting"),
    ("Dispute on credit report not investigated properly", "credit_reporting"),
    ("Student loan servicer lost my income verification", "student_loan"),
    ("Student loan payment not applied to principal", "student_loan"),
    ("Bank froze my checking account without explanation", "bank_account"),
    ("Unauthorised transaction on my savings account", "bank_account"),
]


@pytest.fixture(scope="session")
def trained_classifier(tmp_path_factory: pytest.TempPathFactory) -> ComplaintClassifier:
    """Build a minimal classifier trained on synthetic data."""
    texts, labels = zip(*SYNTHETIC_TRAIN, strict=True)
    le = LabelEncoder()
    y = le.fit_transform(labels)

    pipeline = Pipeline([
        ("cleaner", TextCleaner()),
        ("tfidf", TfidfVectorizer(max_features=500, ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=500, random_state=42)),
    ])
    pipeline.fit(list(texts), y)

    model_dir = tmp_path_factory.mktemp("models")
    pipeline_path = model_dir / "complaint_pipeline.joblib"
    le_path = model_dir / "label_encoder.joblib"
    joblib.dump(pipeline, pipeline_path)
    joblib.dump(le, le_path)

    return ComplaintClassifier.load(pipeline_path, le_path)


@pytest.fixture(scope="session")
def api_client(trained_classifier: ComplaintClassifier):
    """Return a TestClient wired to the FastAPI app with the test classifier injected."""
    from fastapi.testclient import TestClient
    from api.main import app
    from api import classifier as classifier_module

    # Inject the test classifier — bypass lifespan startup
    classifier_module._classifier = trained_classifier
    return TestClient(app)
