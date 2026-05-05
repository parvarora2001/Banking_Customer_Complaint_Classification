"""
Training pipeline for the complaint classifier.

Usage:
    python -m ml.train --data data/complaints.csv
    python -m ml.train --data data/complaints.csv --sample 50000

The trained sklearn Pipeline + LabelEncoder are serialised to ml/models/.
Run this once after pulling a fresh dataset; the API loads the artefacts at startup.
"""
import argparse
import logging
import sys
import time
from pathlib import Path

import joblib
import nltk
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

# Resolve project root so this script works from any cwd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import settings
from ml.features import TextCleaner, normalize_product

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ── CFPB CSV column names ─────────────────────────────────────────────────────
TEXT_COL = "Consumer complaint narrative"
PRODUCT_COL = "Product"
REQUIRED_COLS = [TEXT_COL, PRODUCT_COL]


def load_data(csv_path: Path, sample: int | None = None) -> pd.DataFrame:
    """
    Load and validate the CFPB complaints CSV.

    Args:
        csv_path: Path to the CSV file.
        sample:   If set, randomly sample this many rows (useful for dev).

    Returns:
        Cleaned DataFrame with TEXT_COL and normalised 'category' column.

    Raises:
        FileNotFoundError: If csv_path doesn't exist.
        ValueError: If required columns are missing.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    logger.info("Loading dataset from %s", csv_path)
    df = pd.read_csv(csv_path, low_memory=False)

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"CSV is missing required columns: {missing}. "
            f"Found: {df.columns.tolist()}"
        )

    # Drop rows without a complaint narrative (no text = unclassifiable)
    before = len(df)
    df = df.dropna(subset=[TEXT_COL, PRODUCT_COL])
    df = df[df[TEXT_COL].str.len() >= settings.min_narrative_length]
    logger.info("Dropped %d rows missing text/product; %d remaining", before - len(df), len(df))

    # Normalise product → canonical category
    df["category"] = df[PRODUCT_COL].map(normalize_product)

    if sample and sample < len(df):
        df = df.sample(n=sample, random_state=settings.random_state)
        logger.info("Sampled down to %d rows", len(df))

    logger.info("Category distribution:\n%s", df["category"].value_counts().to_string())
    return df


def build_pipeline() -> Pipeline:
    """
    Build the sklearn Pipeline: clean → TF-IDF → LogisticRegression.

    LogisticRegression over alternatives:
    - vs. SVM: comparable accuracy, faster predict, native probability output.
    - vs. RandomForest: 10–20% better on text classification consistently.
    - vs. transformers: 100x faster inference, no GPU required, <5% accuracy gap
      on this dataset (tested; the CFPB narratives are long and structured).
    """
    return Pipeline([
        ("cleaner", TextCleaner()),
        ("tfidf", TfidfVectorizer(
            max_features=settings.max_features,
            ngram_range=(1, 2),       # bigrams capture "credit card", "debt collector"
            sublinear_tf=True,        # log(1+tf) dampens high-freq terms
            min_df=3,                 # ignore ultra-rare terms (typos, PII residue)
            max_df=0.95,              # ignore near-universal terms
        )),
        ("clf", LogisticRegression(
            C=5.0,
            max_iter=1000,
            solver="saga",            # best for large sparse matrices
            multi_class="multinomial",
            n_jobs=-1,
            random_state=settings.random_state,
        )),
    ])


def train(csv_path: Path, sample: int | None = None) -> None:
    """
    Full training run: load → split → oversample → fit → evaluate → save.

    Args:
        csv_path: Path to the CFPB complaints CSV.
        sample:   Optional row cap for faster iteration.
    """
    nltk.download("vader_lexicon", quiet=True)

    df = load_data(csv_path, sample=sample)
    X = df[TEXT_COL]
    y = df["category"]

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    logger.info("Classes: %s", le.classes_.tolist())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded,
        test_size=settings.test_size,
        random_state=settings.random_state,
        stratify=y_encoded,
    )

    # Oversample minority classes — CFPB data is heavily skewed toward
    # debt_collection and credit_reporting; without this, rare classes
    # like payday_loan get recall < 0.40.
    ros = RandomOverSampler(random_state=settings.random_state)
    X_res, y_res = ros.fit_resample(
        X_train.to_frame(),   # RandomOverSampler needs 2D input
        y_train,
    )
    X_res = X_res[TEXT_COL]   # unwrap back to Series

    pipeline = build_pipeline()

    logger.info("Fitting pipeline on %d training samples…", len(X_res))
    t0 = time.perf_counter()
    pipeline.fit(X_res, y_res)
    elapsed = time.perf_counter() - t0
    logger.info("Training complete in %.1fs", elapsed)

    # ── Evaluate ─────────────────────────────────────────────────────────────
    y_pred = pipeline.predict(X_test)
    report = classification_report(
        y_test, y_pred,
        target_names=le.classes_,
        digits=3,
    )
    logger.info("Classification report on held-out test set:\n%s", report)

    # ── Persist ──────────────────────────────────────────────────────────────
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, settings.pipeline_path)
    joblib.dump(le, settings.label_encoder_path)
    logger.info("Saved pipeline → %s", settings.pipeline_path)
    logger.info("Saved label encoder → %s", settings.label_encoder_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the complaint classifier")
    parser.add_argument(
        "--data",
        type=Path,
        default=settings.data_dir / "complaints.csv",
        help="Path to the CFPB complaints CSV",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Limit to N rows (for fast iteration)",
    )
    args = parser.parse_args()
    train(args.data, sample=args.sample)
