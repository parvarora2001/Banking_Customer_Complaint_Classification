"""
Application-level model singleton.

FastAPI's lifespan context manager loads the model once at startup and stores
it here. Routes import `get_classifier` and never instantiate models themselves.
"""
import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI

from ml.predict import ComplaintClassifier

logger = logging.getLogger(__name__)

# Module-level singleton — intentionally a simple global.
# Thread safety: written once during startup, read-only thereafter.
_classifier: ComplaintClassifier | None = None


def get_classifier() -> ComplaintClassifier:
    """
    Return the loaded classifier.

    Raises:
        RuntimeError: If called before lifespan startup completes.
    """
    if _classifier is None:
        raise RuntimeError(
            "Classifier not initialised. Did the lifespan startup run?"
        )
    return _classifier


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    FastAPI lifespan: load model on startup, release on shutdown.

    Using lifespan (not @app.on_event) is the current FastAPI best practice.
    """
    global _classifier
    logger.info("Loading complaint classifier model…")
    try:
        _classifier = ComplaintClassifier.load()
        logger.info("Model loaded successfully.")
    except FileNotFoundError as exc:
        logger.error(
            "Model artefacts missing: %s — "
            "run `python -m ml.train --data data/complaints.csv` first.",
            exc,
        )
        raise

    yield  # ← API serves requests here

    logger.info("Shutting down — releasing model.")
    _classifier = None
