"""
Classification endpoints.

POST /classify        — single complaint
POST /classify/batch  — up to 500 complaints
POST /classify/csv    — upload a CSV file, get back enriched CSV
"""
import io
import logging
import time
import uuid
from typing import Annotated

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse

from api.classifier import get_classifier
from api.schemas import (
    BatchClassificationResult,
    BatchClassifyRequest,
    ClassificationResult,
    ClassifyRequest,
)
from ml.predict import ComplaintClassifier

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/classify", tags=["classification"])

# Alias for DI injection — keeps route signatures clean
Classifier = Annotated[ComplaintClassifier, Depends(get_classifier)]


def _prediction_to_result(
    prediction,
    complaint_id: str | None,
) -> ClassificationResult:
    """Map a ComplaintPrediction dataclass → ClassificationResult schema."""
    return ClassificationResult(
        complaint_id=complaint_id or str(uuid.uuid4()),
        category=prediction.category,
        urgency=prediction.urgency,
        urgency_score=prediction.urgency_score,
        sentiment=prediction.sentiment,
        sentiment_compound=prediction.sentiment_compound,
        compliance_risk=prediction.compliance_risk,
        recommended_action=prediction.recommended_action,
        confidence=prediction.confidence,
        processing_time_ms=prediction.processing_time_ms,
    )


@router.post(
    "",
    response_model=ClassificationResult,
    summary="Classify a single complaint",
)
def classify_single(
    body: ClassifyRequest,
    classifier: Classifier,
) -> ClassificationResult:
    """
    Classify one complaint narrative and return full structured output.

    - **narrative**: Raw consumer complaint text (10–10,000 chars)
    - **complaint_id**: Optional correlation ID; a UUID is generated if omitted
    """
    try:
        prediction = classifier.predict(body.narrative)
    except Exception as exc:
        logger.exception("Prediction failed for complaint_id=%s", body.complaint_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {exc}",
        ) from exc

    return _prediction_to_result(prediction, body.complaint_id)


@router.post(
    "/batch",
    response_model=BatchClassificationResult,
    summary="Classify up to 500 complaints",
)
def classify_batch(
    body: BatchClassifyRequest,
    classifier: Classifier,
) -> BatchClassificationResult:
    """
    Classify multiple complaints in one request.

    Internally uses a single vectoriser pass — much faster than looping
    over `/classify`. Recommended for bulk processing jobs.
    """
    t0 = time.perf_counter()
    narratives = [c.narrative for c in body.complaints]
    ids = [c.complaint_id for c in body.complaints]

    try:
        predictions = classifier.predict_batch(narratives)
    except Exception as exc:
        logger.exception("Batch prediction failed (%d items)", len(narratives))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {exc}",
        ) from exc

    results = [
        _prediction_to_result(pred, cid)
        for pred, cid in zip(predictions, ids, strict=True)
    ]
    total_ms = round((time.perf_counter() - t0) * 1000, 2)
    return BatchClassificationResult(
        total=len(results),
        results=results,
        total_processing_time_ms=total_ms,
    )


@router.post(
    "/csv",
    summary="Upload a complaints CSV, download an enriched CSV",
    response_class=StreamingResponse,
)
async def classify_csv(
    file: UploadFile,
    classifier: Classifier,
) -> StreamingResponse:
    """
    Upload a CSV with a 'Consumer complaint narrative' column.
    Returns the original CSV with classification columns appended.

    Accepts the standard CFPB CSV format directly.
    Max upload: handled by the reverse proxy (set to 50 MB in nginx config).
    """
    if not file.filename or not file.filename.endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Only .csv files are accepted.",
        )

    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Could not parse CSV: {exc}",
        ) from exc

    narrative_col = "Consumer complaint narrative"
    if narrative_col not in df.columns:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"CSV must contain a '{narrative_col}' column. "
                f"Found columns: {df.columns.tolist()}"
            ),
        )

    # Drop rows with no narrative; keep original index for merge-back
    mask = df[narrative_col].notna() & (df[narrative_col].str.len() >= 10)
    narratives = df.loc[mask, narrative_col].tolist()

    logger.info("CSV upload: %d rows, %d classifiable", len(df), len(narratives))

    try:
        predictions = classifier.predict_batch(narratives)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {exc}",
        ) from exc

    # Append result columns to the original DataFrame
    result_cols = {
        "predicted_category": [],
        "urgency": [],
        "urgency_score": [],
        "sentiment": [],
        "sentiment_compound": [],
        "compliance_risk": [],
        "recommended_action": [],
        "confidence": [],
    }
    for p in predictions:
        result_cols["predicted_category"].append(p.category)
        result_cols["urgency"].append(p.urgency)
        result_cols["urgency_score"].append(p.urgency_score)
        result_cols["sentiment"].append(p.sentiment)
        result_cols["sentiment_compound"].append(p.sentiment_compound)
        result_cols["compliance_risk"].append(p.compliance_risk)
        result_cols["recommended_action"].append(p.recommended_action)
        result_cols["confidence"].append(p.confidence)

    results_df = pd.DataFrame(result_cols, index=df.loc[mask].index)
    output_df = df.join(results_df)

    buffer = io.StringIO()
    output_df.to_csv(buffer, index=False)
    buffer.seek(0)

    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=classified_complaints.csv"},
    )
