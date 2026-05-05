"""Health check and readiness endpoints."""
import logging

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from api.schemas import HealthResponse

logger = logging.getLogger(__name__)
router = APIRouter(tags=["observability"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness probe — returns 200 if the API process is running."""
    from api.classifier import _classifier  # noqa: PLC0415
    return HealthResponse(
        status="ok",
        model_loaded=_classifier is not None,
    )


@router.get("/ready")
def ready() -> JSONResponse:
    """
    Readiness probe — returns 503 until the model is loaded.
    Use this for Docker HEALTHCHECK and load-balancer checks.
    """
    from api.classifier import _classifier  # noqa: PLC0415
    if _classifier is None:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "reason": "model not loaded"},
        )
    return JSONResponse(status_code=200, content={"status": "ready"})
