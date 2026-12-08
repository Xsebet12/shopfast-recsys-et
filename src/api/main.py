"""API REST de ShopFast: recomendaciones, complementarios, métricas y captura de interacciones."""

import logging
import os
import re
import secrets
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
from threading import Lock
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response, status
from pydantic import BaseModel, Field, model_validator

from src.api.event_queue import EventPublisher
from src.api.metrics import TelemetryTracker
from src.api.test_suite import run_all_ten_tests
from src.model.recommender import RecommenderService

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

app = FastAPI(
    title="ShopFast Recommendations API",
    description="Recomendaciones personalizadas de productos tecnológicos con SVD.",
    version="1.1.0",
)

_recommender = None
_event_publisher = EventPublisher()
_telemetry = TelemetryTracker()
_request_times: dict[str, deque] = defaultdict(deque)
_rate_lock = Lock()


class InteractionEvent(BaseModel):
    """Evento de clic, compra o valoración comunicado por un cliente."""

    user_id: str = Field(min_length=1, max_length=64)
    product_id: str = Field(min_length=1, max_length=64)
    interaction_type: Literal["clic", "compra", "rating"]
    rating: float | None = Field(default=None, ge=1.0, le=5.0)

    @model_validator(mode="after")
    def rating_required_for_rating_event(self):
        if self.interaction_type == "rating" and self.rating is None:
            raise ValueError("El evento rating requiere una valoración entre 1 y 5.")
        return self


def get_recommender() -> RecommenderService:
    global _recommender
    if _recommender is None:
        _recommender = RecommenderService()
    return _recommender


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def verify_api_key_only(
    x_api_key: str | None = Header(default=None, alias="x-api-key"),
) -> None:
    expected_key = os.getenv("API_KEY", "dev-shopfast-key")
    if not x_api_key or not secrets.compare_digest(x_api_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key faltante o inválida.",
        )


def require_api_access(
    request: Request,
    _: None = Depends(verify_api_key_only),
) -> None:
    limit = max(1, int(os.getenv("RATE_LIMIT_REQUESTS", "100")))
    window = max(1, int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60")))
    client_id = _client_ip(request)
    now = time.monotonic()
    with _rate_lock:
        requests_q = _request_times[client_id]
        while requests_q and now - requests_q[0] >= window:
            requests_q.popleft()
        if len(requests_q) >= limit:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Límite de solicitudes excedido; inténtalo más tarde.",
                headers={"Retry-After": str(window)},
            )
        requests_q.append(now)


@app.middleware("http")
async def structured_logging_middleware(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    start = time.perf_counter()
    response = await call_next(request)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Request-ID"] = request_id

    path = request.url.path
    if path in {"/health", "/metrics", "/track-interaction"} or path.startswith(
        "/recommendations"
    ):
        sanitized_path = re.sub(
            r"/recommendations/[^/]+", "/recommendations/{user_id}", path
        )
        sanitized_path = re.sub(
            r"/related/[^/]+", "/related/{product_id}", sanitized_path
        )
        level = (
            "ERROR"
            if response.status_code >= 500
            else "WARN"
            if response.status_code >= 400
            else "INFO"
        )
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": level,
            "request_id": request_id,
            "method": request.method,
            "path": sanitized_path,
            "status": response.status_code,
            "latency_ms": latency_ms,
        }
        cache_hdr = response.headers.get("X-Cache-Hit")
        if cache_hdr is not None:
            entry["cache_hit"] = cache_hdr.lower() == "true"
        _telemetry.record_request(entry)

    return response


@app.get("/health", tags=["estado"])
def health():
    """Comprueba disponibilidad básica del proceso."""
    return {"status": "ok", "service": "shopfast-recommendations"}


@app.get("/metrics", tags=["observabilidad"])
def metrics(_: None = Depends(require_api_access)):
    """Expone métricas operativas (p50/p95/p99, caché, errores) y calidad SVD."""
    rec = get_recommender()
    return {
        "service": "shopfast-recommendations",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": rec.get_model_metrics(),
        "telemetry": _telemetry.summary(
            rec.cache_hits, rec.cache_misses, rec.fallback_activations
        ),
    }


@app.get("/recommendations/{user_id}", tags=["recomendaciones"])
def recommendations(
    user_id: str,
    response: Response,
    limit: int = Query(default=10, ge=1, le=50),
    _: None = Depends(require_api_access),
):
    """Retorna hasta N productos (por defecto 10), con caché TTL y fallback a los más vendidos."""
    try:
        items, cache_hit = get_recommender().recommend_with_meta(user_id, limit=limit)
        response.headers["X-Cache-Hit"] = "true" if cache_hit else "false"
    except Exception as exc:
        logger.exception("Error generando recomendaciones para %s.", user_id)
        try:
            items = RecommenderService().recommend(user_id, limit=limit)
        except Exception as fallback_exc:
            logger.exception("También falló el mecanismo de fallback.")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No fue posible generar recomendaciones.",
            ) from fallback_exc
        if not items:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No fue posible generar recomendaciones.",
            ) from exc
    return {"user_id": user_id, "limit": limit, "recommendations": items}


@app.get("/recommendations/{user_id}/related/{product_id}", tags=["recomendaciones"])
def related_recommendations(
    user_id: str,
    product_id: str,
    response: Response,
    limit: int = Query(default=5, ge=1, le=20),
    _: None = Depends(require_api_access),
):
    """Retorna productos complementarios ('También te puede interesar') para la ficha de producto."""
    try:
        anchor, items, cache_hit = get_recommender().recommend_related(
            user_id, product_id, limit=limit
        )
        response.headers["X-Cache-Hit"] = "true" if cache_hit else "false"
    except Exception as exc:
        logger.exception(
            "Error generando recomendaciones relacionadas para %s.", product_id
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No fue posible generar recomendaciones relacionadas.",
        ) from exc
    return {
        "user_id": user_id,
        "product_id": product_id,
        "anchor_product": anchor,
        "limit": limit,
        "recommendations": items,
    }


@app.post(
    "/track-interaction",
    status_code=status.HTTP_202_ACCEPTED,
    tags=["interacciones"],
)
def track_interaction(
    event: InteractionEvent,
    _: None = Depends(require_api_access),
):
    """Valida y publica un evento de interacción."""
    payload = event.model_dump()
    payload["timestamp"] = datetime.now(timezone.utc).isoformat()
    try:
        _event_publisher.publish(payload)
        _telemetry.record_interaction(event.interaction_type)
    except Exception as exc:
        logger.exception("No se pudo conservar el evento de interacción.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No fue posible registrar la interacción.",
        ) from exc
    return {"status": "accepted", "message": "Interacción registrada."}


@app.post("/internal/run-tests", tags=["pruebas"])
def run_internal_tests(_: None = Depends(verify_api_key_only)):
    """Ejecuta los 10 casos de prueba (TC-01 a TC-10) en vivo para el dashboard."""
    return run_all_ten_tests(app, get_recommender())
