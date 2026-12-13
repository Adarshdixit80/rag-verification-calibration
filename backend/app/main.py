"""FastAPI application entrypoint for VeriRAG."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Deque, Dict

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router as api_router
from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.database.db import init_db
from app.ml.model_manager import model_manager

settings = get_settings()
configure_logging(settings.log_level)
logger = get_logger("verirag.main")

# Simple in-memory per-IP sliding window rate limiter
_request_log: Dict[str, Deque[float]] = defaultdict(deque)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database and attempt loading fine-tuned checkpoint once per worker."""
    logger.info("Starting %s v%s (%s)", settings.app_name, settings.app_version, settings.environment)
    init_db()
    model_manager.load_if_available()
    yield
    logger.info("Shutting down %s", settings.app_name)


app = FastAPI(
    title="VeriRAG — RAG Verification and Reliability Analysis API",
    version=settings.app_version,
    description=(
        "Research-grade REST API for VeriRAG: Calibration and Reliability of RAG Verification Systems "
        "under Evidence Perturbations. Serves exact historical experiment artifacts, controlled evidence "
        "perturbations, temperature scaling, selective prediction, and live DeBERTa-v3-base inference "
        "when a fine-tuned checkpoint is configured."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.middleware("http")
async def rate_limit_and_headers(request: Request, call_next) -> Response:
    # Enforce simple rate limiting on API endpoints (skip docs & static PNGs)
    path = request.url.path
    if path.startswith("/api/") and not path.startswith("/api/reliability/figures/"):
        client_ip = request.client.host if request.client else "unknown"
        now = time.time()
        window = _request_log[client_ip]
        while window and now - window[0] > 60.0:
            window.popleft()
        if len(window) >= settings.rate_limit_per_minute:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Please try again shortly."},
            )
        window.append(now)

    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    return response


app.include_router(api_router)


@app.get("/", tags=["System"])
def root() -> Dict[str, str]:
    return {
        "name": settings.app_name,
        "tagline": "Verify the Evidence. Measure the Confidence.",
        "docs": "/docs",
        "health": "/api/health",
    }
