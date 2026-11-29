"""
FastAPI Application Entrypoint — Roadside Traffic Volume Estimation & Short-Term Congestion Forecasting.

Strictly inference & analytics only (never auto-starts model training on launch).
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "configs" / ".ultralytics"))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api import datasets, evaluation, health, jobs, models, pems, videos
from backend.services.job_manager import job_manager

logger = logging.getLogger("backend_api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Traffic Analytics FastAPI backend starting (auto-training disabled).")
    yield
    logger.info("Traffic Analytics FastAPI backend shutting down.")
    job_manager.shutdown()


app = FastAPI(
    title="Roadside Traffic Volume & Short-Term Congestion Analytics API",
    version="1.0.0",
    description="End-to-end roadside video detection, tracking, virtual-line counting, VideoTrafficLSTM forecasting, threshold congestion estimation, and isolated PEMS sensor forecasting.",
    lifespan=lifespan,
)

_default_origins = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173"
_cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", _default_origins).split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(models.router)
app.include_router(datasets.router)
app.include_router(videos.router)
app.include_router(jobs.router)
app.include_router(pems.router)
app.include_router(evaluation.router)


@app.get("/")
def root():
    return {
        "service": "Roadside Traffic Analytics API",
        "docs": "/docs",
        "health": "/api/health",
    }
