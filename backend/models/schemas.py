"""Pydantic request and response schemas for the FastAPI Traffic Analytics backend."""

from __future__ import annotations

from typing import Any, Dict, Optional
from pydantic import BaseModel, Field


class JobCreateRequest(BaseModel):
    video_id: str = Field(..., description="ID of an uploaded or imported video.")
    model_id: str = Field(default="o2_baseline_yolov8s", description="Detector model ID.")
    tracker: str = Field(default="botsort", pattern="^(bytetrack|botsort)$")
    conf_threshold: float = Field(default=0.25, ge=0.05, le=0.95)
    iou_threshold: float = Field(default=0.45, ge=0.10, le=0.95)
    line_orientation: str = Field(default="auto", pattern="^(auto|horizontal|vertical)$")
    line_position_ratio: Optional[float] = Field(default=None, ge=0.10, le=0.90)
    line_y_ratio: float = Field(default=0.58, ge=0.10, le=0.90)
    line_x1_ratio: float = Field(default=0.0, ge=0.0, le=0.95)
    line_x2_ratio: float = Field(default=1.0, ge=0.05, le=1.0)
    interval_seconds: float = Field(default=2.0, ge=0.5, le=30.0)
    horizon_steps: int = Field(default=3, ge=1, le=3)
    skip_first_frame: Optional[bool] = Field(default=None)


class SampleImportRequest(BaseModel):
    sample_type: str = Field(..., pattern="^(detrac_test|ucsd_avi)$")
    sample_name: str = Field(..., min_length=1)
    max_frames: Optional[int] = Field(default=450, ge=30, le=2500)


class JobStatusResponse(BaseModel):
    job_id: str
    video_id: str
    video_filename: str
    status: str  # queued | running | completed | failed | interrupted
    progress_pct: float
    frames_processed: int
    total_frames: int
    created_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    error: Optional[str] = None
    config: Dict[str, Any] = Field(default_factory=dict)
    summary: Optional[Dict[str, Any]] = None
    result_available: bool = False
