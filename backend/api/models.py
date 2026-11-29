"""Model checkpoint status & honest availability router."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
router = APIRouter(prefix="/api/models", tags=["models"])


def _file_status(rel_path: str, role: str, note: str = "") -> Dict[str, Any]:
    p = PROJECT_ROOT / rel_path
    exists = p.exists() and p.is_file() and p.stat().st_size > 0
    return {
        "path": rel_path,
        "role": role,
        "available": exists,
        "status": "available" if exists else "unavailable",
        "size_mb": round(p.stat().st_size / (1024 ** 2), 2) if exists else 0.0,
        "modified_at": datetime.fromtimestamp(p.stat().st_mtime).isoformat() if exists else None,
        "note": note if exists else (note or "Checkpoint not yet trained or missing."),
    }


@router.get("/status")
def get_models_status() -> Dict[str, Any]:
    detectors = {
        "o2_baseline_yolov8s": _file_status(
            "weights/detector/o2_baseline_yolov8s_best.pt",
            "O2 Baseline Vehicle Detector (YOLOv8s fine-tuned on UA-DETRAC 4 classes)",
            "Fine-tuned from COCO yolov8s.pt on UA-DETRAC (car, van, bus, others).",
        ),
        "o3_adverse_yolov8s": _file_status(
            "weights/detector/o3_adverse_yolov8s_best.pt",
            "O3 Adverse-Condition Vehicle Detector (Occlusion, Rain, Night)",
            "Scheduled for O3 training; unavailable until trained.",
        ),
    }
    forecasting = {
        "video_lstm": _file_status(
            "weights/forecasting/video_lstm_best.pt",
            "Core Video-Derived Forecasting Model (Residual VideoTrafficLSTM, 2s bins)",
            "Trained on sequence-isolated UA-DETRAC 2s intervals (L=6 -> H=3).",
        ),
        "pems03_lstm": _file_status("weights/forecasting/pems/pems03_lstm_best.pt", "Independent PEMS03 Sensor LSTM (flow)"),
        "pems04_lstm": _file_status("weights/forecasting/pems/pems04_lstm_best.pt", "Independent PEMS04 Sensor LSTM (flow, occ, spd)"),
        "pems07_lstm": _file_status("weights/forecasting/pems/pems07_lstm_best.pt", "Independent PEMS07 Sensor LSTM (flow)"),
        "pems08_lstm": _file_status("weights/forecasting/pems/pems08_lstm_best.pt", "Independent PEMS08 Sensor LSTM (flow, occ, spd)"),
    }
    return {
        "detectors": detectors,
        "forecasting": forecasting,
        "supported_trackers": ["botsort", "bytetrack"],
        "classes": {0: "car", 1: "van", 2: "bus", 3: "others"},
    }
