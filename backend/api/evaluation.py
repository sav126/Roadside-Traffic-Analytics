"""Model evaluation reports & generated PNG graphs router."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
GRAPHS_DIR = PROJECT_ROOT / "outputs" / "graphs"

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])


def _read_report(name: str) -> Any:
    p = REPORTS_DIR / name
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


@router.get("/summary")
def get_evaluation_summary() -> Dict[str, Any]:
    det_o2 = _read_report("detector_o2_baseline_yolov8s_metrics.json")
    det_o3 = _read_report("detector_o3_adverse_yolov8s_metrics.json")
    adverse_exp = _read_report("adverse_experiments_report.json")
    video_fc = _read_report("video_forecasting_metrics.json")
    pems_fc = _read_report("pems_forecasting_metrics.json")
    tracking_report = _read_report("tracking_counting_report.json")
    forecasting_report = _read_report("forecasting_congestion_report.json")

    return {
        "detector_o2": det_o2,
        "detector_o3": det_o3,
        "adverse_experiments": adverse_exp if adverse_exp is not None else {
            "status": "not_generated",
            "note": "Run local evaluation scripts to generate detector benchmark reports.",
        },
        "video_forecasting": video_fc,
        "pems_forecasting": pems_fc,
        "tracking_counting": tracking_report,
        "forecasting_integration": forecasting_report,
    }


@router.get("/graphs")
def list_evaluation_graphs() -> Dict[str, List[Dict[str, Any]]]:
    items: List[Dict[str, Any]] = []
    if GRAPHS_DIR.exists():
        for png in sorted(GRAPHS_DIR.glob("*.png")):
            items.append({
                "filename": png.name,
                "url": f"/api/evaluation/graphs/{png.name}",
                "size_kb": round(png.stat().st_size / 1024.0, 1),
            })
    return {"graphs": items}


@router.get("/graphs/{filename}")
def get_evaluation_graph(filename: str):
    if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".png"):
        raise HTTPException(status_code=400, detail="Invalid graph filename.")
    target = GRAPHS_DIR / filename
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Graph '{filename}' not found.")
    return FileResponse(path=str(target), media_type="image/png")
