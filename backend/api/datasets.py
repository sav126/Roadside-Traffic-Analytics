"""Dataset preparation status, split summaries, and log viewing router."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, Query

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
router = APIRouter(prefix="/api/datasets", tags=["datasets"])


def _read_json(rel_path: str) -> Any:
    p = PROJECT_ROOT / rel_path
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


@router.get("/status")
def get_datasets_status() -> Dict[str, Any]:
    validation_report = _read_json("outputs/reports/dataset_validation_report.json")
    splits = _read_json("datasets/splits/ua_detrac_splits.json")
    vts = _read_json("datasets/processed/video_timeseries/video_ts_manifest.json")
    pems = _read_json("datasets/processed/pems/pems_manifest.json")
    hv = _read_json("datasets/processed/highway_videos_manifest.json")

    hv_summary = None
    if hv:
        hv_summary = {
            "dataset": hv.get("dataset"),
            "total_clips": hv.get("total_clips"),
            "opencv_decoded_ok": hv.get("opencv_decoded_ok"),
            "resolutions": hv.get("resolutions"),
            "fps_counts": hv.get("fps_counts"),
            "codecs": hv.get("codecs"),
            "has_bbox_gt": hv.get("has_bbox_gt"),
            "has_count_gt": hv.get("has_count_gt"),
            "has_video_congestion_gt": hv.get("has_video_congestion_gt"),
            "skip_first_frame_required": hv.get("skip_first_frame_required"),
        }

    return {
        "dataset_validation": validation_report.get("checks") if validation_report else None,
        "all_data_checks_passed": validation_report.get("all_data_checks_passed") if validation_report else False,
        "ua_detrac": {
            "splits": splits.get("splits") if splits else None,
            "yolo_export": validation_report.get("yolo_export") if validation_report else None,
            "leakage_verified": splits.get("leakage_verified") if splits else False,
        },
        "video_timeseries": vts,
        "pems": pems,
        "highway_videos": hv_summary,
    }


@router.get("/logs")
def get_recent_logs(lines: int = Query(default=80, ge=10, le=400)) -> Dict[str, Any]:
    log_dir = PROJECT_ROOT / "logs"
    files: List[Dict[str, Any]] = []
    if log_dir.exists():
        for lf in sorted(log_dir.glob("*.log")):
            try:
                content = lf.read_text(encoding="utf-8", errors="ignore").splitlines()
                tail = content[-lines:]
            except Exception:
                tail = []
            files.append({
                "filename": lf.name,
                "size_kb": round(lf.stat().st_size / 1024.0, 2),
                "total_lines": len(content) if "content" in locals() else 0,
                "tail": tail,
            })
    return {"logs": files}
