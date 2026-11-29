"""Video upload, validation, preview streaming, and real-sample import router."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from backend.models.schemas import SampleImportRequest
from backend.services.job_manager import job_manager
from backend.utils.video_io import SUPPORTED_VIDEO_EXTENSIONS, VideoValidationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
router = APIRouter(prefix="/api/videos", tags=["videos"])


@router.post("/upload")
def upload_video(file: UploadFile = File(...)) -> Dict[str, Any]:
    filename = file.filename or "upload.mp4"
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Please upload an .mp4 or .avi file.",
        )

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp_path = Path(tmp.name)
            shutil.copyfileobj(file.file, tmp, length=1024 * 1024)

        record = job_manager.register_uploaded_video(filename, tmp_path)
        tmp_path = None  # moved successfully
        return record
    except VideoValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Video upload failed: {exc}") from exc
    finally:
        file.file.close()
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


@router.get("")
def list_videos() -> Dict[str, Any]:
    return {"videos": job_manager.list_videos()}


@router.get("/samples")
def list_real_samples() -> Dict[str, Any]:
    """Lists genuine unseen DETRAC-Test sequences and UCSD AVI clips available for 1-click real analysis."""
    detrac_samples: List[Dict[str, Any]] = []
    gt_p = PROJECT_ROOT / "datasets" / "processed" / "ua_detrac_counting_gt.json"
    if gt_p.exists():
        gt = json.loads(gt_p.read_text(encoding="utf-8"))
        for sname in ("MVI_39401", "MVI_39361", "MVI_40854", "MVI_40892", "MVI_40793", "MVI_40771"):
            info = gt["sequences"].get(sname)
            if info:
                detrac_samples.append({
                    "sample_type": "detrac_test",
                    "sample_name": sname,
                    "label": f"{sname} ({info['weather']}, {info['camera_state']}, 960x540 @ 25 FPS)",
                    "weather": info["weather"],
                    "frames": info["num_annotated_frames"],
                    "supports_forecasting": True,
                })

    ucsd_samples: List[Dict[str, Any]] = [
        {
            "sample_type": "ucsd_avi",
            "sample_name": "cctv052x2004080517x01655.avi",
            "label": "UCSD I-5 Heavy Overcast (~5.2s, 320x240, tests insufficient-history guard)",
            "weather": "overcast",
            "supports_forecasting": False,
        },
        {
            "sample_type": "ucsd_avi",
            "sample_name": "cctv052x2004080615x00032.avi",
            "label": "UCSD I-5 Heavy Rain + Drops on Lens (~5.2s, 320x240)",
            "weather": "rain",
            "supports_forecasting": False,
        },
        {
            "sample_type": "ucsd_avi",
            "sample_name": "cctv052x2004080519x01678.avi",
            "label": "UCSD I-5 Light Free-Flow (~5.2s, 320x240)",
            "weather": "overcast",
            "supports_forecasting": False,
        },
    ]
    return {"detrac_test_samples": detrac_samples, "ucsd_avi_samples": ucsd_samples}


@router.post("/import-sample")
def import_real_sample(req: SampleImportRequest) -> Dict[str, Any]:
    try:
        return job_manager.import_real_sample(req.sample_type, req.sample_name, req.max_frames)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, VideoValidationError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/stream/{video_id}")
def stream_uploaded_video(video_id: str):
    vid = job_manager.get_video(video_id)
    if vid is None:
        raise HTTPException(status_code=404, detail=f"Video '{video_id}' not found.")
    p = Path(vid["stored_path"])
    if not p.exists():
        raise HTTPException(status_code=404, detail="Stored video file is missing from disk.")
    media_type = "video/mp4" if p.suffix.lower() == ".mp4" else "video/x-msvideo"
    return FileResponse(path=str(p), media_type=media_type, filename=vid["filename"])
