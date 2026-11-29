"""Background video analysis job lifecycle, results, and artifact download router."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from backend.models.schemas import JobCreateRequest
from backend.services.job_manager import (
    ANNOTATED_DIR,
    JOBS_DIR,
    InvalidJobIdError,
    JobActiveError,
    job_manager,
)
from backend.services.video_analyzer import ModelCheckpointError
from backend.utils.video_io import VideoValidationError

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


@router.post("")
def create_analysis_job(req: JobCreateRequest) -> Dict[str, Any]:
    try:
        return job_manager.create_job(req)
    except VideoValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelCheckpointError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("")
def list_analysis_jobs() -> Dict[str, Any]:
    return {"jobs": job_manager.list_jobs()}


@router.get("/{job_id}")
def get_analysis_job(job_id: str) -> Dict[str, Any]:
    st = job_manager.get_job_state(job_id)
    if st is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    result = job_manager.get_job_result(job_id) if st.get("result_available") else None
    return {"job": st, "result": result}


@router.delete("/{job_id}")
def delete_analysis_job(job_id: str) -> Dict[str, Any]:
    try:
        return job_manager.delete_job(job_id)
    except InvalidJobIdError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except JobActiveError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/{job_id}/retry")
def retry_analysis_job(job_id: str) -> Dict[str, Any]:
    try:
        return job_manager.retry_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except VideoValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelCheckpointError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/{job_id}/annotated-video")
def download_annotated_video(job_id: str):
    st = job_manager.get_job_state(job_id)
    if st is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    mp4 = ANNOTATED_DIR / f"{job_id}.mp4"
    if not mp4.exists():
        raise HTTPException(status_code=404, detail="Annotated video not available for this job.")
    return FileResponse(path=str(mp4), media_type="video/mp4", filename=f"{job_id}_annotated.mp4")


@router.get("/{job_id}/download/{artifact}")
def download_job_artifact(job_id: str, artifact: str):
    st = job_manager.get_job_state(job_id)
    if st is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    jdir = JOBS_DIR / job_id
    mapping = {
        "intervals_csv": (jdir / "intervals.csv", "text/csv", f"{job_id}_intervals.csv"),
        "events_csv": (jdir / "crossing_events.csv", "text/csv", f"{job_id}_crossing_events.csv"),
        "result_json": (jdir / "complete_result.json", "application/json", f"{job_id}_result.json"),
    }
    if artifact not in mapping:
        raise HTTPException(status_code=400, detail=f"Unsupported artifact '{artifact}'. Valid: {list(mapping.keys())}")
    fpath, mime, dl_name = mapping[artifact]
    if not fpath.exists():
        raise HTTPException(status_code=404, detail=f"Artifact '{artifact}' not found for job '{job_id}'.")
    return FileResponse(path=str(fpath), media_type=mime, filename=dl_name)
