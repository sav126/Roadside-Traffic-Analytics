"""Portable FastAPI integration tests: health, upload validation, E2E synthetic job, and safe job deletion."""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "configs" / ".ultralytics"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import app
from backend.services.job_manager import (
    ANNOTATED_DIR,
    JOBS_DIR,
    UPLOADS_DIR,
    InvalidJobIdError,
    job_manager,
)


def _seed_job(filename: str, status: str, create_files: bool = True, shared_video_id: str | None = None):
    vid = shared_video_id or f"pub_{uuid.uuid4().hex[:8]}"
    jid = f"job_pub_{uuid.uuid4().hex[:8]}"
    up = UPLOADS_DIR / f"{vid}_{filename}"
    ann = ANNOTATED_DIR / f"{jid}.mp4"
    jdir = JOBS_DIR / jid

    if shared_video_id is None:
        if create_files:
            up.write_bytes(b"synthetic-mp4-bytes")
        with job_manager._lock:
            job_manager._videos[vid] = {
                "video_id": vid,
                "filename": filename,
                "stored_path": str(up),
                "size_bytes": up.stat().st_size if up.exists() else 0,
                "width": 320,
                "height": 240,
                "fps": 10.0,
                "total_frames": 15,
                "duration_sec": 1.5,
                "codec": "mp4v",
                "skip_first_frame_recommended": False,
                "uploaded_at": datetime.now().isoformat(),
            }
            job_manager._save_video_index()
    else:
        up = Path(job_manager.get_video(vid)["stored_path"])

    state = {
        "job_id": jid,
        "video_id": vid,
        "video_filename": filename,
        "status": status,
        "progress_pct": 100.0 if status == "completed" else 35.0,
        "frames_processed": 15 if status == "completed" else 5,
        "total_frames": 15,
        "created_at": datetime.now().isoformat(),
        "started_at": datetime.now().isoformat(),
        "completed_at": datetime.now().isoformat() if status != "running" else None,
        "error": "Interrupted" if status == "interrupted" else None,
        "config": {"video_id": vid},
        "result_available": status == "completed",
    }
    if create_files:
        jdir.mkdir(parents=True, exist_ok=True)
        (jdir / "job_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        ann.write_bytes(b"synthetic-annotated-mp4")
    with job_manager._lock:
        job_manager._jobs[jid] = state
    return jid, vid, up, ann, jdir


def _cleanup(jid: str, vid: str, up: Path, ann: Path, jdir: Path):
    with job_manager._lock:
        job_manager._jobs.pop(jid, None)
        if not any(j.get("video_id") == vid for j in job_manager._jobs.values()):
            job_manager._videos.pop(vid, None)
            job_manager._save_video_index()
    if jdir.exists():
        shutil.rmtree(jdir, ignore_errors=True)
    ann.unlink(missing_ok=True)
    if not any(j.get("video_id") == vid for j in job_manager.list_jobs()):
        up.unlink(missing_ok=True)


def test_health_models_and_upload_validation():
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert h.json()["auto_training_disabled"] is True

        m = client.get("/api/models/status")
        assert m.status_code == 200
        body = m.json()
        assert body["detectors"]["o2_baseline_yolov8s"]["available"] is True
        assert body["detectors"]["o3_adverse_yolov8s"]["available"] is True
        assert body["forecasting"]["video_lstm"]["available"] is True

        assert client.post("/api/videos/upload", files={"file": ("notes.txt", b"hello", "text/plain")}).status_code == 400
        assert client.post("/api/videos/upload", files={"file": ("empty.mp4", b"", "video/mp4")}).status_code == 400
        assert client.post("/api/videos/upload", files={"file": ("bad.mp4", b"\x00bad" * 20, "video/mp4")}).status_code == 400


def test_end_to_end_synthetic_video_job_and_cleanup_deletion(tmp_path: Path):
    mp4 = tmp_path / "sample_road.mp4"
    writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for i in range(20):
        frame = np.full((240, 320, 3), 80, dtype=np.uint8)
        cv2.rectangle(frame, (40 + i * 8, 90), (80 + i * 8, 120), (220, 220, 220), -1)
        writer.write(frame)
    writer.release()

    with TestClient(app) as client:
        with mp4.open("rb") as fh:
            up = client.post("/api/videos/upload", files={"file": ("sample_road.mp4", fh, "video/mp4")})
        assert up.status_code == 200
        vid = up.json()["video_id"]

        created = client.post(
            "/api/jobs",
            json={"video_id": vid, "line_orientation": "auto", "max_frames": 20},
        )
        assert created.status_code == 200
        jid = created.json()["job_id"]

        final = None
        for _ in range(90):
            r = client.get(f"/api/jobs/{jid}")
            assert r.status_code == 200
            final = r.json()
            if final["job"]["status"] in ("completed", "failed"):
                break
            time.sleep(0.4)

        assert final is not None and final["job"]["status"] == "completed"
        assert final["result"]["forecast"]["forecast_status"] == "insufficient_history"

        # Clean up via DELETE endpoint
        d = client.delete(f"/api/jobs/{jid}")
        assert d.status_code == 200
        assert d.json()["deleted"] is True
        assert client.get(f"/api/jobs/{jid}").status_code == 404


def test_delete_safety_running_interrupted_missing_traversal_and_shared_uploads():
    j_int, v_int, up_int, ann_int, dir_int = _seed_job("clip_int.mp4", "interrupted")
    j_run, v_run, up_run, ann_run, dir_run = _seed_job("clip_run.mp4", "running")
    j_miss, v_miss, up_miss, ann_miss, dir_miss = _seed_job("clip_ghost.mp4", "completed", create_files=False)
    j_dup1, v_dup1, up_dup1, ann_dup1, dir_dup1 = _seed_job("night_2.mp4", "completed")
    j_dup2, v_dup2, up_dup2, ann_dup2, dir_dup2 = _seed_job("night_2.mp4", "completed")
    j_shr, _, _, ann_shr, dir_shr = _seed_job("night_2.mp4", "completed", shared_video_id=v_dup2)

    try:
        with TestClient(app) as client:
            # Interrupted job deletable cleanly
            assert client.delete(f"/api/jobs/{j_int}").status_code == 200
            assert not up_int.exists() and not ann_int.exists() and not dir_int.exists()

            # Running job rejected with HTTP 409
            r_run = client.delete(f"/api/jobs/{j_run}")
            assert r_run.status_code == 409
            assert up_run.exists() and ann_run.exists() and dir_run.exists()

            # Nonexistent job returns 404
            assert client.delete("/api/jobs/job_nonexistent_12345").status_code == 404

            # Missing files handled gracefully
            assert client.delete(f"/api/jobs/{j_miss}").status_code == 200

            # Path traversal rejected
            with pytest.raises(InvalidJobIdError):
                job_manager.delete_job("../weights")
            assert client.delete("/api/jobs/..%2F..%2FREADME.md").status_code in (400, 404)

            # Same filename independence & shared video_id retention
            assert client.delete(f"/api/jobs/{j_dup1}").status_code == 200
            assert not up_dup1.exists() and up_dup2.exists() and dir_dup2.exists()

            r_shr = client.delete(f"/api/jobs/{j_dup2}")
            assert r_shr.status_code == 200
            assert r_shr.json()["removed_artifacts"]["uploaded_video_shared_retained"] is True
            assert up_dup2.exists()

            assert client.delete(f"/api/jobs/{j_shr}").status_code == 200
            assert not up_dup2.exists()
    finally:
        _cleanup(j_int, v_int, up_int, ann_int, dir_int)
        _cleanup(j_run, v_run, up_run, ann_run, dir_run)
        _cleanup(j_miss, v_miss, up_miss, ann_miss, dir_miss)
        _cleanup(j_dup1, v_dup1, up_dup1, ann_dup1, dir_dup1)
        _cleanup(j_dup2, v_dup2, up_dup2, ann_dup2, dir_dup2)
        _cleanup(j_shr, v_dup2, up_dup2, ann_shr, dir_shr)
