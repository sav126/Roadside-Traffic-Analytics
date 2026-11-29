"""
Background Job Manager with Disk-Persisted State, Progress Tracking, and Crash Recovery.

Executes real detection -> tracking -> counting -> annotated MP4 rendering -> VideoTrafficLSTM
forecasting -> threshold congestion estimation sequentially in a single GPU worker thread so
FastAPI stays responsive and CUDA GPU (optional) never OOMs.
"""

from __future__ import annotations

import atexit
import json
import logging
import re
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from backend.models.schemas import JobCreateRequest
from backend.services.congestion import CongestionEstimator
from backend.services.forecaster_video import VideoForecastCheckpointError, VideoTrafficForecaster
from backend.services.line_counter import VirtualLineConfig
from backend.services.video_analyzer import AnalysisConfig, ModelCheckpointError, TrafficVideoAnalyzer
from backend.utils.video_io import VideoValidationError, export_sequence_to_mp4, is_ucsd_highway_clip, validate_video_file

JOB_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{3,80}$")


class JobActiveError(RuntimeError):
    """Raised when attempting to delete a job that is currently queued or running."""


class InvalidJobIdError(ValueError):
    """Raised when a job ID fails strict format validation (e.g., path traversal attempt)."""

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
UPLOADS_DIR = PROJECT_ROOT / "outputs" / "uploads"
JOBS_DIR = PROJECT_ROOT / "outputs" / "predictions" / "jobs"
ANNOTATED_DIR = PROJECT_ROOT / "outputs" / "annotated_videos"

DETECTOR_CHECKPOINTS: Dict[str, Path] = {
    "o2_baseline_yolov8s": PROJECT_ROOT / "weights" / "detector" / "o2_baseline_yolov8s_best.pt",
    "o3_adverse_yolov8s": PROJECT_ROOT / "weights" / "detector" / "o3_adverse_yolov8s_best.pt",
}


def _setup_logger() -> logging.Logger:
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("backend_api")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        fh = logging.FileHandler(log_dir / "backend_api.log", mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


class JobManager:
    """Thread-safe, disk-backed video analysis job manager."""

    def __init__(self) -> None:
        self.logger = _setup_logger()
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        JOBS_DIR.mkdir(parents=True, exist_ok=True)
        ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu_video_worker")
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._videos: Dict[str, Dict[str, Any]] = {}
        self._load_existing_state_and_recover()

    def _video_index_path(self) -> Path:
        return UPLOADS_DIR / "videos_index.json"

    def _job_state_path(self, job_id: str) -> Path:
        return JOBS_DIR / job_id / "job_state.json"

    def _job_result_path(self, job_id: str) -> Path:
        return JOBS_DIR / job_id / "complete_result.json"

    def _save_video_index(self) -> None:
        self._video_index_path().write_text(json.dumps(self._videos, indent=2), encoding="utf-8")

    def _save_job_state(self, state: Dict[str, Any]) -> None:
        p = self._job_state_path(state["job_id"])
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp.replace(p)

    def _load_existing_state_and_recover(self) -> None:
        if self._video_index_path().exists():
            try:
                loaded = json.loads(self._video_index_path().read_text(encoding="utf-8"))
                # Retain only videos still present on disk
                self._videos = {
                    vid: meta for vid, meta in loaded.items()
                    if Path(meta.get("stored_path", "")).exists()
                }
            except Exception as exc:
                self.logger.warning("Failed reading videos_index.json: %s", exc)
                self._videos = {}

        recovered = 0
        for state_file in sorted(JOBS_DIR.glob("*/job_state.json")):
            try:
                st = json.loads(state_file.read_text(encoding="utf-8"))
                jid = st["job_id"]
                if st.get("status") in ("queued", "running"):
                    st["status"] = "interrupted"
                    st["error"] = (
                        "Job was interrupted before completion (backend restart or unexpected termination). "
                        "Use POST /api/jobs/{job_id}/retry to recover and re-run."
                    )
                    st["completed_at"] = datetime.now().isoformat()
                    self._save_job_state(st)
                    recovered += 1
                self._jobs[jid] = st
            except Exception as exc:
                self.logger.warning("Failed loading job state %s: %s", state_file, exc)
        if recovered:
            self.logger.warning("Recovered %d interrupted video job(s) on startup.", recovered)

    def register_uploaded_video(self, original_filename: str, temp_file_path: Path) -> Dict[str, Any]:
        orig_skip = is_ucsd_highway_clip(Path(original_filename))
        meta = validate_video_file(temp_file_path, skip_first_frame=orig_skip)
        vid = uuid.uuid4().hex[:12]
        safe_name = "".join(c if (c.isalnum() or c in "._-") else "_" for c in Path(original_filename).name)
        stored_path = UPLOADS_DIR / f"{vid}_{safe_name}"
        shutil.move(str(temp_file_path), str(stored_path))

        record = {
            "video_id": vid,
            "filename": safe_name,
            "stored_path": str(stored_path),
            "size_bytes": stored_path.stat().st_size,
            "width": meta.width,
            "height": meta.height,
            "fps": meta.fps,
            "total_frames": meta.total_frames,
            "duration_sec": meta.duration_sec,
            "codec": meta.codec,
            "skip_first_frame_recommended": meta.skip_first_frame,
            "uploaded_at": datetime.now().isoformat(),
        }
        with self._lock:
            self._videos[vid] = record
            self._save_video_index()
        self.logger.info("Registered video %s (%s, %dx%d, %.1fs)", vid, safe_name, meta.width, meta.height, meta.duration_sec)
        return record

    def import_real_sample(self, sample_type: str, sample_name: str, max_frames: Optional[int] = 450) -> Dict[str, Any]:
        """Creates an analyzable upload copy from read-only raw datasets without touching datasets/raw/."""
        vid = uuid.uuid4().hex[:12]
        if sample_type == "ucsd_avi":
            src = PROJECT_ROOT / "datasets" / "raw" / "highway_videos" / "video" / sample_name
            if not src.exists() or not src.is_file():
                raise FileNotFoundError(f"UCSD sample clip not found: {sample_name}")
            dst = UPLOADS_DIR / f"{vid}_{src.name}"
            shutil.copy2(src, dst)
            meta = validate_video_file(dst)
            safe_name = src.name
        elif sample_type == "detrac_test":
            raw_ua = PROJECT_ROOT / "datasets" / "raw" / "ua_detrac"
            img_root = raw_ua / "DETRAC-Images" / "DETRAC-Images"
            if not img_root.exists():
                img_root = raw_ua / "DETRAC-Images"
            seq_dir = img_root / sample_name
            if not seq_dir.exists() or not seq_dir.is_dir():
                raise FileNotFoundError(f"UA-DETRAC test sequence not found: {sample_name}")
            safe_name = f"{sample_name}_clip.mp4"
            dst = UPLOADS_DIR / f"{vid}_{safe_name}"
            meta = export_sequence_to_mp4(seq_dir, dst, fps=25.0, max_frames=max_frames)
        else:
            raise ValueError(f"Unsupported sample_type: {sample_type}")

        record = {
            "video_id": vid,
            "filename": safe_name,
            "stored_path": str(dst),
            "size_bytes": dst.stat().st_size,
            "width": meta.width,
            "height": meta.height,
            "fps": meta.fps,
            "total_frames": meta.total_frames,
            "duration_sec": meta.duration_sec,
            "codec": meta.codec,
            "skip_first_frame_recommended": meta.skip_first_frame,
            "source_sample": f"{sample_type}:{sample_name}",
            "uploaded_at": datetime.now().isoformat(),
        }
        with self._lock:
            self._videos[vid] = record
            self._save_video_index()
        self.logger.info("Imported real sample %s:%s -> video_id=%s", sample_type, sample_name, vid)
        return record

    def list_videos(self) -> List[Dict[str, Any]]:
        with self._lock:
            vids = list(self._videos.values())
        return sorted(vids, key=lambda x: x.get("uploaded_at", ""), reverse=True)

    def get_video(self, video_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._videos.get(video_id)

    def validate_model_available(self, model_id: str) -> Path:
        ckpt = DETECTOR_CHECKPOINTS.get(model_id)
        if ckpt is None:
            raise ModelCheckpointError(f"Unknown detector model_id '{model_id}'. Valid: {list(DETECTOR_CHECKPOINTS.keys())}")
        if not ckpt.exists() or ckpt.stat().st_size == 0:
            raise ModelCheckpointError(
                f"Detector model '{model_id}' checkpoint is unavailable at '{ckpt.relative_to(PROJECT_ROOT).as_posix()}'. "
                "Train this model first or select an available checkpoint."
            )
        return ckpt

    def create_job(self, req: JobCreateRequest) -> Dict[str, Any]:
        video = self.get_video(req.video_id)
        if video is None:
            raise VideoValidationError(f"Video ID '{req.video_id}' not found. Upload a video first.")
        ckpt = self.validate_model_available(req.model_id)

        job_id = f"job_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        state: Dict[str, Any] = {
            "job_id": job_id,
            "video_id": req.video_id,
            "video_filename": video["filename"],
            "status": "queued",
            "progress_pct": 0.0,
            "frames_processed": 0,
            "total_frames": int(video["total_frames"]),
            "created_at": datetime.now().isoformat(),
            "started_at": None,
            "completed_at": None,
            "error": None,
            "config": req.model_dump(),
            "checkpoint_used": str(ckpt.relative_to(PROJECT_ROOT).as_posix()),
            "summary": None,
            "result_available": False,
        }
        with self._lock:
            self._jobs[job_id] = state
            self._save_job_state(state)
            if getattr(self._executor, "_shutdown", False):
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="traffic_job")

        self._executor.submit(self._run_job_worker, job_id)
        return dict(state)

    def retry_job(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            existing = self._jobs.get(job_id)
            if existing is None:
                raise KeyError(f"Job '{job_id}' not found.")
            if existing["status"] in ("queued", "running"):
                return dict(existing)
            req = JobCreateRequest(**existing["config"])
        # Validate video & model still exist
        if self.get_video(req.video_id) is None:
            raise VideoValidationError(f"Source video '{req.video_id}' no longer exists on disk.")
        self.validate_model_available(req.model_id)

        with self._lock:
            st = self._jobs[job_id]
            st["status"] = "queued"
            st["progress_pct"] = 0.0
            st["frames_processed"] = 0
            st["error"] = None
            st["started_at"] = None
            st["completed_at"] = None
            st["result_available"] = False
            self._save_job_state(st)

        self._executor.submit(self._run_job_worker, job_id)
        return dict(st)

    def _run_job_worker(self, job_id: str) -> None:
        with self._lock:
            st = self._jobs[job_id]
            st["status"] = "running"
            st["started_at"] = datetime.now().isoformat()
            self._save_job_state(st)
            req = JobCreateRequest(**st["config"])
            video = self._videos[req.video_id]

        job_dir = JOBS_DIR / job_id
        ann_mp4 = ANNOTATED_DIR / f"{job_id}.mp4"

        def on_progress(done: int, total: int) -> None:
            pct = round(min(99.0, 100.0 * done / max(1, total)), 1)
            with self._lock:
                st = self._jobs[job_id]
                st["frames_processed"] = int(done)
                st["total_frames"] = int(total)
                st["progress_pct"] = pct
                self._save_job_state(st)

        try:
            ckpt = self.validate_model_available(req.model_id)
            pos_ratio = req.line_position_ratio if req.line_position_ratio is not None else req.line_y_ratio
            if req.line_orientation == "vertical":
                line_cfg = VirtualLineConfig.from_orientation("vertical", position_ratio=pos_ratio)
            elif req.line_orientation == "horizontal":
                line_cfg = VirtualLineConfig(
                    x1_ratio=req.line_x1_ratio,
                    y1_ratio=pos_ratio,
                    x2_ratio=req.line_x2_ratio,
                    y2_ratio=pos_ratio,
                    orientation="horizontal",
                )
            else:
                line_cfg = VirtualLineConfig.from_orientation("horizontal", position_ratio=pos_ratio)

            a_cfg = AnalysisConfig(
                checkpoint_path=str(ckpt),
                model_id=req.model_id,
                tracker_name=req.tracker,
                conf_threshold=req.conf_threshold,
                iou_threshold=req.iou_threshold,
                line_orientation=req.line_orientation,
                line_position_ratio=pos_ratio,
                line_cfg=line_cfg,
                interval_seconds=req.interval_seconds,
                skip_first_frame=req.skip_first_frame,
                save_annotated_video=True,
                evaluation_type="live_web_job",
            )
            analyzer = TrafficVideoAnalyzer(a_cfg)
            analysis_doc = analyzer.analyze_video(
                video["stored_path"],
                output_dir=job_dir,
                annotated_video_path=ann_mp4,
                progress_cb=on_progress,
            )

            # Feed exact observed intervals into VideoTrafficLSTM + CongestionEstimator
            cong_est = CongestionEstimator()
            try:
                vfc = VideoTrafficForecaster(congestion_estimator=cong_est)
                forecast_doc = vfc.forecast_from_intervals(
                    analysis_doc["intervals"],
                    horizon_steps=req.horizon_steps,
                    interval_seconds=req.interval_seconds,
                )
            except VideoForecastCheckpointError as exc:
                obs_cong = cong_est.classify_observed_intervals(analysis_doc["intervals"])
                forecast_doc = {
                    "forecast_status": "model_unavailable",
                    "forecast_available": False,
                    "reason": str(exc),
                    "model_name": "VideoTrafficLSTM",
                    "predictions": [],
                    "current_congestion": obs_cong["current_congestion"],
                    "predicted_congestion": None,
                    "congestion_analysis": {"observed": obs_cong, "predicted": None},
                }

            complete_doc = {
                "job_id": job_id,
                "video_id": req.video_id,
                "video_filename": video["filename"],
                "completed_at": datetime.now().isoformat(),
                "analysis": analysis_doc,
                "forecast": forecast_doc,
            }
            self._job_result_path(job_id).write_text(json.dumps(complete_doc, indent=2), encoding="utf-8")

            cs = analysis_doc["counting_summary"]
            cur_lvl = (forecast_doc.get("current_congestion") or {}).get("level")
            pred_lvl = (forecast_doc.get("predicted_congestion") or {}).get("level")
            summary = {
                "total_crossings": cs["total_crossings"],
                "unique_tracked_vehicles": cs["unique_tracked_vehicles"],
                "class_counts": cs["class_counts"],
                "direction_counts": cs["direction_counts"],
                "line_orientation": cs["line_config"]["orientation"],
                "orientation_analysis": cs.get("orientation_analysis"),
                "overall_volume_per_min": cs["overall_volume_per_min"],
                "mean_active_vehicles": cs["mean_active_vehicles_overall"],
                "current_congestion": cur_lvl,
                "predicted_congestion": pred_lvl,
                "forecast_status": forecast_doc.get("forecast_status"),
                "processing_fps": analysis_doc["performance"]["processing_fps"],
                "peak_vram_mb": analysis_doc["performance"]["peak_vram_mb"],
            }

            with self._lock:
                st = self._jobs[job_id]
                st["status"] = "completed"
                st["progress_pct"] = 100.0
                st["frames_processed"] = analysis_doc["video_metadata"]["frames_processed"]
                st["completed_at"] = complete_doc["completed_at"]
                st["summary"] = summary
                st["result_available"] = True
                self._save_job_state(st)
            self.logger.info("Job %s completed cleanly: %s", job_id, summary)
        except Exception as exc:
            self.logger.exception("Job %s failed: %s", job_id, exc)
            with self._lock:
                st = self._jobs[job_id]
                st["status"] = "failed"
                st["error"] = str(exc)
                st["completed_at"] = datetime.now().isoformat()
                self._save_job_state(st)
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            items = [dict(v) for v in self._jobs.values()]
        return sorted(items, key=lambda x: x.get("created_at", ""), reverse=True)

    def get_job_state(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            st = self._jobs.get(job_id)
            return dict(st) if st else None

    def get_job_result(self, job_id: str) -> Optional[Dict[str, Any]]:
        rp = self._job_result_path(job_id)
        if not rp.exists():
            return None
        return json.loads(rp.read_text(encoding="utf-8"))

    def active_jobs_count(self) -> int:
        with self._lock:
            return sum(1 for v in self._jobs.values() if v.get("status") in ("queued", "running"))

    @staticmethod
    def _validate_job_id(job_id: str) -> str:
        if not isinstance(job_id, str) or not JOB_ID_PATTERN.fullmatch(job_id):
            raise InvalidJobIdError("Invalid job ID format.")
        return job_id

    @staticmethod
    def _is_strictly_inside(candidate: Path, allowed_root: Path) -> bool:
        try:
            resolved_root = allowed_root.resolve()
            resolved_cand = candidate.resolve(strict=False)
            return resolved_cand != resolved_root and resolved_cand.is_relative_to(resolved_root)
        except Exception:
            return False

    def delete_job(self, job_id: str) -> Dict[str, Any]:
        """
        Safely deletes a single non-running video job and its conclusively associated files:
          - Job-specific output directory under `outputs/predictions/jobs/<job_id>/`
          - Job-specific annotated video under `outputs/annotated_videos/<job_id>.mp4`
          - Associated uploaded video under `outputs/uploads/` ONLY if no other job references
            that same `video_id`.
        Never deletes running/queued jobs, shared resources, datasets, checkpoints, or reports.
        """
        self._validate_job_id(job_id)

        with self._lock:
            existing = self._jobs.get(job_id)
            if existing is None:
                raise KeyError(f"Job '{job_id}' not found.")

            status = str(existing.get("status", "")).lower()
            if status in ("running", "queued"):
                raise JobActiveError(
                    "This video is currently processing. Please wait for processing to finish before deleting it."
                )

            video_id = str(existing.get("video_id") or "")
            video_filename = str(existing.get("video_filename") or "")

            # Check whether any OTHER job references the same uploaded video_id
            video_shared = bool(
                video_id
                and any(
                    oid != job_id and str(ojob.get("video_id") or "") == video_id
                    for oid, ojob in self._jobs.items()
                )
            )
            video_record = dict(self._videos[video_id]) if (video_id and video_id in self._videos) else None

            # Delete job-specific directory strictly within JOBS_DIR
            job_dir = JOBS_DIR / job_id
            job_dir_removed = False
            if self._is_strictly_inside(job_dir, JOBS_DIR) and job_dir.exists() and job_dir.is_dir():
                shutil.rmtree(job_dir)
                job_dir_removed = True

            # Delete job-specific annotated video strictly within ANNOTATED_DIR
            ann_mp4 = ANNOTATED_DIR / f"{job_id}.mp4"
            ann_removed = False
            if self._is_strictly_inside(ann_mp4, ANNOTATED_DIR) and ann_mp4.exists() and ann_mp4.is_file():
                ann_mp4.unlink()
                ann_removed = True

            # Delete uploaded video ONLY if conclusively owned (not referenced by any other job)
            # and strictly inside UPLOADS_DIR
            upload_removed = False
            if video_record and not video_shared:
                raw_stored = video_record.get("stored_path")
                if raw_stored:
                    stored_path = Path(raw_stored)
                    if self._is_strictly_inside(stored_path, UPLOADS_DIR) and stored_path.exists() and stored_path.is_file():
                        stored_path.unlink()
                        upload_removed = True
                self._videos.pop(video_id, None)
                self._save_video_index()

            # Remove job from in-memory registry last
            self._jobs.pop(job_id, None)

        self.logger.info(
            "Deleted job %s (%s): job_dir=%s, annotated_mp4=%s, uploaded_video=%s, shared_video_retained=%s",
            job_id,
            video_filename,
            job_dir_removed,
            ann_removed,
            upload_removed,
            video_shared,
        )
        return {
            "deleted": True,
            "job_id": job_id,
            "video_id": video_id,
            "video_filename": video_filename,
            "removed_artifacts": {
                "job_directory_removed": job_dir_removed,
                "annotated_video_removed": ann_removed,
                "uploaded_video_removed": upload_removed,
                "uploaded_video_shared_retained": video_shared,
            },
            "message": f"Deleted '{video_filename}' and its associated results.",
        }

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)


# Singleton instance shared by FastAPI routers
job_manager = JobManager()
atexit.register(job_manager.shutdown)
