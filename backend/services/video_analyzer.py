"""
End-to-End Video Detection, Multi-Object Tracking, Virtual-Line Counting,
Oblique Perspective Analysis, and Synchronized Annotated Video Renderer.

Strict guarantees:
  - Uses ONLY trained project checkpoints (raises ModelCheckpointError if missing/invalid;
    NEVER silently downloads or loads an unrelated pretrained model).
  - Sequential frame-by-frame processing (safe for efficient memory usage.
  - Produces annotated video + CSV/JSON volume records + crossing events from the exact same job.
  - Preserves raw inputs (never modifies datasets/raw/).
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "configs" / ".ultralytics"))

import cv2
import numpy as np
import psutil
import torch
import yaml
from ultralytics import YOLO

from backend.services.adverse_enhancer import AdaptiveAdverseEnhancer, AdverseEnhancementConfig
from backend.services.line_counter import (
    VALID_CLASSES,
    VirtualLineConfig,
    VirtualLineCounter,
    detect_dominant_traffic_orientation,
)
from backend.services.perspective import PerspectiveAnalyzer, PerspectiveZoneConfig
from backend.utils.video_io import (
    VideoMetadata,
    VideoValidationError,
    create_video_writer,
    iter_video_frames,
    validate_image_sequence,
    validate_video_file,
)

EXPECTED_UA_DETRAC_CLASSES = {0: "car", 1: "van", 2: "bus", 3: "others"}

# BGR colors per vehicle class (distinct, readable on dark/light roads)
CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "car": (235, 130, 37),     # Crisp steel-blue
    "van": (22, 163, 74),      # Emerald green
    "bus": (11, 158, 245),     # Amber-orange
    "others": (220, 70, 210),  # Magenta
}


class ModelCheckpointError(RuntimeError):
    """Raised when a configured detector checkpoint is missing, unreadable, or has wrong classes."""


def _setup_logger() -> logging.Logger:
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("video_analyzer")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        fh = logging.FileHandler(log_dir / "video_analysis.log", mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def _safe_rel(p: Optional[Path]) -> Optional[str]:
    if p is None:
        return None
    try:
        return str(p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix())
    except ValueError:
        return str(p.resolve().as_posix())


def load_tracking_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    p = Path(config_path) if config_path else (PROJECT_ROOT / "configs" / "tracking_counting.yaml")
    return yaml.safe_load(p.read_text(encoding="utf-8"))


@dataclass
class AnalysisConfig:
    checkpoint_path: str = "weights/detector/o2_baseline_yolov8s_best.pt"
    model_id: str = "o2_baseline_yolov8s"
    tracker_name: str = "bytetrack"  # "bytetrack" | "botsort"
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    imgsz: int = 640
    half_precision: bool = True
    line_orientation: str = "horizontal"  # "auto" | "horizontal" | "vertical"
    line_position_ratio: Optional[float] = None
    auto_orientation_probe_frames: int = 45
    line_cfg: VirtualLineConfig = field(default_factory=VirtualLineConfig)
    interval_seconds: float = 2.0
    zones_cfg: PerspectiveZoneConfig = field(default_factory=PerspectiveZoneConfig)
    roi_polygon_norm: List[Tuple[float, float]] = field(default_factory=list)
    ignored_regions_px: List[Tuple[float, float, float, float]] = field(default_factory=list)
    mask_ignored_on_input: bool = False
    skip_first_frame: Optional[bool] = None
    save_annotated_video: bool = True
    draw_perspective_zones: bool = True
    draw_counting_line: bool = True
    draw_hud: bool = True
    draw_track_trails: bool = True
    trail_length: int = 15
    max_frames: Optional[int] = None
    evaluation_type: str = "live_inference"  # "annotation_evaluated" | "qualitative_unlabeled_video" | "live_inference"
    adaptive_enhancement: bool = False
    enhancer_cfg: AdverseEnhancementConfig = field(default_factory=lambda: AdverseEnhancementConfig(enabled=False))


class TrafficVideoAnalyzer:
    """Runs detection, persistent multi-object tracking, virtual-line counting, and rendering."""

    def __init__(self, cfg: Optional[AnalysisConfig] = None) -> None:
        self.cfg = cfg or AnalysisConfig()
        self.logger = _setup_logger()
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.model: Optional[YOLO] = None
        self.class_names: Dict[int, str] = {}

    def _resolve_checkpoint(self) -> Path:
        p = Path(self.cfg.checkpoint_path)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        if not p.exists() or not p.is_file() or p.stat().st_size == 0:
            msg = (
                f"Detector checkpoint unavailable: '{p}'. "
                "Refusing to fall back to an unrelated pretrained model. Train or provide a valid UA-DETRAC checkpoint."
            )
            self.logger.error(msg)
            raise ModelCheckpointError(msg)
        return p

    def load_model(self) -> YOLO:
        ckpt_path = self._resolve_checkpoint()
        try:
            model = YOLO(str(ckpt_path))
        except Exception as exc:
            msg = f"Failed to load detector checkpoint '{ckpt_path}': {exc}"
            self.logger.error(msg)
            raise ModelCheckpointError(msg) from exc

        names = {int(k): str(v) for k, v in dict(model.names).items()}
        if names != EXPECTED_UA_DETRAC_CLASSES:
            msg = (
                f"Checkpoint '{ckpt_path.name}' class schema mismatch: got {names}, "
                f"expected UA-DETRAC classes {EXPECTED_UA_DETRAC_CLASSES}."
            )
            self.logger.error(msg)
            raise ModelCheckpointError(msg)

        self.model = model
        self.class_names = names
        return model

    def _tracker_yaml(self) -> str:
        t = self.cfg.tracker_name.lower().strip()
        if t in ("bytetrack", "bytetrack.yaml"):
            return "bytetrack.yaml"
        if t in ("botsort", "botsort.yaml"):
            return "botsort.yaml"
        raise ValueError(f"Unsupported tracker '{self.cfg.tracker_name}'. Choose 'bytetrack' or 'botsort'.")

    def _draw_annotations(
        self,
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
        counter: VirtualLineCounter,
        perspective: PerspectiveAnalyzer,
        flash_frames_left: int,
        current_fps: float,
    ) -> np.ndarray:
        canvas = frame.copy()
        h, w = canvas.shape[:2]

        if self.cfg.draw_perspective_zones:
            perspective.draw_zones(canvas)

        # Draw virtual counting line & direction indicators
        if self.cfg.draw_counting_line:
            p1 = (int(round(counter.p1[0])), int(round(counter.p1[1])))
            p2 = (int(round(counter.p2[0])), int(round(counter.p2[1])))
            line_color = (0, 255, 140) if flash_frames_left > 0 else (0, 215, 255)
            cv2.line(canvas, p1, p2, line_color, 3 if flash_frames_left > 0 else 2, cv2.LINE_AA)
            mid_x = (p1[0] + p2[0]) // 2
            mid_y = (p1[1] + p2[1]) // 2
            cv2.putText(
                canvas,
                f"COUNT LINE ({counter.cfg.direction_pos_label}: {counter.direction_counts[counter.cfg.direction_pos_label]} | "
                f"{counter.cfg.direction_neg_label}: {counter.direction_counts[counter.cfg.direction_neg_label]})",
                (max(8, mid_x - 150), max(22, mid_y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50 if w >= 640 else 0.36,
                line_color,
                1 if w < 640 else 2,
                cv2.LINE_AA,
            )

        # Draw detections, track IDs, and trails
        font_scale = 0.48 if w >= 640 else 0.34
        thickness = 2 if w >= 640 else 1
        for det in detections:
            x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
            tid = det["track_id"]
            cls_name = det["cls_name"]
            conf = det["conf"]
            color = CLASS_COLORS_BGR.get(cls_name, (200, 200, 200))

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
            label = f"ID:{tid} {cls_name} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            ly = max(th + 4, y1 - 3)
            cv2.rectangle(canvas, (x1, ly - th - 4), (x1 + tw + 4, ly + 2), color, -1)
            cv2.putText(canvas, label, (x1 + 2, ly - 1), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

            if self.cfg.draw_track_trails:
                trail = counter.get_track_trail(tid)
                if len(trail) >= 2:
                    pts = np.array(trail, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(canvas, [pts], False, color, 1, cv2.LINE_AA)

        # Translucent HUD overlay (clean end-user traffic telemetry only)
        if self.cfg.draw_hud:
            hud_w = min(w - 16, 315 if w >= 640 else 228)
            hud_h = 94 if w >= 640 else 74
            overlay = canvas.copy()
            cv2.rectangle(overlay, (8, 8), (8 + hud_w, 8 + hud_h), (15, 23, 42), -1)
            cv2.addWeighted(overlay, 0.74, canvas, 0.26, 0, canvas)
            cv2.rectangle(canvas, (8, 8), (8 + hud_w, 8 + hud_h), (37, 99, 235), 1)

            fs = 0.46 if w >= 640 else 0.34
            dy = 19 if w >= 640 else 15
            intervals = counter.get_interval_records()
            cur_vol = intervals[-1]["volume_per_min"] if intervals else 0.0
            lines = [
                f"TOTAL VEHICLES: {len(counter.events)}  |  TRACKED: {len(counter._all_unique_ids)}",
                f"Car:{counter.class_counts['car']} Van:{counter.class_counts['van']} Bus:{counter.class_counts['bus']} Other:{counter.class_counts['others']}",
                f"Active Now: {len(detections)}  |  Volume: {cur_vol:.1f} veh/min",
                f"Counting Line: {counter.cfg.orientation.upper()} ({counter.cfg.direction_pos_label}/{counter.cfg.direction_neg_label})",
            ]
            for i, text in enumerate(lines):
                cv2.putText(
                    canvas, text, (16, 26 + i * dy),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (241, 245, 249), 1, cv2.LINE_AA,
                )

        return canvas

    def _run_frame_stream(
        self,
        meta: VideoMetadata,
        frame_iter,
        output_dir: Path,
        annotated_video_path: Optional[Path] = None,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, Any]:
        # Always load fresh model instance per video so Ultralytics tracker state resets cleanly!
        model = self.load_model()
        tracker_yaml = self._tracker_yaml()

        perspective = PerspectiveAnalyzer(
            frame_width=meta.width,
            frame_height=meta.height,
            zones=self.cfg.zones_cfg,
            roi_polygon_norm=self.cfg.roi_polygon_norm,
            ignored_regions_px=self.cfg.ignored_regions_px,
        )

        requested_ori = self.cfg.line_orientation.lower().strip()
        auto_mode = (requested_ori == "auto")
        probe_limit = max(10, min(int(self.cfg.auto_orientation_probe_frames), meta.total_frames or 45))
        orientation_analysis: Dict[str, Any] = {
            "requested_orientation": requested_ori,
            "resolved_line_orientation": self.cfg.line_cfg.orientation,
            "dominant_motion": "manual_override",
            "confidence": 1.0,
            "uncertain": False,
            "note": f"Manual {self.cfg.line_cfg.orientation} counting line configured.",
        }

        counter: Optional[VirtualLineCounter] = None
        if not auto_mode:
            if self.cfg.line_position_ratio is not None:
                resolved_cfg = VirtualLineConfig.from_orientation(
                    requested_ori,
                    position_ratio=self.cfg.line_position_ratio,
                    hysteresis_px=self.cfg.line_cfg.hysteresis_px,
                    min_track_hits=self.cfg.line_cfg.min_track_hits,
                    single_count_per_track=self.cfg.line_cfg.single_count_per_track,
                    max_track_age_frames=self.cfg.line_cfg.max_track_age_frames,
                )
            else:
                resolved_cfg = self.cfg.line_cfg
            orientation_analysis["resolved_line_orientation"] = resolved_cfg.orientation
            counter = VirtualLineCounter(
                frame_width=meta.width,
                frame_height=meta.height,
                fps=meta.fps,
                line_cfg=resolved_cfg,
                interval_seconds=self.cfg.interval_seconds,
                trail_length=self.cfg.trail_length,
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        writer = None
        used_codec = None
        if self.cfg.save_annotated_video and annotated_video_path is not None:
            writer, used_codec = create_video_writer(
                annotated_video_path, meta.width, meta.height, meta.fps, logger=self.logger
            )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        proc = psutil.Process()
        cpu_samples: List[float] = []
        frames_processed = 0
        empty_detection_frames = 0
        total_raw_detections = 0
        flash_frames = 0
        probe_buffer: List[Tuple[int, Optional[np.ndarray], List[Dict[str, Any]], float]] = []
        t_start = time.perf_counter()

        def _finalize_auto_counter() -> VirtualLineCounter:
            nonlocal counter, flash_frames, orientation_analysis
            det_seq = [item[2] for item in probe_buffer]
            ori_info = detect_dominant_traffic_orientation(det_seq)
            rec_ori = ori_info["recommended_line_orientation"]
            pos = self.cfg.line_position_ratio if self.cfg.line_position_ratio is not None else (0.50 if rec_ori == "vertical" else 0.58)
            auto_cfg = VirtualLineConfig.from_orientation(
                rec_ori,
                position_ratio=pos,
                hysteresis_px=self.cfg.line_cfg.hysteresis_px,
                min_track_hits=self.cfg.line_cfg.min_track_hits,
                single_count_per_track=self.cfg.line_cfg.single_count_per_track,
                max_track_age_frames=self.cfg.line_cfg.max_track_age_frames,
            )
            orientation_analysis = {
                "requested_orientation": "auto",
                "resolved_line_orientation": rec_ori,
                **ori_info,
            }
            c = VirtualLineCounter(
                frame_width=meta.width,
                frame_height=meta.height,
                fps=meta.fps,
                line_cfg=auto_cfg,
                interval_seconds=self.cfg.interval_seconds,
                trail_length=self.cfg.trail_length,
            )
            elapsed_now = max(1e-6, time.perf_counter() - t_start)
            fps_now = max(1, len(probe_buffer)) / elapsed_now
            for bfidx, bframe, bdets, bocc in probe_buffer:
                evs = c.update(bfidx, bdets, frame_occupancy=bocc)
                if evs:
                    flash_frames = 5
                elif flash_frames > 0:
                    flash_frames -= 1
                if writer is not None and bframe is not None:
                    writer.write(self._draw_annotations(bframe, bdets, c, perspective, flash_frames, fps_now))
            probe_buffer.clear()
            counter = c
            return c

        enhancer: Optional[AdaptiveAdverseEnhancer] = None
        if self.cfg.adaptive_enhancement:
            ecfg = AdverseEnhancementConfig(
                enabled=True,
                low_light_luma_threshold=self.cfg.enhancer_cfg.low_light_luma_threshold,
                clahe_clip_limit=self.cfg.enhancer_cfg.clahe_clip_limit,
                clahe_tile_grid=self.cfg.enhancer_cfg.clahe_tile_grid,
                gamma_dark=self.cfg.enhancer_cfg.gamma_dark,
                enable_haze_gate=self.cfg.enhancer_cfg.enable_haze_gate,
                haze_std_threshold=self.cfg.enhancer_cfg.haze_std_threshold,
                haze_luma_max=self.cfg.enhancer_cfg.haze_luma_max,
            )
            enhancer = AdaptiveAdverseEnhancer(ecfg)

        try:
            for fidx, frame in frame_iter:
                frames_processed += 1
                work_frame = frame
                if enhancer is not None:
                    work_frame, _, _ = enhancer.process_frame(work_frame)
                if self.cfg.mask_ignored_on_input and self.cfg.ignored_regions_px:
                    work_frame = work_frame.copy()
                    for ix, iy, iw, ih in self.cfg.ignored_regions_px:
                        p1 = (max(0, int(round(ix))), max(0, int(round(iy))))
                        p2 = (min(meta.width - 1, int(round(ix + iw))), min(meta.height - 1, int(round(iy + ih))))
                        if p2[0] > p1[0] and p2[1] > p1[1]:
                            cv2.rectangle(work_frame, p1, p2, (114, 114, 114), -1)

                results = model.track(
                    source=work_frame,
                    persist=True,
                    tracker=tracker_yaml,
                    conf=self.cfg.conf_threshold,
                    iou=self.cfg.iou_threshold,
                    imgsz=self.cfg.imgsz,
                    device=self.device,
                    verbose=False,
                )

                frame_dets: List[Dict[str, Any]] = []
                boxes_xyxy: List[Tuple[float, float, float, float]] = []

                if results and len(results) > 0 and results[0].boxes is not None and len(results[0].boxes) > 0:
                    b = results[0].boxes
                    xyxy = b.xyxy.cpu().numpy()
                    confs = b.conf.cpu().numpy()
                    clss = b.cls.cpu().numpy().astype(int)
                    ids = b.id.cpu().numpy().astype(int) if b.id is not None else None

                    for i in range(len(xyxy)):
                        x1, y1, x2, y2 = [float(v) for v in xyxy[i]]
                        cx = 0.5 * (x1 + x2)
                        cy = 0.5 * (y1 + y2)
                        if not perspective.is_in_roi(cx, cy):
                            continue
                        tid = int(ids[i]) if ids is not None else -(i + 1)
                        cls_name = self.class_names.get(int(clss[i]), "others")
                        zone = perspective.record_detection(cx, cy, x2 - x1, y2 - y1)
                        boxes_xyxy.append((x1, y1, x2, y2))
                        if tid >= 0:
                            frame_dets.append({
                                "track_id": tid,
                                "cls_name": cls_name,
                                "conf": float(confs[i]),
                                "bbox": [x1, y1, x2, y2],
                                "cx": cx,
                                "cy": cy,
                                "zone": zone,
                            })

                total_raw_detections += len(frame_dets)
                if len(frame_dets) == 0:
                    empty_detection_frames += 1

                occupancy = perspective.compute_frame_occupancy(boxes_xyxy)

                if counter is None:
                    probe_buffer.append((fidx, work_frame.copy() if writer is not None else None, frame_dets, occupancy))
                    if len(probe_buffer) >= probe_limit:
                        _finalize_auto_counter()
                else:
                    new_evs = counter.update(fidx, frame_dets, frame_occupancy=occupancy)
                    if new_evs:
                        flash_frames = 5
                    elif flash_frames > 0:
                        flash_frames -= 1

                    elapsed_so_far = max(1e-6, time.perf_counter() - t_start)
                    cur_fps = frames_processed / elapsed_so_far

                    if writer is not None:
                        annotated = self._draw_annotations(work_frame, frame_dets, counter, perspective, flash_frames, cur_fps)
                        writer.write(annotated)

                if frames_processed % 50 == 0:
                    cpu_samples.append(psutil.cpu_percent(interval=None))
                if progress_cb and (frames_processed % 10 == 0 or frames_processed == meta.total_frames):
                    progress_cb(frames_processed, meta.total_frames)

            # Flush short video if fewer frames than probe_limit
            if counter is None:
                _finalize_auto_counter()
        finally:
            if writer is not None:
                writer.release()

        elapsed_total = time.perf_counter() - t_start
        avg_fps = frames_processed / max(1e-6, elapsed_total)
        peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0
        ram_rss_mb = round(proc.memory_info().rss / (1024 ** 2), 2)

        assert counter is not None
        counting_summary = counter.get_summary()
        counting_summary["orientation_analysis"] = orientation_analysis

        # Export CSVs and master JSON from this exact job
        intervals_csv, events_csv = counter.export_csvs(output_dir)
        result_doc: Dict[str, Any] = {
            "status": "completed",
            "completed_at": datetime.now().isoformat(),
            "evaluation_type": self.cfg.evaluation_type,
            "model": {
                "model_id": self.cfg.model_id,
                "checkpoint_path": _safe_rel(self._resolve_checkpoint()),
                "classes": self.class_names,
                "tracker": self.cfg.tracker_name,
                "conf_threshold": self.cfg.conf_threshold,
                "iou_threshold": self.cfg.iou_threshold,
                "imgsz": self.cfg.imgsz,
                "adaptive_enhancement": bool(self.cfg.adaptive_enhancement),
            },
            "video_metadata": {
                "source_path": meta.source_path,
                "source_type": meta.source_type,
                "width": meta.width,
                "height": meta.height,
                "fps": meta.fps,
                "frames_processed": frames_processed,
                "duration_sec": round(frames_processed / meta.fps, 3) if meta.fps > 0 else 0.0,
                "source_codec": meta.codec,
                "skip_first_frame": meta.skip_first_frame,
            },
            "counting_summary": counting_summary,
            "perspective_analysis": perspective.get_summary(),
            "intervals": counter.get_interval_records(),
            "crossing_events": [ev.to_dict() for ev in counter.events],
            "diagnostics": {
                "total_tracked_detections": total_raw_detections,
                "empty_detection_frames": empty_detection_frames,
                "empty_detection_frame_ratio": round(empty_detection_frames / max(1, frames_processed), 4),
            },
            "performance": {
                "device": self.device,
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                "elapsed_seconds": round(elapsed_total, 3),
                "processing_fps": round(avg_fps, 2),
                "ms_per_frame": round(1000.0 / max(1e-6, avg_fps), 2),
                "peak_vram_mb": peak_vram_mb,
                "process_ram_mb": ram_rss_mb,
                "mean_cpu_percent": round(float(np.mean(cpu_samples)), 1) if cpu_samples else round(psutil.cpu_percent(interval=None), 1),
                "adaptive_enhancement_stats": enhancer.get_stats() if enhancer is not None else {"enabled": False},
            },
            "artifacts": {
                "annotated_video": (
                    _safe_rel(annotated_video_path)
                    if (annotated_video_path is not None and annotated_video_path.exists())
                    else None
                ),
                "annotated_video_codec": used_codec,
                "intervals_csv": _safe_rel(intervals_csv),
                "crossing_events_csv": _safe_rel(events_csv),
            },
        }

        result_json = output_dir / "analysis_result.json"
        result_json.write_text(json.dumps(result_doc, indent=2), encoding="utf-8")
        result_doc["artifacts"]["analysis_json"] = _safe_rel(result_json)
        self.logger.info(
            "Analyzed %s (%d frames, %.1f FPS, peak VRAM=%.1f MB) -> crossed=%d, unique_ids=%d",
            Path(meta.source_path).name, frames_processed, avg_fps, peak_vram_mb,
            len(counter.events), len(counter._all_unique_ids),
        )
        return result_doc

    def analyze_video(
        self,
        video_path: str | Path,
        output_dir: str | Path,
        annotated_video_path: Optional[str | Path] = None,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, Any]:
        meta = validate_video_file(video_path, skip_first_frame=self.cfg.skip_first_frame)
        out_dir = Path(output_dir)
        ann_path = Path(annotated_video_path) if annotated_video_path else (out_dir / f"{Path(video_path).stem}_annotated.mp4")
        stream = iter_video_frames(video_path, skip_first_frame=meta.skip_first_frame, max_frames=self.cfg.max_frames)
        return self._run_frame_stream(meta, stream, out_dir, ann_path if self.cfg.save_annotated_video else None, progress_cb)

    def analyze_image_sequence(
        self,
        seq_dir: str | Path,
        output_dir: str | Path,
        fps: float = 25.0,
        annotated_video_path: Optional[str | Path] = None,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, Any]:
        meta, imgs = validate_image_sequence(seq_dir, fps=fps)
        selected = imgs[: self.cfg.max_frames] if self.cfg.max_frames else imgs
        out_dir = Path(output_dir)
        ann_path = Path(annotated_video_path) if annotated_video_path else (out_dir / f"{Path(seq_dir).name}_annotated.mp4")

        def _seq_iter():
            for idx, p in enumerate(selected, start=1):
                frm = cv2.imread(str(p))
                if frm is not None:
                    yield idx, frm

        return self._run_frame_stream(meta, _seq_iter(), out_dir, ann_path if self.cfg.save_annotated_video else None, progress_cb)
