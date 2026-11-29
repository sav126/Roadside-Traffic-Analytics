"""
Video Ingestion, Validation, Image-Sequence Reading, and Annotated MP4 Writing Utilities.

Strictly read-only on `datasets/raw/`. Supports `.mp4` and `.avi`, UCSD corrupted Frame-1
skipping (`start_frame = 2`), and safe error reporting for unsupported or corrupted inputs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi"}


class VideoValidationError(ValueError):
    """Raised when an input video is missing, unsupported, empty, or corrupted."""


@dataclass
class VideoMetadata:
    source_path: str
    source_type: str  # "video_file" | "image_sequence"
    width: int
    height: int
    fps: float
    total_frames: int
    duration_sec: float
    codec: str
    skip_first_frame: bool = False


def is_ucsd_highway_clip(path: Path) -> bool:
    name = path.name.lower()
    return path.suffix.lower() == ".avi" and ("cctv052x" in name)


def validate_video_file(video_path: str | Path, skip_first_frame: Optional[bool] = None) -> VideoMetadata:
    p = Path(video_path)
    if not p.exists() or not p.is_file():
        raise VideoValidationError(f"Video file does not exist: {p}")
    if p.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise VideoValidationError(
            f"Unsupported video format '{p.suffix}'. Supported formats: {sorted(SUPPORTED_VIDEO_EXTENSIONS)}"
        )
    if p.stat().st_size == 0:
        raise VideoValidationError(f"Video file is empty (0 bytes): {p.name}")

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        cap.release()
        raise VideoValidationError(f"OpenCV failed to open video file (corrupted or unsupported codec): {p.name}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00")

    auto_skip = is_ucsd_highway_clip(p) if skip_first_frame is None else bool(skip_first_frame)

    ok1, f1 = cap.read()
    if auto_skip:
        ok2, f2 = cap.read()
        readable = ok2 and f2 is not None and f2.size > 0
        if width <= 0 and readable:
            height, width = f2.shape[:2]
    else:
        readable = ok1 and f1 is not None and f1.size > 0
        if width <= 0 and readable:
            height, width = f1.shape[:2]
    cap.release()

    if not readable or width <= 0 or height <= 0:
        raise VideoValidationError(f"Video stream contains no decodable frames: {p.name}")

    if fps <= 0.0 or fps > 240.0:
        fps = 25.0  # Safe fallback when container omits FPS metadata
    effective_frames = max(1, total_frames - (1 if auto_skip else 0)) if total_frames > 0 else 0
    duration_sec = round(effective_frames / fps, 3) if effective_frames > 0 else 0.0

    return VideoMetadata(
        source_path=str(p),
        source_type="video_file",
        width=width,
        height=height,
        fps=round(fps, 3),
        total_frames=effective_frames,
        duration_sec=duration_sec,
        codec=codec or "UNKNOWN",
        skip_first_frame=auto_skip,
    )


def iter_video_frames(
    video_path: str | Path,
    skip_first_frame: bool = False,
    max_frames: Optional[int] = None,
) -> Iterator[Tuple[int, np.ndarray]]:
    """Sequentially yields `(1-based effective frame index, BGR frame)` without bulk RAM loading."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise VideoValidationError(f"Cannot open video for reading: {video_path}")
    try:
        if skip_first_frame:
            cap.read()  # Discard corrupted Frame 1
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            idx += 1
            yield idx, frame
            if max_frames is not None and idx >= max_frames:
                break
    finally:
        cap.release()


def validate_image_sequence(seq_dir: str | Path, fps: float = 25.0) -> Tuple[VideoMetadata, List[Path]]:
    d = Path(seq_dir)
    if not d.exists() or not d.is_dir():
        raise VideoValidationError(f"Image sequence directory does not exist: {d}")
    imgs = sorted(f for f in d.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not imgs:
        raise VideoValidationError(f"No image frames found in sequence directory: {d}")
    sample = cv2.imread(str(imgs[0]))
    if sample is None:
        raise VideoValidationError(f"Failed to decode first frame of sequence: {imgs[0]}")
    h, w = sample.shape[:2]
    meta = VideoMetadata(
        source_path=str(d),
        source_type="image_sequence",
        width=w,
        height=h,
        fps=fps,
        total_frames=len(imgs),
        duration_sec=round(len(imgs) / fps, 3),
        codec="JPEG_SEQ",
        skip_first_frame=False,
    )
    return meta, imgs


def create_video_writer(
    output_path: str | Path,
    width: int,
    height: int,
    fps: float,
    preferred_codecs: Optional[List[str]] = None,
    logger: Optional[logging.Logger] = None,
) -> Tuple[cv2.VideoWriter, str]:
    """Opens an OpenCV VideoWriter trying browser-friendly codecs first with safe fallback."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    codecs = preferred_codecs or ["H264", "mp4v"]
    for c in codecs:
        fourcc = cv2.VideoWriter_fourcc(*c)
        writer = cv2.VideoWriter(str(out), fourcc, float(fps), (int(width), int(height)))
        if writer.isOpened():
            if logger:
                logger.info("Opened annotated video writer (%s) -> %s", c, out)
            return writer, c
        writer.release()
    raise RuntimeError(f"Failed to open VideoWriter for {out} with codecs {codecs}")


def export_sequence_to_mp4(
    seq_dir: str | Path,
    out_mp4: str | Path,
    fps: float = 25.0,
    max_frames: Optional[int] = None,
    ignored_regions: Optional[List[Tuple[float, float, float, float]]] = None,
) -> VideoMetadata:
    """Builds a clean real MP4 clip from a raw UA-DETRAC image sequence without modifying raw files."""
    meta, imgs = validate_image_sequence(seq_dir, fps=fps)
    selected = imgs[:max_frames] if max_frames else imgs
    writer, codec = create_video_writer(out_mp4, meta.width, meta.height, fps, preferred_codecs=["mp4v"])
    try:
        for img_p in selected:
            frame = cv2.imread(str(img_p))
            if frame is None:
                continue
            if ignored_regions:
                for ix, iy, iw, ih in ignored_regions:
                    p1 = (max(0, int(round(ix))), max(0, int(round(iy))))
                    p2 = (min(meta.width - 1, int(round(ix + iw))), min(meta.height - 1, int(round(iy + ih))))
                    if p2[0] > p1[0] and p2[1] > p1[1]:
                        cv2.rectangle(frame, p1, p2, (114, 114, 114), -1)
            writer.write(frame)
    finally:
        writer.release()
    return validate_video_file(out_mp4, skip_first_frame=False)
