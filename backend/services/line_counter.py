"""
Configurable Full-Frame Virtual-Line Vehicle Counter, Orientation Detector & Interval Volume Estimator.

Features:
  - Full-span counting line across complete usable video frame (`0.0` to `1.0`), configurable.
  - Supports both horizontal lines (vertical traffic: down/up) and vertical lines
    (horizontal traffic: right/left), plus automatic predominant-motion orientation detection
    from persistent tracking trajectories (never inferred from frame aspect ratio alone).
  - Edge-of-frame crossing support using centroid + bounding-box segment overlap while
    strictly respecting configured ROI polygons and ignored regions.
  - Hysteresis dead-band (`±line_hysteresis_px`) & persistent `counted_track_ids` preventing
    repeated counts from bounding-box jitter or temporary occlusion.
  - Structured CSV/JSON interval volume records & crossing event logs.
  - Zero uncalibrated physical speed estimates.
"""

from __future__ import annotations

import csv
import math
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

import numpy as np

VALID_CLASSES = ("car", "van", "bus", "others")


@dataclass
class VirtualLineConfig:
    x1_ratio: float = 0.0
    y1_ratio: float = 0.60
    x2_ratio: float = 1.0
    y2_ratio: float = 0.60
    orientation: str = "horizontal"  # "horizontal" (for vertical traffic) | "vertical" (for horizontal traffic)
    direction_pos_label: str = "down"
    direction_neg_label: str = "up"
    hysteresis_px: float = 6.0
    single_count_per_track: bool = True
    min_track_hits: int = 2
    max_track_age_frames: int = 45

    @classmethod
    def from_orientation(
        cls,
        orientation: str,
        position_ratio: float = 0.55,
        hysteresis_px: float = 6.0,
        min_track_hits: int = 2,
        single_count_per_track: bool = True,
        max_track_age_frames: int = 45,
    ) -> "VirtualLineConfig":
        pos = max(0.05, min(0.95, float(position_ratio)))
        ori = orientation.lower().strip()
        if ori == "vertical":
            # Bottom-to-top vertical line spanning full height [0..1]:
            # Left-to-right movement crosses from negative (-1) to positive (+1) side -> "right".
            return cls(
                x1_ratio=pos,
                y1_ratio=1.0,
                x2_ratio=pos,
                y2_ratio=0.0,
                orientation="vertical",
                direction_pos_label="right",
                direction_neg_label="left",
                hysteresis_px=hysteresis_px,
                single_count_per_track=single_count_per_track,
                min_track_hits=min_track_hits,
                max_track_age_frames=max_track_age_frames,
            )
        # Default: full-width horizontal line spanning [0..1]
        return cls(
            x1_ratio=0.0,
            y1_ratio=pos,
            x2_ratio=1.0,
            y2_ratio=pos,
            orientation="horizontal",
            direction_pos_label="down",
            direction_neg_label="up",
            hysteresis_px=hysteresis_px,
            single_count_per_track=single_count_per_track,
            min_track_hits=min_track_hits,
            max_track_age_frames=max_track_age_frames,
        )


def detect_dominant_traffic_orientation(
    frame_detections_seq: List[List[Dict[str, Any]]],
    min_step_px: float = 2.5,
    min_total_motion_px: float = 30.0,
    dominance_threshold: float = 0.62,
) -> Dict[str, Any]:
    """
    Determines predominant vehicle movement direction purely from observed tracking trajectories.
    Never uses video width/height aspect ratio.

    Returns:
      - `dominant_motion`: "horizontal" | "vertical" | "uncertain"
      - `recommended_line_orientation`: "vertical" (perpendicular to horizontal motion) | "horizontal"
      - `confidence`: float in [0.5, 1.0] (or 0.0 if no motion)
      - `uncertain`: bool (True when motion is insufficient or diagonal/mixed -> user may override manually)
    """
    prev_pos: Dict[int, Tuple[float, float]] = {}
    sum_dx = 0.0
    sum_dy = 0.0
    moving_samples = 0

    for dets in frame_detections_seq:
        for d in dets:
            tid = int(d["track_id"])
            if "cx" in d and "cy" in d:
                cx, cy = float(d["cx"]), float(d["cy"])
            else:
                x1, y1, x2, y2 = [float(v) for v in d["bbox"]]
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            if tid in prev_pos:
                px, py = prev_pos[tid]
                dx = abs(cx - px)
                dy = abs(cy - py)
                if math.hypot(dx, dy) >= min_step_px:
                    sum_dx += dx
                    sum_dy += dy
                    moving_samples += 1
            prev_pos[tid] = (cx, cy)

    total_motion = sum_dx + sum_dy
    if total_motion < min_total_motion_px or moving_samples < 3:
        return {
            "dominant_motion": "uncertain",
            "recommended_line_orientation": "horizontal",
            "confidence": 0.0,
            "uncertain": True,
            "moving_samples": moving_samples,
            "total_dx_px": round(sum_dx, 1),
            "total_dy_px": round(sum_dy, 1),
            "note": "Not enough clear directional motion was detected automatically. Using a horizontal line by default; choose Horizontal or Vertical manually if needed.",
        }

    dominance = max(sum_dx, sum_dy) / total_motion
    if dominance < dominance_threshold:
        return {
            "dominant_motion": "uncertain",
            "recommended_line_orientation": "horizontal",
            "confidence": round(dominance, 3),
            "uncertain": True,
            "moving_samples": moving_samples,
            "total_dx_px": round(sum_dx, 1),
            "total_dy_px": round(sum_dy, 1),
            "note": "Traffic moves diagonally or in mixed directions. Using a horizontal line by default; select an explicit orientation manually for best results.",
        }

    if sum_dx > sum_dy:
        return {
            "dominant_motion": "horizontal",
            "recommended_line_orientation": "vertical",
            "confidence": round(dominance, 3),
            "uncertain": False,
            "moving_samples": moving_samples,
            "total_dx_px": round(sum_dx, 1),
            "total_dy_px": round(sum_dy, 1),
            "note": "Predominant horizontal traffic detected; placed a full-height vertical counting line.",
        }

    return {
        "dominant_motion": "vertical",
        "recommended_line_orientation": "horizontal",
        "confidence": round(dominance, 3),
        "uncertain": False,
        "moving_samples": moving_samples,
        "total_dx_px": round(sum_dx, 1),
        "total_dy_px": round(sum_dy, 1),
        "note": "Predominant vertical traffic detected; placed a full-width horizontal counting line.",
    }


@dataclass
class CrossingEvent:
    event_id: int
    frame_idx: int
    timestamp_sec: float
    track_id: int
    vehicle_class: str
    direction: str
    cx: float
    cy: float
    confidence: float
    perspective_zone: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "frame_idx": self.frame_idx,
            "timestamp_sec": round(self.timestamp_sec, 3),
            "track_id": self.track_id,
            "vehicle_class": self.vehicle_class,
            "direction": self.direction,
            "cx": round(self.cx, 1),
            "cy": round(self.cy, 1),
            "confidence": round(self.confidence, 4),
            "perspective_zone": self.perspective_zone,
        }


@dataclass
class _TrackState:
    track_id: int
    first_frame: int
    last_frame: int
    hits: int = 0
    last_stable_side: int = 0
    last_cx: float = 0.0
    last_cy: float = 0.0
    class_history: Deque[str] = field(default_factory=lambda: deque(maxlen=10))
    trail: Deque[Tuple[int, int]] = field(default_factory=lambda: deque(maxlen=15))

    def stable_class(self) -> str:
        if not self.class_history:
            return "car"
        return Counter(self.class_history).most_common(1)[0][0]


class VirtualLineCounter:
    """Tracks vehicles across a configurable 2D virtual counting line and aggregates interval volume."""

    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        fps: float,
        line_cfg: Optional[VirtualLineConfig] = None,
        interval_seconds: float = 2.0,
        trail_length: int = 15,
    ) -> None:
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.fps = float(fps) if fps > 0 else 25.0
        self.cfg = line_cfg or VirtualLineConfig()
        self.interval_seconds = float(interval_seconds)
        self.frames_per_interval = max(1, int(round(self.fps * self.interval_seconds)))
        self.trail_length = int(trail_length)

        self.p1 = (self.cfg.x1_ratio * self.frame_width, self.cfg.y1_ratio * self.frame_height)
        self.p2 = (self.cfg.x2_ratio * self.frame_width, self.cfg.y2_ratio * self.frame_height)
        self._dx = self.p2[0] - self.p1[0]
        self._dy = self.p2[1] - self.p1[1]
        self._len = math.hypot(self._dx, self._dy)
        if self._len < 1.0:
            raise ValueError("Virtual counting line length must be >= 1 pixel.")

        self._tracks: Dict[int, _TrackState] = {}
        self._all_unique_ids: Set[int] = set()
        self._counted_track_ids: Set[int] = set()
        self._counted_track_dirs: Set[Tuple[int, str]] = set()
        self.events: List[CrossingEvent] = []
        self.class_counts: Counter[str] = Counter({c: 0 for c in VALID_CLASSES})
        self.direction_counts: Counter[str] = Counter({
            self.cfg.direction_pos_label: 0,
            self.cfg.direction_neg_label: 0,
        })

        self._intervals: Dict[int, Dict[str, Any]] = {}
        self._total_frames_processed = 0

    def _signed_distance_and_proj(self, x: float, y: float) -> Tuple[float, float]:
        cross = self._dx * (y - self.p1[1]) - self._dy * (x - self.p1[0])
        signed_dist = cross / self._len
        t = ((x - self.p1[0]) * self._dx + (y - self.p1[1]) * self._dy) / (self._len ** 2)
        return signed_dist, t

    def _overlaps_line_segment(self, proj_t: float, bbox: Optional[List[float]]) -> bool:
        """Checks centroid projection or bbox corner projection overlap with [0.0, 1.0] segment (edge-safe)."""
        if -0.02 <= proj_t <= 1.02:
            return True
        if bbox and len(bbox) == 4:
            x1, y1, x2, y2 = [float(v) for v in bbox]
            corners = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]
            ts = [self._signed_distance_and_proj(cx, cy)[1] for cx, cy in corners]
            return max(ts) >= 0.0 and min(ts) <= 1.0
        return False

    def _ensure_interval(self, bin_idx: int) -> Dict[str, Any]:
        if bin_idx not in self._intervals:
            start_s = bin_idx * self.interval_seconds
            self._intervals[bin_idx] = {
                "interval_idx": bin_idx,
                "start_sec": round(start_s, 3),
                "end_sec": round(start_s + self.interval_seconds, 3),
                "total_crossings": 0,
                "car": 0,
                "van": 0,
                "bus": 0,
                "others": 0,
                "dir_pos": 0,
                "dir_neg": 0,
                "frame_count": 0,
                "active_vehicles_sum": 0.0,
                "occupancy_sum": 0.0,
                "zone_far_sum": 0.0,
                "zone_mid_sum": 0.0,
                "zone_near_sum": 0.0,
            }
        return self._intervals[bin_idx]

    def update(
        self,
        frame_idx: int,
        detections: List[Dict[str, Any]],
        frame_occupancy: float = 0.0,
    ) -> List[CrossingEvent]:
        self._total_frames_processed += 1
        bin_idx = (max(1, frame_idx) - 1) // self.frames_per_interval
        bucket = self._ensure_interval(bin_idx)
        bucket["frame_count"] += 1
        bucket["active_vehicles_sum"] += float(len(detections))
        bucket["occupancy_sum"] += float(frame_occupancy)

        new_events: List[CrossingEvent] = []
        timestamp_sec = (frame_idx - 1) / self.fps

        for det in detections:
            tid = int(det["track_id"])
            cls_name = det["cls_name"] if det["cls_name"] in VALID_CLASSES else "others"
            conf = float(det.get("conf", 0.0))
            cx = float(det["cx"])
            cy = float(det["cy"])
            zone = det.get("zone", "mid")
            bbox = det.get("bbox")

            if zone == "far":
                bucket["zone_far_sum"] += 1.0
            elif zone == "near":
                bucket["zone_near_sum"] += 1.0
            else:
                bucket["zone_mid_sum"] += 1.0

            self._all_unique_ids.add(tid)

            st = self._tracks.get(tid)
            if st is None:
                st = _TrackState(
                    track_id=tid,
                    first_frame=frame_idx,
                    last_frame=frame_idx,
                    trail=deque(maxlen=self.trail_length),
                )
                self._tracks[tid] = st

            st.last_frame = frame_idx
            st.hits += 1
            st.class_history.append(cls_name)
            st.trail.append((int(round(cx)), int(round(cy))))

            dist, proj_t = self._signed_distance_and_proj(cx, cy)
            hyst = self.cfg.hysteresis_px

            cur_side = 0
            if dist >= hyst:
                cur_side = 1
            elif dist <= -hyst:
                cur_side = -1

            if cur_side != 0:
                if st.last_stable_side != 0 and cur_side != st.last_stable_side:
                    if self._overlaps_line_segment(proj_t, bbox) and st.hits >= self.cfg.min_track_hits:
                        direction = (
                            self.cfg.direction_pos_label if (st.last_stable_side == -1 and cur_side == 1)
                            else self.cfg.direction_neg_label
                        )
                        already_counted = (
                            (tid in self._counted_track_ids)
                            if self.cfg.single_count_per_track
                            else ((tid, direction) in self._counted_track_dirs)
                        )
                        if not already_counted:
                            self._counted_track_ids.add(tid)
                            self._counted_track_dirs.add((tid, direction))
                            voted_cls = st.stable_class()
                            ev = CrossingEvent(
                                event_id=len(self.events) + 1,
                                frame_idx=frame_idx,
                                timestamp_sec=timestamp_sec,
                                track_id=tid,
                                vehicle_class=voted_cls,
                                direction=direction,
                                cx=cx,
                                cy=cy,
                                confidence=conf,
                                perspective_zone=zone,
                            )
                            self.events.append(ev)
                            new_events.append(ev)
                            self.class_counts[voted_cls] += 1
                            self.direction_counts[direction] += 1

                            bucket["total_crossings"] += 1
                            bucket[voted_cls] += 1
                            if direction == self.cfg.direction_pos_label:
                                bucket["dir_pos"] += 1
                            else:
                                bucket["dir_neg"] += 1
                st.last_stable_side = cur_side

            st.last_cx = cx
            st.last_cy = cy

        stale_ids = [
            tid for tid, st in self._tracks.items()
            if (frame_idx - st.last_frame) > self.cfg.max_track_age_frames
        ]
        for tid in stale_ids:
            del self._tracks[tid]

        return new_events

    def get_track_trail(self, track_id: int) -> List[Tuple[int, int]]:
        st = self._tracks.get(track_id)
        return list(st.trail) if st is not None else []

    def get_interval_records(self) -> List[Dict[str, Any]]:
        if not self._intervals:
            return []
        max_bin = max(self._intervals.keys())
        records: List[Dict[str, Any]] = []
        scale_to_min = 60.0 / self.interval_seconds

        for bidx in range(max_bin + 1):
            b = self._ensure_interval(bidx)
            fc = max(1, b["frame_count"])
            mean_active = b["active_vehicles_sum"] / fc
            mean_occ = b["occupancy_sum"] / fc
            records.append({
                "interval_idx": bidx,
                "start_sec": b["start_sec"],
                "end_sec": b["end_sec"],
                "frames_in_interval": b["frame_count"],
                "total_crossings": int(b["total_crossings"]),
                "car_crossings": int(b["car"]),
                "van_crossings": int(b["van"]),
                "bus_crossings": int(b["bus"]),
                "others_crossings": int(b["others"]),
                # Keep canonical LSTM feature keys `dir_down_crossings` / `dir_up_crossings`
                # representing positive / negative directional crossings regardless of orientation
                "dir_down_crossings": int(b["dir_pos"]),
                "dir_up_crossings": int(b["dir_neg"]),
                "dir_pos_label": self.cfg.direction_pos_label,
                "dir_neg_label": self.cfg.direction_neg_label,
                "volume_per_min": round(b["total_crossings"] * scale_to_min, 2),
                "mean_active_vehicles": round(mean_active, 4),
                "mean_bbox_occupancy": round(mean_occ, 4),
                "mean_zone_far_vehicles": round(b["zone_far_sum"] / fc, 3),
                "mean_zone_mid_vehicles": round(b["zone_mid_sum"] / fc, 3),
                "mean_zone_near_vehicles": round(b["zone_near_sum"] / fc, 3),
            })
        return records

    def get_summary(self) -> Dict[str, Any]:
        intervals = self.get_interval_records()
        total_sec = self._total_frames_processed / self.fps if self.fps > 0 else 0.0
        vol_per_min = (len(self.events) / total_sec) * 60.0 if total_sec > 0 else 0.0
        return {
            "total_crossings": len(self.events),
            "unique_tracked_vehicles": len(self._all_unique_ids),
            "class_counts": {c: int(self.class_counts.get(c, 0)) for c in VALID_CLASSES},
            "direction_counts": {
                self.cfg.direction_pos_label: int(self.direction_counts.get(self.cfg.direction_pos_label, 0)),
                self.cfg.direction_neg_label: int(self.direction_counts.get(self.cfg.direction_neg_label, 0)),
            },
            "overall_volume_per_min": round(vol_per_min, 2),
            "interval_seconds": self.interval_seconds,
            "num_intervals": len(intervals),
            "mean_active_vehicles_overall": round(
                float(np.mean([r["mean_active_vehicles"] for r in intervals])) if intervals else 0.0, 4
            ),
            "mean_bbox_occupancy_overall": round(
                float(np.mean([r["mean_bbox_occupancy"] for r in intervals])) if intervals else 0.0, 4
            ),
            "line_config": {
                "orientation": self.cfg.orientation,
                "x1_px": round(self.p1[0], 1),
                "y1_px": round(self.p1[1], 1),
                "x2_px": round(self.p2[0], 1),
                "y2_px": round(self.p2[1], 1),
                "x1_ratio": self.cfg.x1_ratio,
                "y1_ratio": self.cfg.y1_ratio,
                "x2_ratio": self.cfg.x2_ratio,
                "y2_ratio": self.cfg.y2_ratio,
                "hysteresis_px": self.cfg.hysteresis_px,
                "single_count_per_track": self.cfg.single_count_per_track,
                "direction_pos_label": self.cfg.direction_pos_label,
                "direction_neg_label": self.cfg.direction_neg_label,
            },
            "physical_speed_kmh": None,
            "speed_limitation_note": "Physical speed is intentionally omitted because no camera calibration homography is available.",
        }

    def export_csvs(self, out_dir: str | Path) -> Tuple[Path, Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        intervals_csv = out / "intervals.csv"
        events_csv = out / "crossing_events.csv"

        intervals = self.get_interval_records()
        if intervals:
            with open(intervals_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(intervals[0].keys()))
                writer.writeheader()
                writer.writerows(intervals)
        else:
            intervals_csv.write_text("interval_idx,start_sec,end_sec,total_crossings\n", encoding="utf-8")

        event_fields = [
            "event_id", "frame_idx", "timestamp_sec", "track_id",
            "vehicle_class", "direction", "cx", "cy", "confidence", "perspective_zone",
        ]
        with open(events_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=event_fields)
            writer.writeheader()
            for ev in self.events:
                writer.writerow(ev.to_dict())

        return intervals_csv, events_csv
