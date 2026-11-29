"""
Oblique Perspective Analysis, Camera ROI Regions, Depth Zones, and Optional Calibration.

Explicitly enforces honest geometry:
  - Position-dependent vehicle size & visibility analysis across `far`, `mid`, `near` depth bands.
  - Configurable ROI inclusion polygons & UA-DETRAC `<ignored_region>` exclusion masks.
  - Homography transformation is ONLY enabled when valid >=4 non-collinear calibration correspondences
    are explicitly supplied; otherwise `homography_calibrated=False` and no physical speed/distance
    is claimed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class PerspectiveZoneConfig:
    far: Tuple[float, float] = (0.0, 0.35)
    mid: Tuple[float, float] = (0.35, 0.68)
    near: Tuple[float, float] = (0.68, 1.0)


@dataclass
class PerspectiveAnalyzer:
    frame_width: int
    frame_height: int
    zones: PerspectiveZoneConfig = field(default_factory=PerspectiveZoneConfig)
    roi_polygon_norm: List[Tuple[float, float]] = field(default_factory=list)
    ignored_regions_px: List[Tuple[float, float, float, float]] = field(default_factory=list)
    homography_matrix: Optional[np.ndarray] = None
    homography_calibrated: bool = False
    limitations_note: str = (
        "No camera homography calibration provided; perspective metrics are measured in "
        "image-plane pixel/normalized coordinates. Real-world speed (km/h) is not estimated."
    )

    def __post_init__(self) -> None:
        self._roi_poly_px: Optional[np.ndarray] = None
        if len(self.roi_polygon_norm) >= 3:
            pts = [
                [int(round(x * self.frame_width)), int(round(y * self.frame_height))]
                for x, y in self.roi_polygon_norm
            ]
            self._roi_poly_px = np.array(pts, dtype=np.int32)

        # Compute effective active image area (excluding ignored regions / restricted to ROI)
        total_area = float(self.frame_width * self.frame_height)
        if self._roi_poly_px is not None:
            roi_area = float(cv2.contourArea(self._roi_poly_px))
            base_area = max(total_area * 0.1, roi_area)
        else:
            base_area = total_area
        ignored_area = sum(max(0.0, iw) * max(0.0, ih) for (_, _, iw, ih) in self.ignored_regions_px)
        self.active_area_px = max(total_area * 0.25, base_area - ignored_area)

        # Cumulative per-zone size statistics across video
        self._zone_areas: Dict[str, List[float]] = {"far": [], "mid": [], "near": []}
        self._zone_heights: Dict[str, List[float]] = {"far": [], "mid": [], "near": []}
        self._zone_detections: Dict[str, int] = {"far": 0, "mid": 0, "near": 0}

    def configure_homography(
        self,
        image_points: List[Tuple[float, float]],
        world_points: List[Tuple[float, float]],
    ) -> bool:
        """
        Enables projective homography ONLY when >=4 valid non-collinear point pairs are supplied.
        Returns True if a valid well-conditioned homography matrix was computed.
        """
        if len(image_points) < 4 or len(image_points) != len(world_points):
            raise ValueError("Homography calibration requires >= 4 matching (image, world) point pairs.")
        src = np.asarray(image_points, dtype=np.float32)
        dst = np.asarray(world_points, dtype=np.float32)
        H, status = cv2.findHomography(src, dst, method=0)
        if H is None or not np.isfinite(H).all() or abs(float(np.linalg.det(H))) < 1e-8:
            raise ValueError("Supplied calibration points are degenerate/collinear; cannot compute valid homography.")
        self.homography_matrix = H
        self.homography_calibrated = True
        self.limitations_note = "Homography matrix calibrated from explicit point correspondences."
        return True

    def project_to_ground(self, cx: float, cy: float) -> Optional[Tuple[float, float]]:
        if not self.homography_calibrated or self.homography_matrix is None:
            return None
        pt = np.array([[[cx, cy]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, self.homography_matrix)
        return float(out[0, 0, 0]), float(out[0, 0, 1])

    def is_in_ignored_region(self, cx: float, cy: float) -> bool:
        for ix, iy, iw, ih in self.ignored_regions_px:
            if ix <= cx <= ix + iw and iy <= cy <= iy + ih:
                return True
        return False

    def is_in_roi(self, cx: float, cy: float) -> bool:
        if self.is_in_ignored_region(cx, cy):
            return False
        if self._roi_poly_px is None:
            return True
        return cv2.pointPolygonTest(self._roi_poly_px, (float(cx), float(cy)), False) >= 0

    def classify_zone(self, cy: float) -> str:
        y_norm = max(0.0, min(1.0, float(cy) / max(1, self.frame_height)))
        if y_norm < self.zones.far[1]:
            return "far"
        if y_norm < self.zones.mid[1]:
            return "mid"
        return "near"

    def record_detection(self, cx: float, cy: float, width: float, height: float) -> str:
        zone = self.classify_zone(cy)
        area = max(0.0, float(width)) * max(0.0, float(height))
        self._zone_areas[zone].append(area)
        self._zone_heights[zone].append(max(0.0, float(height)))
        self._zone_detections[zone] += 1
        return zone

    def compute_frame_occupancy(self, boxes_xyxy: List[Tuple[float, float, float, float]]) -> float:
        """Measurable fraction of active ROI area covered by detected bounding boxes (clamped to [0,1])."""
        if not boxes_xyxy:
            return 0.0
        total_box_area = sum(max(0.0, x2 - x1) * max(0.0, y2 - y1) for (x1, y1, x2, y2) in boxes_xyxy)
        return float(min(1.0, total_box_area / self.active_area_px))

    def get_summary(self) -> Dict[str, Any]:
        near_med_area = float(np.median(self._zone_areas["near"])) if self._zone_areas["near"] else None
        zone_stats: Dict[str, Any] = {}
        for z in ("far", "mid", "near"):
            areas = self._zone_areas[z]
            heights = self._zone_heights[z]
            med_a = float(np.median(areas)) if areas else 0.0
            mean_a = float(np.mean(areas)) if areas else 0.0
            med_h = float(np.median(heights)) if heights else 0.0
            rel_scale = round(med_a / near_med_area, 3) if (near_med_area and near_med_area > 0 and areas) else None
            zone_stats[z] = {
                "y_norm_range": list(getattr(self.zones, z)),
                "detection_instances": self._zone_detections[z],
                "mean_bbox_area_px2": round(mean_a, 1),
                "median_bbox_area_px2": round(med_a, 1),
                "median_bbox_height_px": round(med_h, 1),
                "relative_area_scale_vs_near": rel_scale,
            }
        return {
            "frame_resolution": [self.frame_width, self.frame_height],
            "active_area_px2": round(self.active_area_px, 1),
            "roi_polygon_configured": self._roi_poly_px is not None,
            "ignored_regions_count": len(self.ignored_regions_px),
            "homography_calibrated": self.homography_calibrated,
            "physical_speed_estimated": False,
            "limitations_note": self.limitations_note,
            "zones": zone_stats,
        }

    def draw_zones(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        y_far_mid = int(round(self.zones.far[1] * h))
        y_mid_near = int(round(self.zones.mid[1] * h))

        for y_line, lbl_above, lbl_below in [
            (y_far_mid, "FAR ZONE", None),
            (y_mid_near, "MID ZONE", "NEAR ZONE"),
        ]:
            # Subtle dashed horizontal perspective band marker
            for x in range(0, w, 24):
                cv2.line(frame, (x, y_line), (min(w - 1, x + 12), y_line), (180, 180, 180), 1, cv2.LINE_AA)
            cv2.putText(frame, lbl_above, (10, max(18, y_line - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
            if lbl_below:
                cv2.putText(frame, lbl_below, (10, min(h - 10, y_line + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)

        if self._roi_poly_px is not None:
            cv2.polylines(frame, [self._roi_poly_px], isClosed=True, color=(255, 200, 0), thickness=2)
        return frame
