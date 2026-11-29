"""Portable unit tests for full-frame virtual-line counting, edge crossings, and trajectory orientation."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.line_counter import (
    VirtualLineConfig,
    VirtualLineCounter,
    detect_dominant_traffic_orientation,
)


def test_full_frame_horizontal_line_edge_crossings_and_jitter_dedup():
    cfg = VirtualLineConfig.from_orientation("horizontal", position_ratio=0.55)
    assert cfg.x1_ratio == 0.0 and cfg.x2_ratio == 1.0
    counter = VirtualLineCounter(frame_width=960, frame_height=540, fps=25.0, line_cfg=cfg)

    for f in range(1, 13):
        y1 = 260.0 + f * 8.0
        y2 = 340.0 - f * 8.0
        y3 = 270.0 + (f * 9.0 if f < 6 else 45.0 + ((-1) ** f) * 3.0)
        dets = [
            {"track_id": 1, "cls_name": "car", "conf": 0.85, "cx": 5.0, "cy": y1, "bbox": [0.0, y1 - 12, 10.0, y1 + 12]},
            {"track_id": 2, "cls_name": "van", "conf": 0.80, "cx": 955.0, "cy": y2, "bbox": [950.0, y2 - 12, 960.0, y2 + 12]},
            {"track_id": 3, "cls_name": "bus", "conf": 0.90, "cx": 480.0, "cy": y3, "bbox": [460.0, y3 - 15, 500.0, y3 + 15]},
        ]
        counter.update(frame_idx=f, detections=dets)

    summary = counter.get_summary()
    assert summary["total_crossings"] == 3
    assert summary["direction_counts"]["down"] == 2
    assert summary["direction_counts"]["up"] == 1
    assert summary["class_counts"] == {"car": 1, "van": 1, "bus": 1, "others": 0}


def test_vertical_counting_line_bidirectional_and_top_bottom_edges():
    cfg = VirtualLineConfig.from_orientation("vertical", position_ratio=0.50)
    assert {cfg.y1_ratio, cfg.y2_ratio} == {0.0, 1.0}
    assert cfg.direction_pos_label == "right" and cfg.direction_neg_label == "left"

    counter = VirtualLineCounter(frame_width=960, frame_height=540, fps=25.0, line_cfg=cfg)
    for f in range(1, 15):
        x10 = 430.0 + f * 10.0
        x20 = 530.0 - f * 10.0
        dets = [
            {"track_id": 10, "cls_name": "car", "conf": 0.88, "cx": x10, "cy": 6.0, "bbox": [x10 - 15, 0.0, x10 + 15, 12.0]},
            {"track_id": 20, "cls_name": "others", "conf": 0.72, "cx": x20, "cy": 534.0, "bbox": [x20 - 15, 528.0, x20 + 15, 540.0]},
        ]
        counter.update(frame_idx=f, detections=dets)

    summary = counter.get_summary()
    assert summary["total_crossings"] == 2
    assert summary["direction_counts"] == {"right": 1, "left": 1}


def test_trajectory_orientation_detection_horizontal_vertical_and_uncertain():
    horiz_frames: List[List[Dict]] = [
        [{"track_id": 1, "bbox": [100 + f * 12, 200, 140 + f * 12, 230]}]
        for f in range(15)
    ]
    res_h = detect_dominant_traffic_orientation(horiz_frames)
    assert res_h["dominant_motion"] == "horizontal"
    assert res_h["recommended_line_orientation"] == "vertical"
    assert res_h["uncertain"] is False

    vert_frames: List[List[Dict]] = [
        [{"track_id": 1, "bbox": [300, 50 + f * 12, 340, 80 + f * 12]}]
        for f in range(15)
    ]
    res_v = detect_dominant_traffic_orientation(vert_frames)
    assert res_v["dominant_motion"] == "vertical"
    assert res_v["recommended_line_orientation"] == "horizontal"
    assert res_v["uncertain"] is False

    diag_frames: List[List[Dict]] = [
        [{"track_id": 1, "bbox": [100 + f * 8, 100 + f * 8, 140 + f * 8, 130 + f * 8]}]
        for f in range(15)
    ]
    res_d = detect_dominant_traffic_orientation(diag_frames)
    assert res_d["uncertain"] is True
