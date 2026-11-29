"""Portable tests for VideoTrafficLSTM, congestion thresholds, checkpoint integrity, and PEMS config."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "configs" / ".ultralytics"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.congestion import CongestionConfigError, CongestionEstimator, CongestionThresholds
from backend.services.forecaster_pems import PEMSTrafficForecaster
from backend.services.forecaster_video import (
    ForecastConfigurationError,
    VideoForecastCheckpointError,
    VideoTrafficForecaster,
)


def _make_intervals(count: int):
    return [
        {
            "interval_idx": i,
            "start_sec": i * 2.0,
            "end_sec": (i + 1) * 2.0,
            "total_crossings": 2 + (i % 3),
            "car_crossings": 2,
            "van_crossings": 0,
            "bus_crossings": i % 2,
            "others_crossings": 0,
            "mean_active_vehicles": 6.5,
            "mean_bbox_occupancy": 0.09,
            "dir_down_crossings": 1,
            "dir_up_crossings": 1,
        }
        for i in range(count)
    ]


def test_congestion_threshold_rules_and_invalid_config():
    est = CongestionEstimator()
    low = est.classify(volume_per_min=10.0, mean_active_vehicles=2.0, mean_bbox_occupancy=0.02)
    high = est.classify(volume_per_min=80.0, mean_active_vehicles=18.0, mean_bbox_occupancy=0.25)
    assert low["level"] == "Low"
    assert high["level"] == "High"
    assert low["is_trained_classifier"] is False
    assert low["probability_score"] is None

    with pytest.raises(CongestionConfigError):
        CongestionEstimator(thresholds=CongestionThresholds(
            moderate_volume_per_min=80.0,
            high_volume_per_min=20.0,
        ))


def test_video_forecaster_insufficient_history_and_valid_prediction(tmp_path: Path):
    with pytest.raises(VideoForecastCheckpointError):
        VideoTrafficForecaster(checkpoint_path=tmp_path / "missing.pt")

    vfc = VideoTrafficForecaster()
    short_res = vfc.forecast_from_intervals(_make_intervals(4), interval_seconds=2.0)
    assert short_res["forecast_status"] == "insufficient_history"
    assert short_res["forecast_available"] is False
    assert short_res["predictions"] == []

    with pytest.raises(ForecastConfigurationError):
        vfc.forecast_from_intervals(_make_intervals(8), horizon_steps=6)

    ok_res = vfc.forecast_from_intervals(_make_intervals(8), interval_seconds=2.0)
    assert ok_res["forecast_available"] is True
    assert len(ok_res["predictions"]) == 3
    assert [p["horizon_sec"] for p in ok_res["predictions"]] == [2.0, 4.0, 6.0]


def test_all_seven_inference_checkpoints_exist_and_load():
    det_ckpts = [
        "weights/detector/o2_baseline_yolov8s_best.pt",
        "weights/detector/o3_adverse_yolov8s_best.pt",
    ]
    lstm_ckpts = [
        "weights/forecasting/video_lstm_best.pt",
        "weights/forecasting/pems/pems03_lstm_best.pt",
        "weights/forecasting/pems/pems04_lstm_best.pt",
        "weights/forecasting/pems/pems07_lstm_best.pt",
        "weights/forecasting/pems/pems08_lstm_best.pt",
    ]
    for rel in det_ckpts + lstm_ckpts:
        p = PROJECT_ROOT / rel
        assert p.exists() and p.stat().st_size > 100_000, f"Missing checkpoint: {rel}"

    for rel in lstm_ckpts:
        ckpt = torch.load(PROJECT_ROOT / rel, map_location="cpu", weights_only=False)
        assert "state_dict" in ckpt and "hyperparameters" in ckpt

    pfc = PEMSTrafficForecaster()
    ds_info = pfc.list_datasets()
    assert ds_info["isolated_from_video_forecasting"] is True
    for ds in ("PEMS03", "PEMS04", "PEMS07", "PEMS08"):
        assert ds_info["datasets"][ds]["checkpoint_available"] is True
