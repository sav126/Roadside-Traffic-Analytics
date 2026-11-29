"""
Core Video-Derived Traffic Forecasting Inference Service (`VideoTrafficForecaster`).

Connects interval-level video measurements directly to the trained `VideoTrafficLSTM`
checkpoint (`weights/forecasting/video_lstm_best.pt`).

Strict engineering rules enforced:
  - Validates checkpoint existence, schema, scaler, and tensor shapes (raises `VideoForecastCheckpointError`).
  - Validates configurable lookback & forecast horizon against the trained model's supported shape.
  - Enforces the insufficient-history guard (`len(intervals) < lookback_steps` -> explicit warning,
    `forecast_available=False`, `predictions=[]`; NEVER fabricates forecasts).
  - Never mixes PEMS loop-sensor data into video forecasting.
"""

from __future__ import annotations

import json
import logging
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.models.lstm_models import VideoTrafficLSTM
from backend.services.congestion import CongestionEstimator

DEFAULT_VIDEO_CKPT = PROJECT_ROOT / "weights" / "forecasting" / "video_lstm_best.pt"
DEFAULT_VIDEO_METRICS = PROJECT_ROOT / "outputs" / "reports" / "video_forecasting_metrics.json"

REQUIRED_FEATURES = [
    "total_crossings",
    "car_crossings",
    "van_crossings",
    "bus_crossings",
    "others_crossings",
    "mean_active_vehicles",
    "mean_bbox_occupancy",
    "dir_down_crossings",
    "dir_up_crossings",
]


class VideoForecastCheckpointError(RuntimeError):
    """Raised when the trained VideoTrafficLSTM checkpoint is missing or invalid."""


class ForecastConfigurationError(ValueError):
    """Raised when requested lookback/horizon configuration is unsupported by the trained model."""


class ForecastInputError(ValueError):
    """Raised when observed interval inputs contain missing keys, NaNs, Infs, or invalid values."""


def _setup_logger() -> logging.Logger:
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("forecasting_service")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        fh = logging.FileHandler(log_dir / "forecasting_service.log", mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def compute_forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray, mape_floor: float = 1.0) -> Dict[str, Optional[float]]:
    diff = y_pred - y_true
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mask = np.abs(y_true) >= mape_floor
    mape = float(np.mean(np.abs(diff[mask] / y_true[mask])) * 100.0) if mask.any() else None
    denom = np.abs(y_true) + np.abs(y_pred) + 1e-6
    smape = float(np.mean(2.0 * np.abs(diff) / denom) * 100.0)
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape_pct": round(mape, 2) if (mape is not None and math.isfinite(mape)) else None,
        "smape_pct": round(smape, 2),
    }


class VideoTrafficForecaster:
    """Loads the trained VideoTrafficLSTM and forecasts short-term traffic volume & active density."""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_VIDEO_CKPT,
        congestion_estimator: Optional[CongestionEstimator] = None,
        device: Optional[str] = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_absolute():
            self.checkpoint_path = PROJECT_ROOT / self.checkpoint_path
        self.logger = _setup_logger()
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.congestion = congestion_estimator if congestion_estimator is not None else CongestionEstimator()

        self.model: Optional[VideoTrafficLSTM] = None
        self.scaler: Dict[str, Any] = {}
        self.hyperparameters: Dict[str, Any] = {}
        self.trained_lookback: int = 6
        self.trained_horizon: int = 3
        self.interval_seconds: float = 2.0
        self._load_checkpoint()

    def _load_checkpoint(self) -> None:
        if not self.checkpoint_path.exists() or not self.checkpoint_path.is_file() or self.checkpoint_path.stat().st_size == 0:
            msg = f"VideoTrafficLSTM checkpoint missing or empty: '{self.checkpoint_path}'."
            self.logger.error(msg)
            raise VideoForecastCheckpointError(msg)

        try:
            ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        except Exception as exc:
            msg = f"Failed to load VideoTrafficLSTM checkpoint '{self.checkpoint_path}': {exc}"
            self.logger.error(msg)
            raise VideoForecastCheckpointError(msg) from exc

        for req_key in ("state_dict", "hyperparameters", "scaler"):
            if req_key not in ckpt:
                msg = f"VideoTrafficLSTM checkpoint missing required field '{req_key}'."
                self.logger.error(msg)
                raise VideoForecastCheckpointError(msg)

        hp = ckpt["hyperparameters"]
        sc = ckpt["scaler"]
        try:
            model = VideoTrafficLSTM(
                input_size=int(hp["input_size"]),
                hidden_size=int(hp["hidden_size"]),
                num_layers=int(hp["num_layers"]),
                horizon_steps=int(hp["horizon_steps"]),
                output_size=int(hp["output_size"]),
                dropout=float(hp["dropout"]),
                target_indices=tuple(sc.get("target_indices", [0, 5])),
            )
            model.load_state_dict(ckpt["state_dict"])
            model.to(self.device)
            model.eval()
        except Exception as exc:
            msg = f"Failed to reconstruct VideoTrafficLSTM architecture/weights: {exc}"
            self.logger.error(msg)
            raise VideoForecastCheckpointError(msg) from exc

        self.model = model
        self.hyperparameters = hp
        self.scaler = sc
        self.trained_lookback = int(sc.get("lookback_steps", 6))
        self.trained_horizon = int(hp["horizon_steps"])
        self.interval_seconds = float(sc.get("interval_seconds", 2.0))
        self._feat_mean = np.asarray(sc["feat_mean"], dtype=np.float32)
        self._feat_std = np.asarray(sc["feat_std"], dtype=np.float32)
        self._tgt_mean = np.asarray(sc["target_mean"], dtype=np.float32)
        self._tgt_std = np.asarray(sc["target_std"], dtype=np.float32)
        self._target_indices = list(sc.get("target_indices", [0, 5]))

        if len(self._feat_mean) != int(hp["input_size"]):
            raise VideoForecastCheckpointError("Scaler feature dimension does not match VideoTrafficLSTM input_size.")

    def _validate_horizon_config(self, lookback_steps: int, horizon_steps: int) -> None:
        if lookback_steps < self.trained_lookback:
            raise ForecastConfigurationError(
                f"Configured lookback_steps ({lookback_steps}) is smaller than the minimum trained lookback ({self.trained_lookback})."
            )
        if horizon_steps < 1 or horizon_steps > self.trained_horizon:
            raise ForecastConfigurationError(
                f"Configured horizon_steps ({horizon_steps}) must be between 1 and trained model max horizon ({self.trained_horizon})."
            )

    def _extract_feature_matrix(self, intervals: List[Dict[str, Any]]) -> np.ndarray:
        if not isinstance(intervals, list):
            raise ForecastInputError("Intervals input must be a list of interval dictionaries.")
        rows: List[List[float]] = []
        for idx, iv in enumerate(intervals):
            if not isinstance(iv, dict):
                raise ForecastInputError(f"Interval at index {idx} is not a dictionary.")
            row: List[float] = []
            for feat in REQUIRED_FEATURES:
                if feat not in iv:
                    raise ForecastInputError(f"Interval at index {idx} missing required feature '{feat}'.")
                val = float(iv[feat])
                if not math.isfinite(val) or val < 0.0:
                    raise ForecastInputError(f"Interval {idx} feature '{feat}' has invalid value: {val}")
                row.append(val)
            rows.append(row)
        return np.asarray(rows, dtype=np.float32)  # (T, 9)

    def _load_offline_test_metrics(self) -> Optional[Dict[str, Any]]:
        if DEFAULT_VIDEO_METRICS.exists():
            try:
                d = json.loads(DEFAULT_VIDEO_METRICS.read_text(encoding="utf-8"))
                return d.get("test_metrics")
            except Exception:
                return None
        return None

    def forecast_from_intervals(
        self,
        intervals: List[Dict[str, Any]],
        lookback_steps: Optional[int] = None,
        horizon_steps: Optional[int] = None,
        interval_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Generates a short-term traffic volume & density forecast from video intervals.
        Enforces strict insufficient-history guard if fewer than `lookback_steps` intervals exist.
        """
        lb = int(lookback_steps) if lookback_steps is not None else self.trained_lookback
        hz = int(horizon_steps) if horizon_steps is not None else self.trained_horizon
        iv_sec = float(interval_seconds) if interval_seconds is not None else self.interval_seconds
        if iv_sec <= 0 or not math.isfinite(iv_sec):
            raise ForecastConfigurationError(f"interval_seconds must be > 0, got {iv_sec}")
        self._validate_horizon_config(lb, hz)

        # Validate interval schema/values FIRST before congestion or LSTM inference
        mat = self._extract_feature_matrix(intervals) if intervals else np.zeros((0, len(REQUIRED_FEATURES)), dtype=np.float32)

        # Always compute current congestion from validated observed intervals (even when history is too short to forecast)
        obs_cong = self.congestion.classify_observed_intervals(intervals) if intervals else None

        # Insufficient-history guard (NEVER fabricate forecasts!)
        if len(intervals) < lb:
            obs_sec = round(len(intervals) * iv_sec, 2)
            req_sec = round(lb * iv_sec, 2)
            reason = (
                f"Insufficient observation history for forecasting: video yielded {len(intervals)} interval(s) "
                f"({obs_sec:.1f}s), but VideoTrafficLSTM requires at least {lb} complete intervals ({req_sec:.1f}s). "
                "No forecast was fabricated."
            )
            self.logger.warning(reason)
            return {
                "forecast_status": "insufficient_history",
                "forecast_available": False,
                "reason": reason,
                "model_name": "VideoTrafficLSTM",
                "source_type": "video_derived",
                "observed_intervals_count": len(intervals),
                "required_intervals_count": lb,
                "interval_seconds": iv_sec,
                "horizon_steps_requested": hz,
                "observed_series": intervals,
                "predictions": [],
                "current_congestion": obs_cong["current_congestion"] if obs_cong else None,
                "predicted_congestion": None,
                "congestion_analysis": {
                    "observed": obs_cong,
                    "predicted": None,
                },
                "offline_test_metrics": self._load_offline_test_metrics(),
            }

        window_raw = mat[-lb:, :]  # (lb, 9)
        window_scaled = (window_raw - self._feat_mean) / self._feat_std

        x_tensor = torch.from_numpy(window_scaled[np.newaxis, :, :]).to(self.device)  # (1, lb, 9)
        with torch.no_grad():
            pred_scaled = self.model(x_tensor).cpu().numpy()[0]  # (trained_H, 2)

        pred_raw = np.clip(pred_scaled[:hz] * self._tgt_std + self._tgt_mean, 0.0, None)

        last_end_sec = float(intervals[-1].get("end_sec", len(intervals) * iv_sec))
        scale_to_min = 60.0 / iv_sec
        predictions: List[Dict[str, Any]] = []
        for s in range(hz):
            pred_cross = float(pred_raw[s, 0])
            pred_active = float(pred_raw[s, 1])
            start_s = last_end_sec + s * iv_sec
            end_s = start_s + iv_sec
            predictions.append({
                "step": s + 1,
                "horizon_sec": round((s + 1) * iv_sec, 2),
                "start_sec": round(start_s, 3),
                "end_sec": round(end_s, 3),
                "is_predicted": True,
                "predicted_crossings": round(pred_cross, 3),
                "predicted_volume_per_min": round(pred_cross * scale_to_min, 2),
                "predicted_active_vehicles": round(pred_active, 3),
            })

        pred_cong = self.congestion.classify_forecast_horizon(predictions)
        for p_item, c_item in zip(predictions, pred_cong["per_step"]):
            p_item["predicted_congestion_level"] = c_item["level"]

        return {
            "forecast_status": "available",
            "forecast_available": True,
            "reason": None,
            "generated_at": datetime.now().isoformat(),
            "model_name": "VideoTrafficLSTM",
            "source_type": "video_derived",
            "checkpoint": str(self.checkpoint_path.relative_to(PROJECT_ROOT).as_posix())
            if self.checkpoint_path.is_relative_to(PROJECT_ROOT)
            else str(self.checkpoint_path),
            "observed_intervals_count": len(intervals),
            "lookback_steps_used": lb,
            "horizon_steps": hz,
            "horizon_seconds": round(hz * iv_sec, 2),
            "interval_seconds": iv_sec,
            "observed_series": [
                {
                    "interval_idx": iv.get("interval_idx", i),
                    "start_sec": iv.get("start_sec", i * iv_sec),
                    "end_sec": iv.get("end_sec", (i + 1) * iv_sec),
                    "is_predicted": False,
                    "total_crossings": iv["total_crossings"],
                    "volume_per_min": iv.get("volume_per_min", round(iv["total_crossings"] * scale_to_min, 2)),
                    "mean_active_vehicles": iv["mean_active_vehicles"],
                    "mean_bbox_occupancy": iv["mean_bbox_occupancy"],
                }
                for i, iv in enumerate(intervals)
            ],
            "predictions": predictions,
            "current_congestion": obs_cong["current_congestion"] if obs_cong else None,
            "predicted_congestion": pred_cong["predicted_congestion"],
            "congestion_analysis": {
                "observed": obs_cong,
                "predicted": pred_cong,
            },
            "offline_test_metrics": self._load_offline_test_metrics(),
        }

    def evaluate_rolling_on_intervals(
        self,
        intervals: List[Dict[str, Any]],
        lookback_steps: Optional[int] = None,
        horizon_steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Runs rolling actual-vs-predicted evaluation on real tracker-derived intervals
        from an unseen video, comparing VideoTrafficLSTM against naive last-value persistence.
        """
        lb = int(lookback_steps) if lookback_steps is not None else self.trained_lookback
        hz = int(horizon_steps) if horizon_steps is not None else self.trained_horizon
        self._validate_horizon_config(lb, hz)

        if len(intervals) < lb + hz:
            return {
                "status": "insufficient_history_for_backtest",
                "num_intervals": len(intervals),
                "required_intervals": lb + hz,
                "num_windows": 0,
            }

        mat = self._extract_feature_matrix(intervals)  # (T, 9)
        xs_raw, ys_true, ys_pers = [], [], []
        for t in range(0, len(mat) - lb - hz + 1):
            xs_raw.append(mat[t : t + lb])
            ys_true.append(mat[t + lb : t + lb + hz, self._target_indices])
            ys_pers.append(np.repeat(mat[t + lb - 1 : t + lb, self._target_indices], hz, axis=0))

        X_raw = np.asarray(xs_raw, dtype=np.float32)
        y_true = np.asarray(ys_true, dtype=np.float32)
        y_pers = np.asarray(ys_pers, dtype=np.float32)
        X_scaled = (X_raw - self._feat_mean) / self._feat_std

        with torch.no_grad():
            pred_s = self.model(torch.from_numpy(X_scaled).to(self.device)).cpu().numpy()[:, :hz, :]
        y_pred = np.clip(pred_s * self._tgt_std + self._tgt_mean, 0.0, None)

        return {
            "status": "evaluated",
            "num_intervals": len(intervals),
            "num_windows": int(len(X_raw)),
            "lookback_steps": lb,
            "horizon_steps": hz,
            "metrics_overall": compute_forecast_metrics(y_true, y_pred),
            "metrics_crossings": compute_forecast_metrics(y_true[:, :, 0], y_pred[:, :, 0]),
            "metrics_active_vehicles": compute_forecast_metrics(y_true[:, :, 1], y_pred[:, :, 1]),
            "persistence_crossings": compute_forecast_metrics(y_true[:, :, 0], y_pers[:, :, 0]),
            "persistence_active_vehicles": compute_forecast_metrics(y_true[:, :, 1], y_pers[:, :, 1]),
            "step1_series": {
                "actual_crossings": [round(float(v), 3) for v in y_true[:, 0, 0]],
                "pred_crossings": [round(float(v), 3) for v in y_pred[:, 0, 0]],
                "actual_active_vehicles": [round(float(v), 3) for v in y_true[:, 0, 1]],
                "pred_active_vehicles": [round(float(v), 3) for v in y_pred[:, 0, 1]],
            },
        }
