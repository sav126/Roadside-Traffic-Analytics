"""
Independent PEMS Loop-Sensor Traffic Forecasting Service (`PEMSTrafficForecaster`).

Strictly separated from video-derived forecasting (`VideoTrafficForecaster`):
  - Uses independent checkpoints in `weights/forecasting/pems/pems{03,04,07,08}_lstm_best.pt`
  - Operates on preprocessed chronological test splits (`datasets/processed/pems/PEMS*_processed.npz`)
  - Preserves each dataset's independent 5-minute interval, sensor count (N), feature count (F),
    lookback (12 steps = 60 min), and horizon (3 steps = 15 min).
"""

from __future__ import annotations

import json
import logging
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.models.lstm_models import PEMSTrafficLSTM
from backend.services.forecaster_video import compute_forecast_metrics

SUPPORTED_PEMS_DATASETS = ("PEMS03", "PEMS04", "PEMS07", "PEMS08")


class PEMSCheckpointError(RuntimeError):
    """Raised when a PEMS checkpoint or preprocessed dataset file is missing or invalid."""


class PEMSInputError(ValueError):
    """Raised when dataset name, sensor index, or chronological slice parameters are invalid."""


def _setup_logger() -> logging.Logger:
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("pems_forecasting_service")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        fh = logging.FileHandler(log_dir / "forecasting_service.log", mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


class PEMSTrafficForecaster:
    """Independent sensor-level forecasting inference service for PEMS03/04/07/08."""

    def __init__(
        self,
        checkpoint_dir: str | Path = PROJECT_ROOT / "weights" / "forecasting" / "pems",
        processed_dir: str | Path = PROJECT_ROOT / "datasets" / "processed" / "pems",
        metrics_report_path: str | Path = PROJECT_ROOT / "outputs" / "reports" / "pems_forecasting_metrics.json",
        device: Optional[str] = None,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.processed_dir = Path(processed_dir)
        self.metrics_report_path = Path(metrics_report_path)
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.logger = _setup_logger()
        self._cache_models: Dict[str, Dict[str, Any]] = {}
        self._cache_data: Dict[str, Dict[str, np.ndarray]] = {}

    def _normalize_dataset(self, dataset: str) -> str:
        ds = str(dataset).strip().upper()
        if ds not in SUPPORTED_PEMS_DATASETS:
            raise PEMSInputError(f"Unsupported PEMS dataset '{dataset}'. Supported: {list(SUPPORTED_PEMS_DATASETS)}")
        return ds

    def _load_model(self, ds: str) -> Dict[str, Any]:
        if ds in self._cache_models:
            return self._cache_models[ds]
        ckpt_path = self.checkpoint_dir / f"{ds.lower()}_lstm_best.pt"
        if not ckpt_path.exists() or not ckpt_path.is_file() or ckpt_path.stat().st_size == 0:
            msg = f"PEMS checkpoint missing or empty for {ds}: '{ckpt_path}'"
            self.logger.error(msg)
            raise PEMSCheckpointError(msg)
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            hp = ckpt["hyperparameters"]
            sc = ckpt["scaler"]
            model = PEMSTrafficLSTM(
                input_size=int(hp["input_size"]),
                hidden_size=int(hp["hidden_size"]),
                num_layers=int(hp["num_layers"]),
                horizon_steps=int(hp["horizon_steps"]),
                output_size=int(hp["output_size"]),
                dropout=float(hp["dropout"]),
            )
            model.load_state_dict(ckpt["state_dict"])
            model.to(self.device)
            model.eval()
        except Exception as exc:
            msg = f"Failed to load PEMS checkpoint '{ckpt_path}': {exc}"
            self.logger.error(msg)
            raise PEMSCheckpointError(msg) from exc

        entry = {
            "model": model,
            "hyperparameters": hp,
            "scaler": sc,
            "checkpoint_path": ckpt_path,
            "best_epoch": ckpt.get("best_epoch"),
        }
        self._cache_models[ds] = entry
        return entry

    def _load_test_data(self, ds: str) -> Dict[str, np.ndarray]:
        if ds in self._cache_data:
            return self._cache_data[ds]
        npz_path = self.processed_dir / f"{ds}_processed.npz"
        if not npz_path.exists():
            raise PEMSCheckpointError(f"Preprocessed PEMS tensor not found for {ds}: '{npz_path}'")
        d = np.load(npz_path)
        entry = {
            "test_raw": d["test_raw"].astype(np.float32),
            "test_scaled": d["test_scaled"].astype(np.float32),
            "mean": d["mean"].astype(np.float32),
            "std": d["std"].astype(np.float32),
            "split_indices": d["split_indices"],
        }
        self._cache_data[ds] = entry
        return entry

    def list_datasets(self) -> Dict[str, Any]:
        offline_metrics = {}
        if self.metrics_report_path.exists():
            try:
                offline_metrics = json.loads(self.metrics_report_path.read_text(encoding="utf-8")).get("datasets", {})
            except Exception:
                offline_metrics = {}

        manifest = {}
        manifest_p = self.processed_dir / "pems_manifest.json"
        if manifest_p.exists():
            try:
                manifest = json.loads(manifest_p.read_text(encoding="utf-8")).get("datasets", {})
            except Exception:
                manifest = {}

        out = {}
        for ds in SUPPORTED_PEMS_DATASETS:
            ckpt_p = self.checkpoint_dir / f"{ds.lower()}_lstm_best.pt"
            npz_p = self.processed_dir / f"{ds}_processed.npz"
            m_info = manifest.get(ds, {})
            o_info = offline_metrics.get(ds, {})
            out[ds] = {
                "checkpoint_available": ckpt_p.exists() and ckpt_p.stat().st_size > 0,
                "processed_data_available": npz_p.exists(),
                "shape": m_info.get("shape"),
                "sensors": m_info.get("shape", [None, None])[1] if m_info.get("shape") else o_info.get("sensors"),
                "features": m_info.get("features"),
                "interval_minutes": 5,
                "lookback_steps": 12,
                "horizon_steps": 3,
                "test_metrics_flow": o_info.get("test_metrics_flow"),
                "persistence_baseline_flow": o_info.get("persistence_baseline_flow"),
            }
        return {
            "source_type": "independent_pems_loop_sensor",
            "isolated_from_video_forecasting": True,
            "datasets": out,
        }

    def forecast_sensor_window(
        self,
        dataset: str,
        sensor_id: int = 0,
        start_idx: int = 0,
        horizon_steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Runs a single chronological test-split forecast for one PEMS sensor."""
        ds = self._normalize_dataset(dataset)
        m_entry = self._load_model(ds)
        d_entry = self._load_test_data(ds)

        test_s = d_entry["test_scaled"]  # (T_test, N, F)
        test_r = d_entry["test_raw"]
        T_test, N, F = test_s.shape
        lb = int(m_entry["hyperparameters"]["lookback_steps"])
        max_hz = int(m_entry["hyperparameters"]["horizon_steps"])
        hz = int(horizon_steps) if horizon_steps is not None else max_hz

        if sensor_id < 0 or sensor_id >= N:
            raise PEMSInputError(f"sensor_id {sensor_id} out of range for {ds} (valid: 0..{N-1}).")
        if hz < 1 or hz > max_hz:
            raise PEMSInputError(f"horizon_steps {hz} out of range for {ds} (valid: 1..{max_hz}).")
        if start_idx < 0 or start_idx + lb + hz > T_test:
            raise PEMSInputError(
                f"start_idx {start_idx} out of range for {ds} test split (valid: 0..{T_test - lb - hz})."
            )

        x_s = test_s[start_idx : start_idx + lb, sensor_id, :]  # (lb, F)
        obs_flow = test_r[start_idx : start_idx + lb, sensor_id, 0]
        act_flow = test_r[start_idx + lb : start_idx + lb + hz, sensor_id, 0]

        flow_mean = float(d_entry["mean"][0])
        flow_std = float(d_entry["std"][0])

        with torch.no_grad():
            pred_s = m_entry["model"](torch.from_numpy(x_s[np.newaxis, :, :]).to(self.device)).cpu().numpy()[0, :hz, 0]
        pred_flow = np.clip(pred_s * flow_std + flow_mean, 0.0, None)

        # Derive dataset-specific corridor congestion bands from training mean/std (no invented probabilities)
        mod_flow_th = max(50.0, flow_mean)
        high_flow_th = max(120.0, flow_mean + 0.75 * flow_std)

        def _flow_level(val: float) -> str:
            if val >= high_flow_th:
                return "High"
            if val >= mod_flow_th:
                return "Moderate"
            return "Low"

        metrics = compute_forecast_metrics(act_flow, pred_flow, mape_floor=10.0)
        forecast_steps = [
            {
                "step": i + 1,
                "horizon_minutes": 5 * (i + 1),
                "supported": True,
                "actual_flow": round(float(act_flow[i]), 2),
                "predicted_flow": round(float(pred_flow[i]), 2),
                "predicted_congestion": _flow_level(float(pred_flow[i])),
                "is_predicted": True,
            }
            for i in range(hz)
        ]

        # Explicit 4-horizon status matching user-requested 5, 10, 15, and 30-minute horizons
        requested_horizons = []
        for mins in (5, 10, 15, 30):
            match = next((s for s in forecast_steps if s["horizon_minutes"] == mins), None)
            if match is not None:
                requested_horizons.append(match)
            else:
                requested_horizons.append({
                    "step": mins // 5,
                    "horizon_minutes": mins,
                    "supported": False,
                    "actual_flow": None,
                    "predicted_flow": None,
                    "predicted_congestion": None,
                    "reason": "Requires a 6-step (30-minute) forecasting model; not supported by the current 15-minute model.",
                    "is_predicted": False,
                })

        return {
            "source_type": "independent_pems_loop_sensor",
            "dataset": ds,
            "model_name": f"PEMSTrafficLSTM_{ds}",
            "sensor_id": int(sensor_id),
            "test_start_idx": int(start_idx),
            "interval_minutes": 5,
            "lookback_steps": lb,
            "horizon_steps": hz,
            "input_features": ["flow", "occupancy", "speed"] if F == 3 else ["flow"],
            "current_congestion": _flow_level(float(obs_flow[-1])),
            "observed_history": [
                {"step": -(lb - 1 - i), "minutes_offset": -5 * (lb - 1 - i), "flow": round(float(v), 2), "is_predicted": False}
                for i, v in enumerate(obs_flow)
            ],
            "forecast": forecast_steps,
            "requested_horizons": requested_horizons,
            "window_metrics": metrics,
            "generated_at": datetime.now().isoformat(),
        }

    def evaluate_chronological_slice(
        self,
        dataset: str,
        sensor_id: int = 0,
        start_idx: int = 0,
        num_steps: int = 144,
    ) -> Dict[str, Any]:
        """Evaluates rolling +5 min (step 1) and full 15-min horizon over a chronological test slice."""
        ds = self._normalize_dataset(dataset)
        m_entry = self._load_model(ds)
        d_entry = self._load_test_data(ds)

        test_s = d_entry["test_scaled"]
        test_r = d_entry["test_raw"]
        T_test, N, F = test_s.shape
        lb = int(m_entry["hyperparameters"]["lookback_steps"])
        hz = int(m_entry["hyperparameters"]["horizon_steps"])

        if sensor_id < 0 or sensor_id >= N:
            raise PEMSInputError(f"sensor_id {sensor_id} out of range for {ds} (0..{N-1}).")
        max_steps = T_test - lb - hz - start_idx
        if num_steps < 1 or start_idx < 0 or max_steps < 1:
            raise PEMSInputError(f"Invalid slice parameters start_idx={start_idx}, num_steps={num_steps} for {ds}.")
        n_eval = min(int(num_steps), max_steps)

        xs = np.stack([test_s[start_idx + t : start_idx + t + lb, sensor_id, :] for t in range(n_eval)], axis=0)
        y_true = np.stack([test_r[start_idx + t + lb : start_idx + t + lb + hz, sensor_id, 0] for t in range(n_eval)], axis=0)
        y_pers = np.repeat(test_r[start_idx + lb - 1 : start_idx + lb - 1 + n_eval, sensor_id, 0:1], hz, axis=1)

        flow_mean = float(d_entry["mean"][0])
        flow_std = float(d_entry["std"][0])
        with torch.no_grad():
            pred_s = m_entry["model"](torch.from_numpy(xs).to(self.device)).cpu().numpy()[:, :, 0]
        y_pred = np.clip(pred_s * flow_std + flow_mean, 0.0, None)

        per_horizon = {}
        for h_idx in range(hz):
            mins = (h_idx + 1) * 5
            per_horizon[f"{mins}_min"] = {
                "horizon_minutes": mins,
                "supported": True,
                "lstm": compute_forecast_metrics(y_true[:, h_idx], y_pred[:, h_idx], mape_floor=10.0),
                "persistence": compute_forecast_metrics(y_true[:, h_idx], y_pers[:, h_idx], mape_floor=10.0),
            }
        per_horizon["30_min"] = {
            "horizon_minutes": 30,
            "supported": False,
            "reason": "Requires 6-step horizon training; not supported by current 3-step (15-min) checkpoint.",
        }

        return {
            "source_type": "independent_pems_loop_sensor",
            "dataset": ds,
            "model_name": f"PEMSTrafficLSTM_{ds}",
            "sensor_id": int(sensor_id),
            "start_idx": int(start_idx),
            "num_windows": n_eval,
            "duration_hours": round(n_eval * 5.0 / 60.0, 2),
            "horizon_metrics_flow": compute_forecast_metrics(y_true, y_pred, mape_floor=10.0),
            "persistence_metrics_flow": compute_forecast_metrics(y_true, y_pers, mape_floor=10.0),
            "per_horizon_metrics": per_horizon,
            "step1_series": {
                "timestamps_hours": [round(i * 5.0 / 60.0, 3) for i in range(n_eval)],
                "actual_flow": [round(float(v), 2) for v in y_true[:, 0]],
                "predicted_flow": [round(float(v), 2) for v in y_pred[:, 0]],
            },
        }
