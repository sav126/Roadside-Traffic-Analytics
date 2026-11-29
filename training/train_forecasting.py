"""
Forecasting Model Training Script.

Trains two strictly separated forecasting pipelines:
  1. VideoTrafficLSTM  (Core)      — trained on UA-DETRAC 2-second video-derived time series.
  2. PEMSTrafficLSTM   (Supporting)— trained independently on PEMS08, PEMS04, PEMS03, PEMS07.

Preserves previous valid checkpoints before saving new weights, logs real metrics
(MAE, RMSE, masked MAPE, sMAPE, and naive persistence baseline comparison), and
generates actual-vs-predicted + training-loss plots inside outputs/graphs/.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.models.lstm_models import PEMSTrafficLSTM, VideoTrafficLSTM


def setup_logging() -> logging.Logger:
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("train_forecasting")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_dir / "train_forecasting.log", mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def backup_existing_checkpoint(ckpt_path: Path, logger: logging.Logger) -> None:
    if ckpt_path.exists() and ckpt_path.stat().st_size > 0:
        backup_dir = ckpt_path.parent / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = backup_dir / f"{ckpt_path.stem}_{ts}{ckpt_path.suffix}"
        shutil.copy2(ckpt_path, backup_path)
        logger.info("Preserved prior checkpoint -> %s", backup_path)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, mape_floor: float = 1.0) -> Dict[str, float]:
    diff = y_pred - y_true
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mask = np.abs(y_true) >= mape_floor
    if mask.any():
        mape = float(np.mean(np.abs(diff[mask] / y_true[mask])) * 100.0)
    else:
        mape = float("nan")
    denom = np.abs(y_true) + np.abs(y_pred) + 1e-6
    smape = float(np.mean(2.0 * np.abs(diff) / denom) * 100.0)
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape_pct": round(mape, 2) if math.isfinite(mape) else None,
        "smape_pct": round(smape, 2),
    }


def train_video_lstm(cfg: Dict[str, Any], device: torch.device, logger: logging.Logger) -> Dict[str, Any]:
    vcfg = cfg["video_lstm"]
    set_seed(int(vcfg["seed"]))

    ts_dir = PROJECT_ROOT / vcfg["input_dir"]
    scaler = json.loads((ts_dir / "scaler.json").read_text(encoding="utf-8"))
    tr = np.load(ts_dir / "train_windows.npz")
    va = np.load(ts_dir / "val_windows.npz")
    te = np.load(ts_dir / "test_windows.npz")

    X_tr = torch.tensor(tr["X_scaled"], dtype=torch.float32)
    y_tr = torch.tensor(tr["y_scaled"], dtype=torch.float32)
    X_va = torch.tensor(va["X_scaled"], dtype=torch.float32)
    y_va = torch.tensor(va["y_scaled"], dtype=torch.float32)
    X_te = torch.tensor(te["X_scaled"], dtype=torch.float32)

    y_va_raw = va["y_raw"].astype(np.float32)
    y_te_raw = te["y_raw"].astype(np.float32)
    X_te_raw = te["X_raw"].astype(np.float32)
    seq_te = te["seq_names"]

    tgt_mean = np.array(scaler["target_mean"], dtype=np.float32)
    tgt_std = np.array(scaler["target_std"], dtype=np.float32)
    tgt_indices = scaler["target_indices"]

    input_size = X_tr.shape[2]
    horizon_steps = y_tr.shape[1]
    output_size = y_tr.shape[2]

    model = VideoTrafficLSTM(
        input_size=input_size,
        hidden_size=int(vcfg["hidden_size"]),
        num_layers=int(vcfg["num_layers"]),
        horizon_steps=horizon_steps,
        output_size=output_size,
        dropout=float(vcfg["dropout"]),
    ).to(device)

    train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=int(vcfg["batch_size"]), shuffle=True)
    val_loader = DataLoader(TensorDataset(X_va, y_va), batch_size=int(vcfg["batch_size"]), shuffle=False)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(vcfg["learning_rate"]),
        weight_decay=float(vcfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience = int(vcfg["patience"])
    no_improve = 0
    history: List[Dict[str, float]] = []

    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    logger.info(
        "Training VideoTrafficLSTM on %s: train=%d, val=%d, test=%d windows, input=%d, H=%d, out=%d",
        device, len(X_tr), len(X_va), len(X_te), input_size, horizon_steps, output_size,
    )

    for epoch in range(1, int(vcfg["epochs"]) + 1):
        model.train()
        tr_loss_sum = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * bx.size(0)
        tr_loss = tr_loss_sum / len(X_tr)

        model.eval()
        va_loss_sum = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                pred = model(bx)
                va_loss_sum += float(criterion(pred, by).item()) * bx.size(0)
        va_loss = va_loss_sum / len(X_va)
        scheduler.step(va_loss)

        history.append({"epoch": epoch, "train_loss": round(tr_loss, 6), "val_loss": round(va_loss, 6)})
        if va_loss < best_val_loss - 1e-6:
            best_val_loss = va_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info("VideoTrafficLSTM early stopping at epoch %d (best=%d, val_loss=%.5f)", epoch, best_epoch, best_val_loss)
                break

    elapsed = time.time() - t0
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # Save checkpoint with backup protection
    ckpt_path = PROJECT_ROOT / vcfg["checkpoint_path"]
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    backup_existing_checkpoint(ckpt_path, logger)
    torch.save(
        {
            "model_name": "VideoTrafficLSTM",
            "state_dict": best_state,
            "hyperparameters": {
                "input_size": input_size,
                "hidden_size": int(vcfg["hidden_size"]),
                "num_layers": int(vcfg["num_layers"]),
                "horizon_steps": horizon_steps,
                "output_size": output_size,
                "dropout": float(vcfg["dropout"]),
            },
            "scaler": scaler,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "trained_at": datetime.now().isoformat(),
        },
        ckpt_path,
    )

    # Inverse-scaled predictions on Val & Test
    with torch.no_grad():
        va_pred_s = model(X_va.to(device)).cpu().numpy()
        te_pred_s = model(X_te.to(device)).cpu().numpy()

    va_pred_raw = np.clip(va_pred_s * tgt_std + tgt_mean, 0.0, None)
    te_pred_raw = np.clip(te_pred_s * tgt_std + tgt_mean, 0.0, None)

    # Naive persistence baseline (repeat last observed value across H steps)
    last_obs_te = X_te_raw[:, -1:, tgt_indices]  # (N, 1, 2)
    persist_te = np.repeat(last_obs_te, horizon_steps, axis=1)

    target_names = scaler["target_features"]  # ["total_crossings", "mean_active_vehicles"]
    val_metrics = {
        "overall": regression_metrics(y_va_raw, va_pred_raw),
        "by_target": {
            tname: regression_metrics(y_va_raw[:, :, i], va_pred_raw[:, :, i])
            for i, tname in enumerate(target_names)
        },
    }
    test_metrics = {
        "overall": regression_metrics(y_te_raw, te_pred_raw),
        "by_target": {
            tname: regression_metrics(y_te_raw[:, :, i], te_pred_raw[:, :, i])
            for i, tname in enumerate(target_names)
        },
        "by_horizon_step": {
            f"step_{h+1}_+{(h+1)*int(scaler['interval_seconds'])}s": {
                tname: regression_metrics(y_te_raw[:, h, i], te_pred_raw[:, h, i])
                for i, tname in enumerate(target_names)
            }
            for h in range(horizon_steps)
        },
        "persistence_baseline": {
            "overall": regression_metrics(y_te_raw, persist_te),
            "by_target": {
                tname: regression_metrics(y_te_raw[:, :, i], persist_te[:, :, i])
                for i, tname in enumerate(target_names)
            },
        },
    }

    # Per-sequence test MAE across all 39 held-out test sequences
    per_seq: Dict[str, Any] = {}
    for sname in sorted(set(seq_te.tolist())):
        idx = seq_te == sname
        per_seq[sname] = {
            "windows": int(idx.sum()),
            "crossings_mae": regression_metrics(y_te_raw[idx, :, 0], te_pred_raw[idx, :, 0])["mae"],
            "active_vehicles_mae": regression_metrics(y_te_raw[idx, :, 1], te_pred_raw[idx, :, 1])["mae"],
        }

    # Save test predictions artifact
    pred_dir = PROJECT_ROOT / "outputs" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        pred_dir / "video_lstm_test_predictions.npz",
        y_true=y_te_raw,
        y_pred=te_pred_raw,
        y_persist=persist_te,
        seq_names=seq_te,
        bin_starts=te["bin_starts"],
    )

    # Plot training curves & actual-vs-predicted
    graphs_dir = PROJECT_ROOT / "outputs" / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    epochs_x = [h["epoch"] for h in history]
    ax.plot(epochs_x, [h["train_loss"] for h in history], label="Train MSE (scaled)", linewidth=2)
    ax.plot(epochs_x, [h["val_loss"] for h in history], label="Val MSE (scaled)", linewidth=2)
    ax.axvline(best_epoch, color="gray", linestyle="--", label=f"Best Epoch ({best_epoch})")
    ax.set_title("VideoTrafficLSTM Training & Validation Loss (UA-DETRAC)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss (Standardized)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(graphs_dir / "video_lstm_training_curves.png", dpi=140)
    plt.close(fig)

    # Actual vs Predicted plot on 2 representative held-out test sequences (step +1 = +2s)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5))
    sample_n = min(140, len(y_te_raw))
    x_idx = np.arange(sample_n)
    axes[0].plot(x_idx, y_te_raw[:sample_n, 0, 0], label="Actual Crossings (+2s)", color="#0f172a", linewidth=1.8)
    axes[0].plot(x_idx, te_pred_raw[:sample_n, 0, 0], label="VideoTrafficLSTM Predicted", color="#2563eb", linestyle="--", linewidth=1.6)
    axes[0].set_title("Video-Derived Traffic Volume Forecast (+2s Horizon, Held-Out UA-DETRAC Test Windows)")
    axes[0].set_ylabel("Virtual-Line Crossings / 2s")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(x_idx, y_te_raw[:sample_n, 0, 1], label="Actual Mean Active Vehicles (+2s)", color="#0f172a", linewidth=1.8)
    axes[1].plot(x_idx, te_pred_raw[:sample_n, 0, 1], label="VideoTrafficLSTM Predicted", color="#0284c7", linestyle="--", linewidth=1.6)
    axes[1].set_title("Video-Derived Active Vehicle Density Forecast (+2s Horizon, Held-Out UA-DETRAC Test Windows)")
    axes[1].set_xlabel("Held-Out Test Window Index")
    axes[1].set_ylabel("Mean Simultaneous Vehicles")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(graphs_dir / "video_lstm_actual_vs_predicted.png", dpi=140)
    plt.close(fig)

    report = {
        "model_name": "VideoTrafficLSTM",
        "dataset": "UA-DETRAC (2-second bins, sequence-isolated 47 train / 12 val / 39 test seqs)",
        "checkpoint": str(ckpt_path.relative_to(PROJECT_ROOT).as_posix()),
        "device": str(device),
        "elapsed_seconds": round(elapsed, 2),
        "peak_vram_mb": peak_vram_mb,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "hyperparameters": {
            "hidden_size": int(vcfg["hidden_size"]),
            "num_layers": int(vcfg["num_layers"]),
            "dropout": float(vcfg["dropout"]),
            "batch_size": int(vcfg["batch_size"]),
            "learning_rate": float(vcfg["learning_rate"]),
            "lookback_steps": int(scaler["lookback_steps"]),
            "horizon_steps": horizon_steps,
            "interval_seconds": float(scaler["interval_seconds"]),
        },
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "per_sequence_test_summary": per_seq,
        "training_history": history,
    }
    out_json = PROJECT_ROOT / "outputs" / "reports" / "video_forecasting_metrics.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info(
        "VideoTrafficLSTM complete (%.1fs, peak VRAM=%.1f MB) | Test Crossings MAE=%.3f (Persist=%.3f) | Test ActiveVeh MAE=%.3f (Persist=%.3f)",
        elapsed,
        peak_vram_mb,
        test_metrics["by_target"]["total_crossings"]["mae"],
        test_metrics["persistence_baseline"]["by_target"]["total_crossings"]["mae"],
        test_metrics["by_target"]["mean_active_vehicles"]["mae"],
        test_metrics["persistence_baseline"]["by_target"]["mean_active_vehicles"]["mae"],
    )
    return report


class PEMSWindowDataset(Dataset):
    """Memory-efficient on-the-fly window indexer over (T, N, F) PEMS tensors."""

    def __init__(
        self,
        data_scaled: np.ndarray,
        lookback: int,
        horizon: int,
        time_indices: np.ndarray,
        sensor_indices: np.ndarray,
    ) -> None:
        self.data = data_scaled  # (T, N, F)
        self.lookback = lookback
        self.horizon = horizon
        self.time_indices = time_indices
        self.sensor_indices = sensor_indices

    def __len__(self) -> int:
        return len(self.time_indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        t = int(self.time_indices[idx])
        n = int(self.sensor_indices[idx])
        x = self.data[t : t + self.lookback, n, :]         # (L, F)
        y = self.data[t + self.lookback : t + self.lookback + self.horizon, n, 0:1]  # (H, 1) flow
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())


def sample_pems_pairs(
    T: int, N: int, lookback: int, horizon: int, max_samples: int, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    max_t = T - lookback - horizon + 1
    total = max_t * N
    rng = np.random.default_rng(seed)
    if total <= max_samples:
        t_grid = np.repeat(np.arange(max_t, dtype=np.int32), N)
        n_grid = np.tile(np.arange(N, dtype=np.int32), max_t)
        return t_grid, n_grid
    flat = rng.choice(total, size=max_samples, replace=False)
    flat.sort()
    t_idx = (flat // N).astype(np.int32)
    n_idx = (flat % N).astype(np.int32)
    return t_idx, n_idx


def train_single_pems(
    ds_name: str,
    pcfg: Dict[str, Any],
    lookback: int,
    horizon: int,
    device: torch.device,
    logger: logging.Logger,
) -> Dict[str, Any]:
    seed = int(pcfg["seed"])
    set_seed(seed)

    npz_path = PROJECT_ROOT / pcfg["input_dir"] / f"{ds_name}_processed.npz"
    data = np.load(npz_path)
    tr_s = data["train_scaled"].astype(np.float32)
    va_s = data["val_scaled"].astype(np.float32)
    te_s = data["test_scaled"].astype(np.float32)
    te_raw = data["test_raw"].astype(np.float32)
    flow_mean = float(data["mean"][0])
    flow_std = float(data["std"][0])
    T_tr, N, F = tr_s.shape

    # Bounded deterministic sampling keeps training memory usage and runtime efficient across all sensors
    t_tr, n_tr = sample_pems_pairs(T_tr, N, lookback, horizon, max_samples=50000, seed=seed)
    t_va, n_va = sample_pems_pairs(va_s.shape[0], N, lookback, horizon, max_samples=15000, seed=seed + 1)
    t_te, n_te = sample_pems_pairs(te_s.shape[0], N, lookback, horizon, max_samples=20000, seed=seed + 2)

    train_loader = DataLoader(PEMSWindowDataset(tr_s, lookback, horizon, t_tr, n_tr), batch_size=256, shuffle=True)
    val_loader = DataLoader(PEMSWindowDataset(va_s, lookback, horizon, t_va, n_va), batch_size=512, shuffle=False)
    test_loader = DataLoader(PEMSWindowDataset(te_s, lookback, horizon, t_te, n_te), batch_size=512, shuffle=False)

    model = PEMSTrafficLSTM(
        input_size=F,
        hidden_size=int(pcfg["hidden_size"]),
        num_layers=int(pcfg["num_layers"]),
        horizon_steps=horizon,
        output_size=1,
        dropout=float(pcfg["dropout"]),
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(pcfg["learning_rate"]),
        weight_decay=float(pcfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience = int(pcfg["patience"])
    no_improve = 0
    history: List[Dict[str, float]] = []

    t0 = time.time()
    logger.info("Training PEMSTrafficLSTM [%s] (N=%d, F=%d, train_win=%d, val_win=%d, test_win=%d)", ds_name, N, F, len(t_tr), len(t_va), len(t_te))

    for epoch in range(1, int(pcfg["epochs"]) + 1):
        model.train()
        tr_sum = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_sum += float(loss.item()) * bx.size(0)
        tr_loss = tr_sum / len(t_tr)

        model.eval()
        va_sum = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                va_sum += float(criterion(model(bx), by).item()) * bx.size(0)
        va_loss = va_sum / len(t_va)
        scheduler.step(va_loss)

        history.append({"epoch": epoch, "train_loss": round(tr_loss, 6), "val_loss": round(va_loss, 6)})
        if va_loss < best_val_loss - 1e-6:
            best_val_loss = va_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info("PEMSTrafficLSTM [%s] early stop at epoch %d (best=%d)", ds_name, epoch, best_epoch)
                break

    elapsed = time.time() - t0
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    ckpt_dir = PROJECT_ROOT / pcfg["checkpoint_dir"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{ds_name.lower()}_lstm_best.pt"
    backup_existing_checkpoint(ckpt_path, logger)
    torch.save(
        {
            "model_name": f"PEMSTrafficLSTM_{ds_name}",
            "dataset": ds_name,
            "state_dict": best_state,
            "hyperparameters": {
                "input_size": F,
                "hidden_size": int(pcfg["hidden_size"]),
                "num_layers": int(pcfg["num_layers"]),
                "lookback_steps": lookback,
                "horizon_steps": horizon,
                "output_size": 1,
                "dropout": float(pcfg["dropout"]),
            },
            "scaler": {"mean": [float(v) for v in data["mean"]], "std": [float(v) for v in data["std"]]},
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "trained_at": datetime.now().isoformat(),
        },
        ckpt_path,
    )

    # Evaluate on held-out chronological test windows
    preds_list, trues_list, persist_list = [], [], []
    with torch.no_grad():
        for bx, by in test_loader:
            pred = model(bx.to(device)).cpu().numpy()  # (B, H, 1)
            preds_list.append(pred)
            trues_list.append(by.numpy())
            # Persistence: last observed flow repeated H times
            last_f = bx[:, -1:, 0:1].numpy()
            persist_list.append(np.repeat(last_f, horizon, axis=1))

    y_pred_raw = np.clip(np.concatenate(preds_list, axis=0) * flow_std + flow_mean, 0.0, None)
    y_true_raw = np.concatenate(trues_list, axis=0) * flow_std + flow_mean
    y_pers_raw = np.concatenate(persist_list, axis=0) * flow_std + flow_mean

    test_overall = regression_metrics(y_true_raw[:, :, 0], y_pred_raw[:, :, 0], mape_floor=10.0)
    pers_overall = regression_metrics(y_true_raw[:, :, 0], y_pers_raw[:, :, 0], mape_floor=10.0)
    by_horizon = {
        f"step_{h+1}_+{(h+1)*5}min": regression_metrics(y_true_raw[:, h, 0], y_pred_raw[:, h, 0], mape_floor=10.0)
        for h in range(horizon)
    }

    # Plot actual-vs-predicted for Sensor 0 across 1 day (288 steps = 24 hours) in Test split
    sensor_id = 0
    plot_len = min(288, te_s.shape[0] - lookback - horizon)
    s_xs = np.stack([te_s[t : t + lookback, sensor_id, :] for t in range(plot_len)], axis=0)
    s_true = np.array([te_raw[t + lookback, sensor_id, 0] for t in range(plot_len)], dtype=np.float32)
    with torch.no_grad():
        s_pred = model(torch.from_numpy(s_xs).to(device)).cpu().numpy()[:, 0, 0] * flow_std + flow_mean
    s_pred = np.clip(s_pred, 0.0, None)

    graphs_dir = PROJECT_ROOT / "outputs" / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.5, 4))
    hrs = np.arange(plot_len) * (5.0 / 60.0)
    ax.plot(hrs, s_true, label="Actual Sensor Flow (+5 min)", color="#0f172a", linewidth=1.8)
    ax.plot(hrs, s_pred, label="PEMSTrafficLSTM Predicted", color="#2563eb", linestyle="--", linewidth=1.6)
    ax.set_title(f"{ds_name} Independent Sensor Flow Forecast (Test Split, Sensor #{sensor_id}, 24h Window)")
    ax.set_xlabel("Hours in Test Split")
    ax.set_ylabel("Flow (Vehicles / 5 min)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(graphs_dir / f"pems_{ds_name.lower()}_actual_vs_predicted.png", dpi=140)
    plt.close(fig)

    logger.info(
        "PEMSTrafficLSTM [%s] done (%.1fs) | Test MAE=%.2f (Persist=%.2f), RMSE=%.2f, MAPE=%.2f%%",
        ds_name, elapsed, test_overall["mae"], pers_overall["mae"], test_overall["rmse"],
        test_overall["mape_pct"] if test_overall["mape_pct"] is not None else -1.0,
    )
    return {
        "dataset": ds_name,
        "sensors": int(N),
        "input_features": int(F),
        "checkpoint": str(ckpt_path.relative_to(PROJECT_ROOT).as_posix()),
        "elapsed_seconds": round(elapsed, 2),
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "test_windows_evaluated": int(len(t_te)),
        "test_metrics_flow": test_overall,
        "persistence_baseline_flow": pers_overall,
        "by_horizon": by_horizon,
        "sample_24h_sensor0": {
            "hours": [round(float(x), 3) for x in hrs[::4]],
            "actual": [round(float(x), 2) for x in s_true[::4]],
            "predicted": [round(float(x), 2) for x in s_pred[::4]],
        },
        "training_history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VideoTrafficLSTM and separate PEMSTrafficLSTM models.")
    parser.add_argument("--only", choices=["all", "video", "pems"], default="all")
    args = parser.parse_args()

    logger = setup_logging()
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "forecasting.yaml").read_text(encoding="utf-8"))
    proj_cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "project_config.yaml").read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Forecasting trainer starting | mode=%s | device=%s", args.only, device)

    if args.only in ("all", "video"):
        train_video_lstm(cfg, device, logger)

    if args.only in ("all", "pems"):
        pcfg = cfg["pems_lstm"]
        lookback = int(proj_cfg["pems_forecasting"]["lookback_steps"])
        horizon = int(proj_cfg["pems_forecasting"]["horizon_steps"])
        pems_results: Dict[str, Any] = {
            "model_name": "PEMSTrafficLSTM",
            "note": "Independent sensor-based forecasting benchmark; strictly separated from video-derived forecasting.",
            "device": str(device),
            "lookback_steps": lookback,
            "horizon_steps": horizon,
            "interval_minutes": int(proj_cfg["pems_forecasting"]["interval_minutes"]),
            "datasets": {},
        }
        for ds_name in pcfg["datasets"]:
            pems_results["datasets"][ds_name] = train_single_pems(ds_name, pcfg, lookback, horizon, device, logger)
        out_pems = PROJECT_ROOT / "outputs" / "reports" / "pems_forecasting_metrics.json"
        out_pems.parent.mkdir(parents=True, exist_ok=True)
        out_pems.write_text(json.dumps(pems_results, indent=2), encoding="utf-8")
        logger.info("Saved PEMS forecasting report -> %s", out_pems)


if __name__ == "__main__":
    main()
