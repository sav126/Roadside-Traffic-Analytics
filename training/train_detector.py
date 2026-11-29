"""
YOLOv8s Fine-Tuning Script on UA-DETRAC (GPU/CPU).

Supports both:
  - O2 Baseline (`configs/detector_o2.yaml`)
  - O3 Adverse Candidate (`configs/detector_o3.yaml`)

Enforces:
  - Explicit CUDA verification before GPU training.
  - Explicit disclosure of pretrained initialization (`yolov8s.pt`).
  - Preservation of any prior valid checkpoint before overwriting `weights/detector/`.
  - Validation + Independent Test evaluation (`split='test'`) with real metrics,
    per-class AP (`car`, `van`, `bus`, `others`), FPS, latency, and peak VRAM logging.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "configs" / ".ultralytics"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import psutil
import torch
import yaml
from ultralytics import YOLO


def setup_logging(exp_id: str) -> logging.Logger:
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"train_detector_{exp_id}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_dir / f"train_detector_{exp_id}.log", mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def backup_existing_checkpoint(dst: Path, logger: logging.Logger) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        bdir = dst.parent / "backups"
        bdir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        bpath = bdir / f"{dst.stem}_{ts}{dst.suffix}"
        shutil.copy2(dst, bpath)
        logger.info("Preserved prior checkpoint -> %s", bpath)


def plot_yolo_results(results_csv: Path, out_png: Path, title: str) -> List[Dict[str, float]]:
    if not results_csv.exists():
        return []
    rows: List[Dict[str, float]] = []
    with open(results_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            cleaned = {}
            for k, v in r.items():
                if k is None:
                    continue
                try:
                    cleaned[k.strip()] = float(v.strip())
                except Exception:
                    pass
            if cleaned:
                rows.append(cleaned)
    if not rows:
        return []

    epochs = [r.get("epoch", i + 1) for i, r in enumerate(rows)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(epochs, [r.get("train/box_loss", 0) for r in rows], label="Train Box Loss")
    axes[0].plot(epochs, [r.get("val/box_loss", 0) for r in rows], label="Val Box Loss", linestyle="--")
    axes[0].plot(epochs, [r.get("train/cls_loss", 0) for r in rows], label="Train Cls Loss")
    axes[0].plot(epochs, [r.get("val/cls_loss", 0) for r in rows], label="Val Cls Loss", linestyle="--")
    axes[0].set_title(f"{title} — Losses")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [r.get("metrics/mAP50(B)", 0) for r in rows], label="Val mAP@0.5", linewidth=2)
    axes[1].plot(epochs, [r.get("metrics/mAP50-95(B)", 0) for r in rows], label="Val mAP@0.5:0.95", linewidth=2)
    axes[1].plot(epochs, [r.get("metrics/precision(B)", 0) for r in rows], label="Val Precision", linestyle="--")
    axes[1].plot(epochs, [r.get("metrics/recall(B)", 0) for r in rows], label="Val Recall", linestyle="--")
    axes[1].set_title(f"{title} — Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1.0)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    return rows


def extract_val_metrics(val_res: Any, class_names: Dict[int, str]) -> Dict[str, Any]:
    box = val_res.box
    per_class = {}
    ap50_arr = getattr(box, "ap50", [])
    ap_arr = getattr(box, "ap", [])
    p_arr = getattr(box, "p", [])
    r_arr = getattr(box, "r", [])
    for cid, cname in class_names.items():
        per_class[cname] = {
            "precision": round(float(p_arr[cid]), 4) if cid < len(p_arr) else None,
            "recall": round(float(r_arr[cid]), 4) if cid < len(r_arr) else None,
            "map50": round(float(ap50_arr[cid]), 4) if cid < len(ap50_arr) else None,
            "map50_95": round(float(ap_arr[cid]), 4) if cid < len(ap_arr) else None,
        }
    speed = getattr(val_res, "speed", {}) or {}
    infer_ms = float(speed.get("inference", 0.0))
    total_ms = float(speed.get("preprocess", 0.0)) + infer_ms + float(speed.get("postprocess", 0.0))
    return {
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "per_class": per_class,
        "speed_ms": {k: round(float(v), 2) for k, v in speed.items()},
        "inference_fps": round(1000.0 / infer_ms, 2) if infer_ms > 0 else None,
        "end_to_end_fps": round(1000.0 / total_ms, 2) if total_ms > 0 else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8s on UA-DETRAC.")
    parser.add_argument("--config", type=str, default="configs/detector_o2.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs from YAML.")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size from YAML.")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted run from last.pt.")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate saved checkpoint.")
    args = parser.parse_args()

    cfg_path = PROJECT_ROOT / args.config
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    exp_id = cfg["experiment_id"]
    tcfg = cfg["training"]
    acfg = cfg["augmentation"]
    logger = setup_logging(exp_id)

    data_yaml = PROJECT_ROOT / cfg["data_yaml"]
    if not data_yaml.exists():
        logger.error("Missing dataset YAML %s — run training/prepare_datasets.py first!", data_yaml)
        sys.exit(1)

    cuda_ok = torch.cuda.is_available()
    device = tcfg["device"] if cuda_ok else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
    vram_total_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2) if cuda_ok else 0.0
    logger.info("Detector training [%s] | PyTorch=%s | CUDA=%s (%s, %.2f GB)", exp_id, torch.__version__, cuda_ok, gpu_name, vram_total_gb)

    weights_dir = PROJECT_ROOT / "weights" / "detector"
    weights_dir.mkdir(parents=True, exist_ok=True)
    best_dst = weights_dir / f"{exp_id}_best.pt"
    last_dst = weights_dir / f"{exp_id}_last.pt"

    # Prefer local project checkpoint (e.g. stage-2 O3 init from O2) or local cached pretrained weights
    pretrained_name = cfg["pretrained_init"]
    project_rel_init = PROJECT_ROOT / pretrained_name
    local_pretrained = weights_dir / "pretrained" / pretrained_name
    if project_rel_init.exists():
        init_weights = str(project_rel_init)
    elif local_pretrained.exists():
        init_weights = str(local_pretrained)
    else:
        init_weights = pretrained_name

    project_dir = (PROJECT_ROOT / tcfg["project"]).resolve()
    run_name = tcfg["name"]
    run_dir = project_dir / run_name
    epochs = args.epochs if args.epochs is not None else int(tcfg["epochs"])
    batch = args.batch if args.batch is not None else int(tcfg["batch"])

    elapsed_train = 0.0
    peak_vram_mb = 0.0

    if not args.eval_only:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        t0 = time.time()
        if args.resume and (run_dir / "weights" / "last.pt").exists():
            logger.info("Resuming from %s", run_dir / "weights" / "last.pt")
            model = YOLO(str(run_dir / "weights" / "last.pt"))
            model.train(resume=True)
        else:
            logger.info(
                "Initializing YOLOv8s from pretrained '%s' (disclosed COCO init) -> fine-tuning on %s (epochs=%d, batch=%d, imgsz=%d, amp=%s)",
                init_weights, data_yaml.name, epochs, batch, int(tcfg["imgsz"]), bool(tcfg["amp"]),
            )
            model = YOLO(init_weights)
            train_kwargs: Dict[str, Any] = {
                "data": str(data_yaml),
                "epochs": epochs,
                "patience": int(tcfg["patience"]),
                "imgsz": int(tcfg["imgsz"]),
                "batch": batch,
                "nbs": int(tcfg.get("nbs", 32)),
                "optimizer": str(tcfg["optimizer"]),
                "lr0": float(tcfg["lr0"]),
                "lrf": float(tcfg["lrf"]),
                "weight_decay": float(tcfg["weight_decay"]),
                "cos_lr": bool(tcfg["cos_lr"]),
                "amp": bool(tcfg["amp"]),
                "cache": bool(tcfg["cache"]),
                "workers": int(tcfg["workers"]),
                "seed": int(tcfg["seed"]),
                "deterministic": bool(tcfg["deterministic"]),
                "device": device,
                "project": str(project_dir),
                "name": run_name,
                "exist_ok": True,
                "save": True,
                "save_period": int(tcfg.get("save_period", 5)),
                "plots": True,
                "verbose": True,
                # Augmentations
                "hsv_h": float(acfg.get("hsv_h", 0.015)),
                "hsv_s": float(acfg.get("hsv_s", 0.4)),
                "hsv_v": float(acfg.get("hsv_v", 0.3)),
                "degrees": float(acfg.get("degrees", 0.0)),
                "translate": float(acfg.get("translate", 0.1)),
                "scale": float(acfg.get("scale", 0.3)),
                "fliplr": float(acfg.get("fliplr", 0.5)),
                "mosaic": float(acfg.get("mosaic", 0.8)),
                "mixup": float(acfg.get("mixup", 0.0)),
                "erasing": float(acfg.get("erasing", 0.0)),
                "close_mosaic": int(acfg.get("close_mosaic", 8)),
            }
            model.train(**train_kwargs)

        elapsed_train = time.time() - t0
        if torch.cuda.is_available():
            peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)

        # Copy trained weights to canonical weights/detector/ with backup preservation
        src_best = run_dir / "weights" / "best.pt"
        src_last = run_dir / "weights" / "last.pt"
        if src_best.exists():
            backup_existing_checkpoint(best_dst, logger)
            shutil.copy2(src_best, best_dst)
            logger.info("Saved best detector checkpoint -> %s", best_dst)
        if src_last.exists():
            backup_existing_checkpoint(last_dst, logger)
            shutil.copy2(src_last, last_dst)

    if not best_dst.exists():
        logger.error("Expected checkpoint %s not found after training!", best_dst)
        sys.exit(1)

    # Evaluate best checkpoint on Val and untouched Independent Test sets
    eval_model = YOLO(str(best_dst))
    class_names = {0: "car", 1: "van", 2: "bus", 3: "others"}

    logger.info("Evaluating best checkpoint on Validation split...")
    val_res = eval_model.val(
        data=str(data_yaml),
        split="val",
        imgsz=int(tcfg["imgsz"]),
        batch=batch,
        device=device,
        workers=int(tcfg["workers"]),
        project=str(project_dir),
        name=f"{run_name}_val_eval",
        exist_ok=True,
        verbose=False,
    )
    val_metrics = extract_val_metrics(val_res, class_names)

    logger.info("Evaluating best checkpoint on untouched Independent Test split...")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    test_res = eval_model.val(
        data=str(data_yaml),
        split="test",
        imgsz=int(tcfg["imgsz"]),
        batch=batch,
        device=device,
        workers=int(tcfg["workers"]),
        project=str(project_dir),
        name=f"{run_name}_test_eval",
        exist_ok=True,
        verbose=False,
    )
    eval_peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0
    test_metrics = extract_val_metrics(test_res, class_names)

    # Plot curves from Ultralytics results.csv
    results_csv = run_dir / "results.csv"
    curve_png = PROJECT_ROOT / "outputs" / "graphs" / f"{exp_id}_training_curves.png"
    history_rows = plot_yolo_results(results_csv, curve_png, exp_id)

    report = {
        "experiment_id": exp_id,
        "description": cfg["description"],
        "pretrained_initialization": pretrained_name,
        "checkpoint_best": str(best_dst.relative_to(PROJECT_ROOT).as_posix()),
        "checkpoint_last": str(last_dst.relative_to(PROJECT_ROOT).as_posix()),
        "hardware": {
            "gpu": gpu_name,
            "vram_total_gb": vram_total_gb,
            "pytorch_version": torch.__version__,
            "cuda_available": cuda_ok,
            "cpu_percent": psutil.cpu_percent(interval=0.2),
            "ram_used_gb": round(psutil.virtual_memory().used / (1024 ** 3), 2),
        },
        "training_summary": {
            "epochs_configured": epochs,
            "epochs_completed": len(history_rows),
            "batch_size": batch,
            "imgsz": int(tcfg["imgsz"]),
            "optimizer": str(tcfg["optimizer"]),
            "amp": bool(tcfg["amp"]),
            "elapsed_seconds": round(elapsed_train, 2),
            "peak_train_vram_mb": peak_vram_mb,
            "peak_eval_vram_mb": eval_peak_vram_mb,
        },
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "training_history": history_rows,
        "completed_at": datetime.now().isoformat(),
    }

    report_path = PROJECT_ROOT / "outputs" / "reports" / f"detector_{exp_id}_metrics.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info(
        "[%s] DONE | Val mAP@0.5=%.4f, mAP@0.5:0.95=%.4f | Test P=%.4f, R=%.4f, mAP@0.5=%.4f, mAP@0.5:0.95=%.4f | FPS=%.1f",
        exp_id,
        val_metrics["map50"], val_metrics["map50_95"],
        test_metrics["precision"], test_metrics["recall"],
        test_metrics["map50"], test_metrics["map50_95"],
        test_metrics["inference_fps"] or 0.0,
    )


if __name__ == "__main__":
    main()
