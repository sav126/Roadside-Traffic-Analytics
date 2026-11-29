"""
End-to-End Training Pipeline Orchestrator (`training/train_all.py`).

Executes stages in dependency order with input/dependency validation and resume support:
  1. Dataset preparation & validation (`prepare_datasets.py`)
  2. Video-derived & PEMS LSTM forecasting (`train_forecasting.py`)
  3. O2 Baseline YOLOv8s detector (`train_detector.py --config configs/detector_o2.yaml`)
  4. Optional O3 Adverse YOLOv8s detector (`train_detector.py --config configs/detector_o3.yaml`)
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def setup_logging() -> logging.Logger:
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("train_all")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_dir / "train_all.log", mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def run_stage(name: str, cmd: List[str], logger: logging.Logger) -> dict:
    logger.info("=== STAGE START: %s ===", name)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    elapsed = round(time.time() - t0, 2)
    status = "PASS" if proc.returncode == 0 else "FAIL"
    logger.info("=== STAGE %s: %s (%.1fs, rc=%d) ===", status, name, elapsed, proc.returncode)
    return {"stage": name, "status": status, "return_code": proc.returncode, "elapsed_seconds": elapsed}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full traffic analytics training pipeline.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip stages whose output checkpoints/manifests already exist.")
    parser.add_argument("--include-o3", action="store_true", help="Also run O3 adverse-condition detector training.")
    parser.add_argument("--resume-detector", action="store_true", help="Pass --resume to detector training.")
    args = parser.parse_args()

    logger = setup_logging()
    py = sys.executable

    # Verify core raw inputs exist
    for req in ["datasets/raw/ua_detrac", "datasets/raw/pems", "datasets/raw/highway_videos"]:
        if not (PROJECT_ROOT / req).exists():
            logger.error("Required raw dataset directory missing: %s. Aborting pipeline.", req)
            sys.exit(1)

    results = []

    # Stage 1: Dataset preparation
    p2_report = PROJECT_ROOT / "outputs" / "reports" / "_validation_report.json"
    if args.skip_existing and p2_report.exists():
        logger.info("Skipping Stage 1 (prepare_datasets) — already validated.")
        results.append({"stage": "prepare_datasets", "status": "SKIPPED"})
    else:
        r = run_stage("prepare_datasets", [py, "-u", "training/prepare_datasets.py"], logger)
        results.append(r)
        if r["status"] != "PASS":
            sys.exit(1)

    # Stage 2: Video & PEMS LSTM Forecasting
    v_ckpt = PROJECT_ROOT / "weights" / "forecasting" / "video_lstm_best.pt"
    p_report = PROJECT_ROOT / "outputs" / "reports" / "pems_forecasting_metrics.json"
    if args.skip_existing and v_ckpt.exists() and p_report.exists():
        logger.info("Skipping Stage 2 (train_forecasting) — checkpoints & reports exist.")
        results.append({"stage": "train_forecasting", "status": "SKIPPED"})
    else:
        r = run_stage("train_forecasting", [py, "-u", "training/train_forecasting.py", "--only", "all"], logger)
        results.append(r)
        if r["status"] != "PASS":
            sys.exit(1)

    # Stage 3: O2 Baseline Detector
    o2_ckpt = PROJECT_ROOT / "weights" / "detector" / "o2_baseline_yolov8s_best.pt"
    if args.skip_existing and o2_ckpt.exists():
        logger.info("Skipping Stage 3 (detector_o2) — checkpoint exists.")
        results.append({"stage": "detector_o2", "status": "SKIPPED"})
    else:
        cmd = [py, "-u", "training/train_detector.py", "--config", "configs/detector_o2.yaml"]
        if args.resume_detector:
            cmd.append("--resume")
        r = run_stage("detector_o2", cmd, logger)
        results.append(r)
        if r["status"] != "PASS":
            sys.exit(1)

    # Stage 4: Optional O3 Adverse Detector
    if args.include_o3:
        o3_ckpt = PROJECT_ROOT / "weights" / "detector" / "o3_adverse_yolov8s_best.pt"
        if args.skip_existing and o3_ckpt.exists():
            logger.info("Skipping Stage 4 (detector_o3) — checkpoint exists.")
            results.append({"stage": "detector_o3", "status": "SKIPPED"})
        else:
            cmd = [py, "-u", "training/train_detector.py", "--config", "configs/detector_o3.yaml"]
            if args.resume_detector:
                cmd.append("--resume")
            r = run_stage("detector_o3", cmd, logger)
            results.append(r)
            if r["status"] != "PASS":
                sys.exit(1)

    summary = {"completed_at": datetime.now().isoformat(), "stages": results}
    out = PROJECT_ROOT / "outputs" / "reports" / "train_all_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Training orchestration complete -> %s", out)


if __name__ == "__main__":
    main()
