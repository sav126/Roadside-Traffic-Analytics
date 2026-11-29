# Trained Inference Checkpoints

This directory contains the seven inference checkpoints required by the backend services:

| Checkpoint Path | Model Role | Approximate Size |
|---|---|---:|
| `weights/detector/o2_baseline_yolov8s_best.pt` | Baseline 4-class YOLOv8s detector (`car`, `van`, `bus`, `others`) | ~21.5 MiB |
| `weights/detector/o3_adverse_yolov8s_best.pt` | Adverse-condition fine-tuned YOLOv8s detector | ~21.5 MiB |
| `weights/forecasting/video_lstm_best.pt` | `VideoTrafficLSTM` (2-second bins, +2s/+4s/+6s horizon) | ~0.21 MiB |
| `weights/forecasting/pems/pems03_lstm_best.pt` | `PEMSTrafficLSTM` for Corridor 03 (+5/+10/+15 min) | ~0.21 MiB |
| `weights/forecasting/pems/pems04_lstm_best.pt` | `PEMSTrafficLSTM` for Corridor 04 (+5/+10/+15 min) | ~0.21 MiB |
| `weights/forecasting/pems/pems07_lstm_best.pt` | `PEMSTrafficLSTM` for Corridor 07 (+5/+10/+15 min) | ~0.21 MiB |
| `weights/forecasting/pems/pems08_lstm_best.pt` | `PEMSTrafficLSTM` for Corridor 08 (+5/+10/+15 min) | ~0.21 MiB |

## Git LFS & Distribution Notes

- All seven `.pt` checkpoint files are tracked via **Git LFS** in `.gitattributes` (`*.pt filter=lfs diff=lfs merge=lfs -text`). Total weight storage is approximately **44 MiB**, and every individual checkpoint is under **25 MiB**.
- **For maintainers publishing this repository:** Run `git lfs install` **before** running `git add` and `git commit` so all seven `.pt` files are stored as LFS objects.
- **For users cloning this repository:** Install Git LFS and run `git lfs install` before `git clone <your-repository-url>` (or run `git lfs pull` after cloning) so the actual weight binaries are downloaded instead of pointer files.
- Intermediate training weights (`*_last.pt`), pretrained base weights, and backup snapshots are excluded.

## Reproducing Weights From Scratch

If you obtain the original datasets (see `datasets/README.md`), you can retrain all checkpoints from scratch:

```bash
python training/prepare_datasets.py
python training/train_all.py
python training/train_detector.py --config configs/detector_o3.yaml
```
