# Datasets Setup

Raw and processed training datasets are excluded from this repository due to file size and third-party dataset licensing.

## Running the Web Application (Inference Only)

- **Video Analysis, Traffic Analytics, and Uploaded Video Forecasting** work out of the box with any user-supplied `.mp4` or `.avi` roadside traffic video using the included checkpoints in `weights/`. No training datasets are required.
- **Corridor Sensor Forecasting (PEMS +5, +10, +15 min)** requires processed PEMS `.npz` sensor tensors under `datasets/processed/pems/` (generated from the Caltrans PEMS datasets below). If those files are not present locally, the corridor forecasting endpoint returns a clear unavailable message without fabricating predictions.

## Optional: Setting Up Datasets for Training or PEMS Sensor Forecasting

Place original datasets (read-only) under `datasets/raw/`:

1. **UA-DETRAC** (`datasets/raw/ua_detrac/`): Roadside CCTV image sequences and XML annotations (`car`, `van`, `bus`, `others`).
2. **Caltrans PEMS** (`datasets/raw/pems/`): `PEMS03`, `PEMS04`, `PEMS07`, and `PEMS08` 5-minute traffic loop-sensor archives.
3. **UCSD Highway Traffic Videos** (`datasets/raw/highway_videos/`): Optional highway CCTV `.avi` clips for qualitative testing.

Deterministic sequence-level split definitions are provided in `datasets/splits/ua_detrac_splits.json`. Run the preprocessing script to prepare YOLO labels, video time series, and PEMS tensors:

```bash
python training/prepare_datasets.py
```
