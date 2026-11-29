# TrafficPulse — Roadside Video Traffic Volume Estimation & Short-Term Congestion Forecasting

An end-to-end computer vision, multi-object tracking, time-series forecasting, and full-stack traffic analytics platform built with **FastAPI**, **PyTorch**, **Ultralytics YOLOv8**, **OpenCV**, and **React + TypeScript**.

Upload roadside traffic videos (`.mp4` or `.avi`) to detect and track mixed vehicles, count directional crossings across a configurable full-frame virtual counting line, estimate traffic volume and congestion levels, generate synchronized annotated video playback and CSV exports, and inspect short-term forecasts alongside a separate highway corridor sensor forecasting module.

---

## Features

- **Mixed-Vehicle Detection (`YOLOv8s`)**: Detects and classifies `car`, `van`, `bus`, and `others` using fine-tuned detector checkpoints (baseline and adverse-condition variants, plus optional luminance-gated LAB-CLAHE + gamma low-light enhancement).
- **Persistent Multi-Object Tracking & Full-Frame Virtual-Line Counting**: Integrates ByteTrack / BoT-SORT tracking with hysteresis-based single-count-per-track logic, edge-safe crossings across the complete frame (`0.0` to `1.0`), bidirectional counting (`down`/`up` or `right`/`left`), and trajectory-based automatic or manual counting-line orientation (`auto`, `horizontal`, `vertical`).
- **Traffic Volume & Threshold Congestion Estimation**: Aggregates class-wise, directional, and total vehicle volume (`veh/min`), simultaneous vehicles in view, roadway depth distribution, and configurable threshold-based congestion levels (`Low`, `Moderate`, `High`).
- **Short-Term Video Forecasting (`VideoTrafficLSTM`)**: Forecasts near-term video traffic volume and active vehicle counts in **seconds** (`+2s`, `+4s`, `+6s`) from 2-second observed intervals, with an automatic insufficient-history guard when fewer than 6 intervals (`< 12s`) are available.
- **Separate Corridor Sensor Forecasting (`PEMSTrafficLSTM`)**: Independent loop-sensor forecasting service supporting **+5, +10, and +15 minute** forecasts across four highway corridor sensor networks (`PEMS03`, `PEMS04`, `PEMS07`, `PEMS08`). Strictly isolated from uploaded video forecasts.
- **Four-Page Interactive Web Application**:
  1. **Dashboard** — Traffic KPIs, vehicle breakdown chart, directional flow summary, and video job history with individual delete controls.
  2. **Video Analysis** — Drag-and-drop video upload, counting line orientation/position controls, live job progress & safe refresh, annotated MP4 playback, CSV downloads, and individual job deletion.
  3. **Traffic Analytics** — Interval volume vs. vehicles in view, vehicle classes over time, directional flow & road occupancy, roadway depth bars, and interval congestion timeline.
  4. **Forecasting** — Two separate views: **Corridor Sensor Forecast (+5, +10, +15 min)** and **Uploaded Video Forecast (+2s, +4s, +6s)**.

---

## Architecture

```text
User Browser (React + Vite + TypeScript + Tailwind + Recharts)
        │  REST API (Axios, VITE_API_BASE)
        ▼
FastAPI Backend (uvicorn, background ThreadPoolExecutor worker)
  ├── Video Ingestion & Validation (OpenCV)
  ├── Vehicle Detection & Tracking (YOLOv8s + ByteTrack / BoT-SORT)
  │     └── Optional Luminance-Gated LAB-CLAHE + Gamma Enhancer
  ├── Full-Frame Virtual-Line Counter & Perspective Zone Analyzer
  ├── VideoTrafficLSTM (2s intervals -> +2s, +4s, +6s) + Congestion Rules
  ├── Synchronized Annotated MP4 & CSV/JSON Artifact Export
  └── Isolated PEMSTrafficLSTM Service (5-min sensor intervals -> +5, +10, +15 min)
```

For architectural details, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Technology Stack

- **Machine Learning & Computer Vision:** Python 3.10+, PyTorch (optional CUDA GPU acceleration; CPU fallback supported), Ultralytics YOLOv8, OpenCV, NumPy, SciPy
- **Backend:** FastAPI, Uvicorn, Pydantic, PyYAML, Pytest
- **Frontend:** React 18, TypeScript, Vite, Tailwind CSS, Recharts, Lucide Icons, Axios

---

## Repository Structure

```text
.
├── backend/                  # FastAPI routers, Pydantic schemas, inference & job services
│   ├── api/                  # REST endpoints (videos, jobs, pems, health, models, etc.)
│   ├── models/               # PyTorch LSTM architectures & API schemas
│   ├── services/             # Detector/tracker analyzer, virtual line counter, forecasters, job manager
│   └── utils/                # Video validation & codec-safe I/O
├── frontend/                 # React + Vite + TypeScript 4-page web application
│   └── src/
│       ├── api/              # Axios client & TypeScript models
│       ├── components/       # Badges, ActiveVideoSelector, DeleteConfirmDialog
│       └── pages/            # Dashboard, VideoAnalysis, Analytics, Forecasting
├── configs/                  # YAML configs for detection, tracking, forecasting, thresholds
├── training/                 # Preprocessing and training scripts (optional retraining)
├── weights/                  # Inference checkpoints (see weights/README.md)
├── datasets/                 # Dataset instructions & deterministic sequence splits
├── tests/                    # Automated backend, counting, forecasting, and API tests
├── docs/                     # Architecture & operating documentation
├── .env.example              # Backend environment variable template
├── frontend/.env.example     # Frontend environment variable template
├── requirements.txt          # Python dependencies
├── run_website.bat           # Windows startup script (backend + frontend)
└── run_website.sh            # Linux/macOS startup script (backend + frontend)
```

---

## System Requirements

- **Python:** 3.10 or newer (tested on Python 3.12)
- **Node.js:** 18 or newer with `npm`
- **Git & Git LFS:** Required to download the bundled `.pt` model checkpoints tracked via `.gitattributes`
- **Acceleration:** An NVIDIA CUDA-capable GPU is recommended for fast video analysis and optional model retraining. **CUDA is optional** — the application falls back to CPU automatically, though frame-by-frame video processing will run significantly slower on CPU depending on video resolution and length.

---

## Installation

### 1. Clone the Repository (with Git LFS Enabled)
This repository tracks all seven `.pt` model checkpoints using **Git LFS** (`.gitattributes`). Install [Git LFS](https://git-lfs.com/) and enable it before cloning so the actual weight files are downloaded automatically:

```bash
git lfs install
git clone <your-repository-url>
cd <repository-folder>
```

If you cloned before installing Git LFS (so `.pt` files under `weights/` appear as tiny pointer files), install Git LFS and run:

```bash
git lfs install
git lfs pull
```

### 2. Backend Setup (Python)
Create and activate a virtual environment:

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Step 2a — Install PyTorch first** (choose CUDA if you have a compatible NVIDIA GPU, or CPU-only; see [pytorch.org](https://pytorch.org/get-started/locally/) for other CUDA versions):
```bash
# Option A: NVIDIA GPU with CUDA 12.4
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Option B: CPU-only (no NVIDIA GPU required)
pip install torch torchvision
```

**Step 2b — Install the remaining Python dependencies** (FastAPI, Ultralytics YOLOv8, `lapx` for ByteTrack/BoT-SORT tracking, OpenCV, NumPy, SciPy, and test tools):
```bash
pip install -r requirements.txt
```

Optionally copy `.env.example` to `.env` if you want to customize host, port, or CORS origins.

### 3. Frontend Setup (Node.js)
```bash
cd frontend
npm install
cd ..
```

Optionally copy `frontend/.env.example` to `frontend/.env` to configure `VITE_API_BASE` (defaults to `http://127.0.0.1:8000`).

### 4. Model Weights & Optional Datasets
- The seven inference checkpoints reside under `weights/` (see [weights/README.md](weights/README.md) for exact paths, sizes, and Git LFS / retraining instructions).
- Raw training datasets are not bundled. See [datasets/README.md](datasets/README.md) if you wish to retrain models or generate processed PEMS sensor tensors for the corridor sensor forecasting tab.

---

## Starting the Website

**Windows:**
```powershell
.\run_website.bat
```

**Linux / macOS:**
```bash
chmod +x run_website.sh
./run_website.sh
```

**Or manually in two terminals:**
```bash
# Terminal 1 (Backend API)
uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 (Frontend UI)
cd frontend && npm run dev
```

Open `http://localhost:5173` in your browser. Launching the backend runs **inference only** and never triggers model training automatically.

---

## Using the Application

### Video Upload & Analysis
1. Navigate to **Video Analysis** and upload an `.mp4` or `.avi` roadside traffic clip.
2. Select **Counting Line Orientation** (`Auto-Detect from Traffic Movement`, `Horizontal`, or `Vertical`), **Counting Line Position**, **Detection Sensitivity**, and **Counting Interval**.
3. Click **Analyze Video**. Use the **Refresh** button inside the **Active Job** card to update progress/results safely without restarting the job.
4. Watch or download the annotated `.mp4` video and export **Intervals CSV** or **Events CSV**.
5. To remove an individual completed or interrupted entry and its associated files, click the trash icon on that entry in the **Active Video** dropdown (or Dashboard history table) and confirm. Currently running jobs are protected until processing finishes.

### Traffic Analytics
Open **Traffic Analytics** to inspect interval volume (`veh/min`), simultaneous vehicles in view, vehicle class distribution (`Car`, `Van`, `Bus`, `Other`), directional flow, roadway depth activity, and the interval congestion timeline.

### Forecasting (Two Distinct Modes)
Open **Forecasting** to switch between two strictly separated forecasting sources:
- **Corridor Sensor Forecast (+5, +10, +15 min):** Uses `PEMSTrafficLSTM` models trained on 5-minute highway loop-sensor data (`PEMS03`, `PEMS04`, `PEMS07`, `PEMS08`). These sensor-based forecasts are **not derived from uploaded videos**.
- **Uploaded Video Forecast (+2s, +4s, +6s):** Uses `VideoTrafficLSTM` trained on 2-second video intervals derived directly from your uploaded video's measured counts and active vehicles. Videos shorter than 12 seconds (`< 6` intervals) trigger an explicit insufficient-history warning rather than fabricating predictions.

---

## Testing

Run the automated backend and service test suite from the repository root:
```bash
pytest -v
```

Run frontend TypeScript validation and production build checks:
```bash
cd frontend
npm run build
```

---

## Troubleshooting

- **Backend unreachable from frontend:** Verify the backend is running on `http://127.0.0.1:8000` (check `/api/health`) and confirm `VITE_API_BASE` in `frontend/.env` and `CORS_ORIGINS` in `.env` match your ports.
- **Slow video processing:** Ensure a CUDA-enabled PyTorch build is installed if you have an NVIDIA GPU (`python -c "import torch; print(torch.cuda.is_available())"`). On CPU, test with shorter clips first.
- **Uploaded `.avi` preview unavailable before processing:** Browsers generally do not decode raw `.avi` containers natively; click **Analyze Video** to generate a browser-playable H.264 annotated `.mp4`.
- **Corridor Sensor Forecast shows unavailable:** Corridor sensor forecasting requires locally processed PEMS `.npz` files under `datasets/processed/pems/` (see [datasets/README.md](datasets/README.md)).
- **Uploaded Video Forecast shows insufficient history:** Short clips under 12 seconds yield fewer than the 6 required 2-second lookback intervals; upload a longer continuous clip (`≥ 15s`).

---

## Known Limitations

- **No Calibrated Physical Speed:** Physical vehicle speed (`km/h`) and metric distances are intentionally **not** estimated because roadside CCTV clips lack camera calibration / homography matrices.
- **Vehicle Taxonomy & Motorcycles:** The bundled detectors were trained on UA-DETRAC's four annotated vehicle classes (`car`, `van`, `bus`, `others`), which do not include a dedicated motorcycle/two-wheeler class. Small distant objects (`< 32×32 px`) have lower recall than medium/large vehicles and are not relabeled as motorcycles.
- **Video vs. Multi-Minute Forecasting Horizons:** Short roadside video clips only support near-term second-level projections (`+2s`, `+4s`, `+6s`). Multi-minute (`+5`, `+10`, `+15 min`) forecasting is provided strictly via the separate highway loop-sensor (`PEMS`) models and requires multi-hour continuous observation history.
- **Congestion Classification:** Congestion states (`Low`, `Moderate`, `High`) use transparent, configurable volume/density/occupancy thresholds rather than a supervised speed-regime classifier and do not emit probabilistic confidence scores.
- **Research / Demonstration Scope:** Performance varies across camera angles, lighting, weather, occlusion, and video compression; validate thoroughly before any operational deployment.

---

## Dataset Acknowledgements & Licensing

This project's training pipelines and pretrained project checkpoints rely on publicly available academic traffic datasets (not redistributed in this repository):
- **UA-DETRAC:** Wen et al., *UA-DETRAC: A New Benchmark and Protocol for Multi-Object Detection and Tracking*, Computer Vision and Image Understanding (arXiv:1511.04136).
- **Caltrans PEMS (`PEMS03`, `PEMS04`, `PEMS07`, `PEMS08`):** California Department of Transportation Performance Measurement System freeway loop-detector benchmarks.
- **UCSD Highway Traffic Video Dataset:** Chan & Vasconcelos, *Probabilistic Kernels for the Classification of Auto-Regressive Visual Processes* (CVPR 2005).

Please consult each dataset's original license and terms of use before downloading or training on them.
