# Operating Guide — TrafficPulse

This guide covers setup, running the web platform, optional model retraining, and troubleshooting on a fresh machine.

---

## 1. Environment Setup

1. Ensure [Git LFS](https://git-lfs.com/) is installed before cloning (`git lfs install`, then `git clone <your-repository-url>`). If you cloned without Git LFS enabled, run `git lfs pull` to download the seven `.pt` checkpoints under `weights/`.
2. Create and activate a Python 3.10+ virtual environment (`.venv`):
   ```powershell
   # Windows (PowerShell)
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   ```bash
   # Linux / macOS
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. Install **PyTorch first** (CUDA build for optional NVIDIA GPU acceleration, or CPU-only build if no CUDA GPU is available):
   ```bash
   # Optional CUDA GPU build (example for CUDA 12.4):
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   # Or CPU-only:
   pip install torch torchvision
   ```
4. Install the remaining Python dependencies (includes FastAPI, Ultralytics YOLOv8, `lapx` for ByteTrack/BoT-SORT tracking, OpenCV, NumPy, SciPy, and Pytest):
   ```bash
   pip install -r requirements.txt
   ```
5. Install frontend dependencies:
   ```bash
   cd frontend && npm install && cd ..
   ```
6. (Optional) Copy `.env.example` to `.env` and `frontend/.env.example` to `frontend/.env` to customize ports or CORS origins.

---

## 2. Running the Application

- **Windows:** Run `run_website.bat`.
- **Linux / macOS:** Run `./run_website.sh`.
- **Manual:**
  ```bash
  # Terminal 1 — Backend
  uvicorn backend.main:app --host 127.0.0.1 --port 8000

  # Terminal 2 — Frontend
  cd frontend && npm run dev
  ```
- Open `http://localhost:5173`. The backend serves inference endpoints only and never starts training automatically.

---

## 3. Model Weights & Optional Datasets

- Inference checkpoints are located in `weights/` (see `weights/README.md`).
- **Video Analysis**, **Traffic Analytics**, and **Uploaded Video Forecasting** require only the checkpoints in `weights/` and a user-uploaded `.mp4`/`.avi` video.
- **Corridor Sensor Forecasting (PEMS)** additionally requires processed PEMS `.npz` files under `datasets/processed/pems/` generated from Caltrans PEMS archives via `python training/prepare_datasets.py` (see `datasets/README.md`).

---

## 4. Managing Video History & Job Deletion

- Click the **Active Video** dropdown in the header (or view the **Recent Video Analyses** table on Dashboard) to switch between analyzed videos.
- Click the small trash icon beside any completed or interrupted entry to open the confirmation dialog and permanently delete that job's metadata, annotated video, and unshared uploaded video.
- Jobs currently in `running` or `queued` state cannot be deleted until processing finishes.
- If the backend restarts mid-job, unfinished jobs are marked `interrupted` on startup and can be retried or deleted cleanly.

---

## 5. Verification Commands

```bash
# Backend & service tests (portable, no raw datasets required)
pytest -v

# Frontend type-check & production build
cd frontend && npm run build
```
