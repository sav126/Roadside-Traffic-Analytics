# System Architecture — TrafficPulse

This document describes the modular software and machine learning architecture of the roadside video traffic analytics and congestion forecasting platform.

---

## 1. High-Level Pipeline

1. **Video Ingestion (`backend/utils/video_io.py`, `backend/api/videos.py`)**
   - Accepts `.mp4` and `.avi` uploads, validates container integrity and readable frames via OpenCV, extracts resolution/FPS/duration metadata, and stores files under `outputs/uploads/` keyed by unique `video_id`.
2. **Detection, Tracking & Optional Low-Light Enhancement (`backend/services/video_analyzer.py`, `backend/services/adverse_enhancer.py`)**
   - Streams video frames sequentially to keep memory usage bounded.
   - Optionally runs luminance-gated LAB L-channel CLAHE + LUT gamma brightening (`AdaptiveAdverseEnhancer`) when mean frame luminance drops below the configured dark-scene threshold (`85.0`).
   - Runs fine-tuned 4-class YOLOv8s (`car`, `van`, `bus`, `others`) coupled with persistent multi-object tracking (`ByteTrack` or `BoT-SORT`).
3. **Full-Frame Virtual-Line Counting & Perspective Zones (`backend/services/line_counter.py`, `backend/services/perspective.py`)**
   - Supports configurable full-frame horizontal (`x = 0.0..1.0`) and vertical (`y = 0.0..1.0`) counting lines with edge-safe segment projection, hysteresis, and single-count-per-track deduplication.
   - Supports trajectory-based automatic orientation detection (`auto`) as well as manual `horizontal` / `vertical` selection and line position control.
   - Segments detections into far, mid, and near roadway depth zones without claiming uncalibrated metric distances or physical speed (`km/h`).
4. **Video-Derived Short-Term Forecasting & Congestion Estimation (`backend/services/forecaster_video.py`, `backend/services/congestion.py`, `backend/models/lstm_models.py`)**
   - Aggregates 2-second interval features (`total_crossings`, per-class counts, directional counts, active vehicles, bounding-box occupancy).
   - Feeds the latest 6 intervals (`12s`) into `VideoTrafficLSTM` (2-layer residual LSTM) to forecast `+2s`, `+4s`, and `+6s`. Enforces an explicit insufficient-history guard whenever `< 6` intervals exist.
   - Categorizes observed and predicted traffic states into `Low`, `Moderate`, or `High` via configurable rules in `configs/congestion_thresholds.yaml`.
5. **Isolated Highway Corridor Sensor Forecasting (`backend/services/forecaster_pems.py`, `backend/api/pems.py`)**
   - Completely separate from uploaded video analysis.
   - Loads independent `PEMSTrafficLSTM` models (`PEMS03`, `PEMS04`, `PEMS07`, `PEMS08`) operating on 5-minute sensor intervals (60-minute lookback → `+5`, `+10`, and `+15` minute horizons).
6. **Background Job Orchestration & Safe Deletion (`backend/services/job_manager.py`, `backend/api/jobs.py`)**
   - Executes video analysis asynchronously in a single worker thread with JSON-persisted progress state (`outputs/predictions/jobs/<job_id>/job_state.json`) and automatic interrupted-job recovery on restart.
   - Provides `DELETE /api/jobs/{job_id}` with strict ID validation, resolved-path containment, running-job protection (`HTTP 409`), and shared-upload reference checking.
7. **Four-Page React Frontend (`frontend/src/`)**
   - **Dashboard** (`DashboardPage.tsx`), **Video Analysis** (`VideoAnalysisPage.tsx`), **Traffic Analytics** (`AnalyticsPage.tsx`), and **Forecasting** (`ForecastingPage.tsx`), connected to FastAPI via `frontend/src/api/client.ts` (`VITE_API_BASE`).

---

## 2. Configuration Files (`configs/`)

- `configs/project_config.yaml` — Default paths, counting settings, forecasting horizons, and congestion defaults.
- `configs/tracking_counting.yaml` — Counting line defaults, hysteresis, tracker options, and output codecs.
- `configs/congestion_thresholds.yaml` — Configurable `Low` / `Moderate` / `High` congestion rules.
- `configs/detector_o2.yaml` & `configs/detector_o3.yaml` — Baseline and adverse-condition detector training/inference configs.
- `configs/forecasting.yaml` — `VideoTrafficLSTM` and `PEMSTrafficLSTM` hyperparameters.
- `configs/ua_detrac.yaml` & `configs/ua_detrac_o3.yaml` — Relative YOLO dataset descriptors for optional retraining.
