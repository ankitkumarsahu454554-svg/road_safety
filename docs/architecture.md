# System Architecture — CrossingRisk AI

## 1. High-Level Layered Design

CrossingRisk AI uses a modular, local-first Python architecture designed to run smoothly on an ordinary CPU laptop (6 cores, 8 GB RAM, no GPU, zero paid APIs, zero AGPL-3.0 runtime dependencies).

```mermaid
flowchart LR
    A["Road Video (MP4/AVI/MOV)"] --> B["Frame Processor & Camera Motion Guard"]
    B --> C["Object Detector (YOLOX ONNX / OpenCV DNN)"]
    C --> D["Multi-Object Tracker (ByteTrack / OC-SORT)"]
    D --> E["Calibration & Road-Plane Transform (Optional 4-pt Homography)"]
    E --> F["Trajectory Engine & Motion Estimator"]
    F --> G["Conflict Analysis (TTC / PET / TTCZ / Convergence / Proximity)"]
    G --> H["Explainable Risk Scorer & Event Classifier"]
    H --> I["SQLite Persistence & JSON Snapshots"]
    I --> J["Analytics & IRC Recommendation Engine"]
    J --> K["Streamlit UI (8 Modules)"]
    J --> L["Exports (Annotated MP4, CSV, PDF, JSON)"]
```

## 2. Package Responsibilities

| Layer | Directory | Responsibilities |
| :--- | :--- | :--- |
| **Config & Entrypoint** | `config.py`, `app.py` | Central paths, model registry, license metadata, class taxonomy, default thresholds, Streamlit routing & custom enterprise CSS theme. |
| **Frontend (UI)** | `frontend/` | 8 user-facing views: `dashboard.py`, `video_analysis.py`, `conflict_monitor.py`, `risk_analytics.py`, `risk_map.py`, `site_assessment.py`, `intervention_analysis.py`, `reports.py`. |
| **Backend Orchestration** | `backend/` | `session_manager.py` (state, cancellation flag, progress), `video_service.py` (upload validation, metadata probe, preview thumbnail, H.264/mp4v export), `analysis_orchestrator.py` (end-to-end streaming frame pipeline with incremental SQLite writes), `report_service.py` (coordinated CSV/JSON/PDF generation). |
| **Computer Vision** | `vision/` | `detector.py` (YOLOX-Nano / YOLOX-Tiny / YOLOX-S ONNX via `cv2.dnn` + `torchvision` SSDLite fallback + deterministic mock hook for unit tests), `tracker.py` (MIT-style ByteTrack two-stage association & OC-SORT observation-centric recovery), `frame_processor.py` (resize, letterbox, frame sampling, global camera-motion check, annotation renderer), `road_segmentation.py` (ROI crossing polygon & conflict-zone masks + optional static drivable corridor overlay), `calibration.py` (4-point planar homography `cv2.getPerspectiveTransform`, reprojection sanity check, explicit calibrated vs. image-space mode). |
| **Conflict Intelligence** | `intelligence/` | `trajectory_engine.py` (per-track history smoothing, Savitzky-Golay/EMA derivatives, heading), `motion_estimator.py` (speed, acceleration/deceleration, sudden maneuver proxy), `ttc_calculator.py` (projected linear TTC in calibrated meters or scale-invariant TTCZ / image-space TTC proxy), `pet_calculator.py` (zone-entry/exit Post-Encroachment Time using ground-point centroids & exact timestamps), `conflict_detector.py` (multi-cue pairwise interaction screening with cooldown deduplication), `risk_scorer.py` (transparent rule-based 0–100 screening index & Low/Medium/High bands), `event_classifier.py` (rule-based interaction typologies + optional scikit-learn RandomForest trained *only* when ≥20 human-verified labels exist), `explanation_engine.py` (human-readable factor breakdown for every event). |
| **Analytics & Policy** | `analytics/` | `temporal_analysis.py` (binning, peak windows, timelines), `spatial_analysis.py` (crossing-zone heatmaps, recurring hotspot grid), `exposure_analysis.py` (conflicts per 100 pedestrians / per 100 vehicles / per minute), `intervention_engine.py` (evidence-linked recommendations referencing IRC:103, IRC:99, IRC:SP:88, IRC:35, IRC:67), `comparison.py` (before-and-after site comparison with explicit non-causality caveats). |
| **Persistence** | `database/` | `db.py` (SQLite WAL connection helper), `models.py` (dataclasses & schema DDL), `repositories.py` (CRUD for `analyses`, `tracks_summary`, `conflict_events`, `human_reviews`, `site_assessments`, `calibration_profiles`). |
| **Reporting** | `reporting/` | `pdf_generator.py` (ReportLab multi-section Road Safety Screening Assessment PDF with embedded Matplotlib charts), `csv_exporter.py` (RFC-4180 CSV event ledger), `json_exporter.py` (structured reproducibility bundle). |

## 3. Licensing & Privacy Strategy

- **Runtime Detector:** Megvii YOLOX-Nano / YOLOX-Tiny (`Apache-2.0`) via OpenCV DNN (`Apache-2.0`). Fallback: torchvision `ssdlite320_mobilenet_v3_large` (`BSD-3-Clause`). **Zero AGPL-3.0 Ultralytics code in runtime.**
- **Tracker:** Clean-room Python implementation of ByteTrack (`MIT` algorithm) and OC-SORT (`MIT` algorithm) using `numpy` and `scipy`.
- **Storage & Privacy:** 100% local processing (no cloud uploads, no external API keys). Supports optional privacy-mode face/head region pixelation in exported annotated videos if field footage contains identifiable bystanders.

## 4. Resource Efficiency on CPU Laptops (7.7 GB RAM target)

- Frame-by-frame streaming generator (never loads full video into RAM).
- Configurable frame stride (`sample_fps`, default 5–10 FPS for conflict screening) and inference resolution (`416×416` for YOLOX-Nano/Tiny).
- SQLite incremental commits per batch of frames so long videos do not lose state or bloat memory.
- Compact track history sliding window (last 60 sampled observations per active track).
- Graceful exception handling for corrupt codecs, zero-frame clips, missing weights (auto-fallback), and user cancellation.
