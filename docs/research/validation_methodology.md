# Validation Methodology — Dual-Track Evaluation Framework

**Project:** CrossingRisk AI  
**Updated:** December 2026  

CrossingRisk AI enforces a strict separation between **Track A (controlled synthetic validation)** and **Track B (real-world mixed-traffic sample validation)**. Results from the two tracks are **never merged** into a single headline accuracy figure.

---

## Track A — Controlled Synthetic Ground-Truth Validation

**Purpose:** Deterministically verify mathematical correctness, tracking class-compatibility, stationary-object suppression, waiting-pedestrian retention, camera-motion compensation, TTC/PET edge cases, and event merging across track ID switches.

- **Suite (`scripts/expanded_benchmark.py`):** 18 scripted scenarios at 640×360 resolution:
  - **6 Positive Scenarios (`P1`–`P6`):** pedestrian crossing motorcycle, car, and bus; two-wheeler approaching waiting pedestrian; vehicle sharp braking near pedestrian; short-PET sequential crossing.
  - **8 Negative Scenarios (`N1`–`N8`):** safe roadside pedestrian, jittery stationary roadside vendor + passing motorcycles, parked truck + passing car, parallel same-direction vehicles, opposite non-crossing vehicles, footpath pedestrian, calibrated road-plane separation, flickering fragmented stationary vendor.
  - **4 Stress Scenarios (`S1`–`S4`):** partial occlusion with low-confidence recovery, panning/moving camera over stationary vendor (`+3.5 px/frame`), low frame rate (`5 FPS`), multi-user crossing with 2 conflicts + 1 parked truck.
- **Event Matching Rule:** Greedy class-pair matching requiring identical sorted road-user classes and ground-truth conflict time falling within `[event.start_time_s - tol_s, event.end_time_s + tol_s]` (`tol_s = 1.6–1.9 s`).
- **Metrics Reported:** True Positives (TP), False Positives (FP), False Negatives (FN), Precision, Recall, F1, stationary suppressions, runtime (ms).
- **Explicit Limit:** Synthetic scores validate *downstream logic only* — they do **not** measure real-world YOLOX detection recall, lighting/weather robustness, or real-world village-crossing precision.

---

## Track B — Real South Asian Mixed-Traffic Validation

**Asset:** `assets/sample_videos/visaitech_clip_001_dashcam_ccby4.mp4` (`640×480`, `20.0 fps` header, `293 frames`, `14.65 s` header duration).  
**Provenance:** Visaitech Mixed-Traffic Vehicle Detection Dataset v0.1 (`visaitech/vehicle-mixed-traffic-detection`), **CC BY 4.0**. Anonymized dashcam clip (faces/plates pixelated, top timestamp band blacked out). Inspection confirmed frame 0 has auto-exposure white washout, after which the ego vehicle is **stationary/slow** beside roadside fruit/bread pushcarts under a flyover (median background flow `0.52 px/step`).

Track B explicitly distinguishes four separate evaluation layers:
1. **Object Detection:** Pretrained Apache-2.0 YOLOX-Tiny (`416×416`, `conf=0.35`). **Detection mAP on this clip is unmeasured** (no per-frame ground truth for raw video clips in v0.1).
2. **Multi-Object Tracking:** Unique pedestrian/vehicle track counts and fragmentation comparison between ByteTrack and OC-SORT.
3. **Conflict-Event Screening Funnel:** `Tracked interactions → Stationary/non-converging suppressed → Raw candidate triggers → Merged candidate conflicts → Events/min`.
4. **Human-Verified Event Performance:** Generated blank review worksheet (`docs/research/visaitech_clip001_human_review_sheet.csv`) with exact evidence snapshots (`storage/event_snapshots/<analysis_id>/<event_id>.png`) and four permitted labels:
   - `Genuine conflict`
   - `False positive`
   - `Uncertain`
   - `Insufficient video evidence`
   **Because independent human review has not yet been completed, real-world precision and recall are explicitly marked `unmeasured`.**

---

## Supervised ML Readiness Protocol (Future Phase)

The optional Random Forest refiner (`intelligence/event_classifier.py`) remains **strictly locked** until sufficient human-verified labels exist in SQLite:
- **Minimum gate:** ≥20 reviewed events covering both `genuine_conflict` and `false_positive` (recommended ≥200–500 multi-site events for defensible generalization).
- **Class imbalance handling:** Report precision, recall, PR-AUC, and F1 per class (never raw accuracy); use `class_weight="balanced"` and stratified site-grouped cross-validation (train on sites A–D, test on unseen site E).
- **Inter-annotator agreement:** Have ≥2 independent reviewers label a 50-event overlap subset and compute **Cohen's kappa** (`κ ≥ 0.70` target) before treating labels as gold training ground truth.
- **Candidate future models:** Regularized Random Forest, Gradient Boosted Trees (XGBoost / LightGBM / `HistGradientBoostingClassifier`) trained on calibrated temporal/kinematic/exposure features alongside site context.

---

## Reproducibility Command

```powershell
cd "c:\Users\Ankit\Desktop\New folder (2)\Road safety\CrossingRisk-AI"
python scripts/run_validation.py
python -m pytest -v
```
