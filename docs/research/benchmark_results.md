# Benchmark Results — v1 Baseline vs. v2 Refined Engine

**Measured Date:** December 25, 2026 (`docs/validation_metrics.json`, schema `2.0`)  
**Hardware:** AMD Ryzen 5 7530U (6C/12T), 7.7 GB RAM, Integrated Radeon Graphics (CPU-only, Python 3.13.7, OpenCV 4.10.0)  

> **Integrity Notice:** Track A (synthetic ground truth) and Track B (real South Asian public video) are strictly separated below. Raw video clips have no independent human-reviewed labels yet; real-world precision/recall are **unmeasured**.

---

## 1. Track A — Controlled Synthetic Ground-Truth Benchmark (18 Scenarios)

| Tracker | Scenarios | TP | FP | FN | Precision | Recall | F1 | Total Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ByteTrack (v2)** | 18 | **10** | **0** | **0** | **1.000** | **1.000** | **1.000** | 1,308.5 ms |
| **OC-SORT (v2)** | 18 | **10** | **0** | **0** | **1.000** | **1.000** | **1.000** | 1,285.5 ms |

*Notes:*
- All 6 positive scenarios (`P1`–`P6`), all 8 negative scenarios (`N1`–`N8`), and all 4 stress scenarios (`S1`–`S4`) matched ground truth with zero false positives and zero false negatives after adding class-compatibility gating to `vision/tracker.py` (which fixed a real `motorcycle → car` ID hijack initially caught in `S4` when the score was `P=0.90, R=0.90, F1=0.90`).
- **Legacy 2-event synthetic MP4 video (`synthetic_village_crossing_benchmark.mp4`):** Recalled both planted VRU crossing conflicts (`1.6–4.0s` Two-Wheeler↔Pedestrian, score `76.5`; `7.07–8.13s` Car↔Pedestrian, score `78.0`) plus 1 real opposing Car↔Two-Wheeler passing event (`5.2s`, score `69.2`) — reducing v1's 4 events to 3 merged windows (eliminating the trailing false pass).

---

## 2. Track B — Real South Asian Sample Video (`visaitech_clip_001_dashcam_ccby4.mp4`)

*Dataset: `visaitech/vehicle-mixed-traffic-detection` (CC BY 4.0) · 14.65 s · 147 sampled frames @ 8 FPS target · YOLOX-Tiny (`416×416`, `conf=0.35`).*

| Version / Tracker | Unique Peds | Unique Vehs | Tracked Interactions | Stationary Suppressed | Raw Triggers | Final Candidate Conflicts | Events / min | High / Med / Low | Eff. FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v0 (initial draft, ByteTrack)** | 42 | 25 | — | — | — | **313** | 1,281.9 | 159 / 145 / 9 | 6.66 |
| **v1 (NMS + rider filter + cell PET)** | 39 | 20 | — | — | — | **79** | 323.5 | 51 / 28 / 0 | 6.80 |
| **v2 (refined, ByteTrack)** | **23** | **11** | 186 | **178** | 8 | **5** | **20.5** | 4 / 1 / 0 | **6.61** |
| **v2 (refined, OC-SORT)** | **18** | **12** | 229 | **221** | 7 | **4** | **16.4** | 2 / 2 / 0 | **6.76** |

- **Reduction from v1 → v2 (ByteTrack):** `79 → 5` candidate conflict events (**−93.7%**); `313 → 5` from v0 (**−98.4%**).
- **Important Caveat:** Removed events are **NOT** automatically declared false positives without independent human review of the raw footage. Real-world precision and recall remain **unmeasured**.
- **Peak Python traced heap allocation (v2 ByteTrack real run):** **`8.22 MB`** (streaming frame loop; excludes OpenCV C++ DNN buffer overhead).
- **Raw warm CPU detector throughput (5-run median, 640×480 blank input):** `yolox_nano.onnx` = **11.0 FPS**, `yolox_tiny.onnx` = **6.7 FPS**.

### v2 ByteTrack Real-Clip Candidate Conflict Log (Unreviewed — Saved to Human-Review CSV)

| Event ID | Window (s) | Road Users & Motion States | Category | TTC_img* (s) | Score / Tier | Review Status |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| `evt_1e67d0e2ec` | 13.6–14.1 (m=2) | `pedestrian` (waiting) #40 ↔ `car` (moving) #65 | Crossing Path | 0.21* | 75.0 / HIGH | Unreviewed |
| `evt_ff8ea00af4` | 9.3–9.3 | `pedestrian` (moving) #44 ↔ `truck` (stationary) #6 | Crossing Path | 0.63* | 72.9 / HIGH | Unreviewed |
| `evt_1e0308c265` | 1.6–1.6 | `pedestrian` (moving) #9 ↔ `truck` (stationary) #6 | Head-On / Wrong-Way | 0.55* | 71.3 / HIGH | Unreviewed |
| `evt_1d3f6bc195` | 13.7–13.9 | `truck` (stationary) #6 ↔ `car` (moving) #65 | Crossing Path | 0.52* | 71.3 / HIGH | Unreviewed |
| `evt_eee6887896` | 13.6–13.6 | `car` (stationary) #33 ↔ `car` (moving) #65 | Crossing Path | 1.21* | 52.6 / MED | Unreviewed |

*\*`TTC_img` denotes uncalibrated image-space proxy approximation (not physically calibrated seconds/meters). Blank human-review sheet exported to [visaitech_clip001_human_review_sheet.csv](file:///c:/Users/Ankit/Desktop/New%20folder%20(2)/Road%20safety/CrossingRisk-AI/docs/research/visaitech_clip001_human_review_sheet.csv).*

*(Note: `evt_1e67d0e2ec` merged 2 fragmented detections across the 3×3 neighborhood merge window! Visual inspection of `real_sample_top_event.png` shows the dark SUV passing very close beside the standing pedestrian and vendor cart — plausible roadside lateral friction — while stationary `#33 car` appears to be a roadside tarp/bag misclassified by COCO YOLOX as `car`.)*
