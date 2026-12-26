# False-Positive Root-Cause Analysis (v0 → v1 → v2)

**Project:** CrossingRisk AI  
**Case Study:** `visaitech_clip_001_dashcam_ccby4.mp4` (`14.65 s`) + 18-scenario synthetic benchmark  

---

## 1. Root Causes Diagnosed in v1 (79 Events / 323.5 per min)

An SQLite forensic audit of the v1 run revealed **7 concrete algorithmic causes**—not simply a low detection confidence threshold:

| # | Root Cause in v1 | Direct Forensic Evidence | Fix Implemented in v2 |
| :---: | :--- | :--- | :--- |
| 1 | **Wide-ROI `TTCZ = 0.0 s` bug** | `compute_ttcz()` returned `0.0` whenever an object was already inside the default ROI. `15/15` Car↔Ped and `13/15` Heavy↔Ped events triggered with `ttcz_s=0.0`, receiving max `35/35` temporal points! | `compute_ttcz()` returns `None` when inside zone; `TTCZ` only fires when approaching from *outside* with convergence `≥30°` and capped at `24` pts. |
| 2 | **Detector-jitter "emergency swerves"** | `_check_maneuver()` ran on `≥4` frames with `18 px/s` floor. ±3 px jitter flipped heading `150–170°`, giving stationary carts `maneuver_flag=1` (+10 pts) and `risk_score=81.4 HIGH`! | Require `≥6 obs`, `≥0.6 s` span, `straightness ≥ 0.55`, and genuine half-window displacement (`≥10 px` / `0.5 m`) before flagging braking/swerving. |
| 3 | **Missing stationary-object model** | Parked trucks and roadside fruit/bread handcarts generated continuous conflict pairs against each other (`Truck #1 ↔ Truck #6`, `81.4 HIGH`) and passing cars. | Added `motion_state` classification (`moving`, `waiting_pedestrian`, `stationary_object`, `unknown`) using camera-compensated net displacement & straightness. |
| 4 | **Long-dwell parked vehicle `PET = 0.0 s`** | Static vehicles dwelling 5–14 s in a cell created `PET = 0.0 s` for every passing road user entering that cell. | `CrossingPETCalculator` skips vehicle dwell intervals `> 4.5 s`, closes previous cell departure timestamps, and uses a tighter `10×8` localized grid. |
| 5 | **Short fragmented ghost tracks** | `22/39` pedestrian tracks and `6/8` car tracks in v1 had `≤3` observations; `ByteTrack` spawned new IDs from low-confidence boxes. | Disabled low-confidence track spawning, added duplicate-overlap suppression (`IoU ≥ 0.45`), raised tracker `min_hits=2`, and required `obs_count ≥ 4` / `duration ≥ 0.35 s` before firing. |
| 6 | **ID-switch duplicate events & hijacking** | Cooldown only tracked `(idA, idB)`, so fragmented IDs re-triggered duplicate events. In synthetic `S4`, a `car` hijacked a vanished `motorcycle` ID. | Added spatial-temporal merging by `(sorted_classes, spatial_cell, merge_window_s=3.0s)` + class-compatibility gating & lost-track velocity damping in `vision/tracker.py`. |
| 7 | **Camera-motion mask & TTC overlap guards** | `compute_linear_ttc()` returned `0.05 s` whenever boxes overlapped even while diverging/parallel. Optical flow sampled blown-out white sky. | Added positive radial closing speed + parallel lane offset guards in `ttc_calculator.py`; optical flow masks clipped white sky / black bars and returns `(mag, dx, dy)` for trajectory compensation. |

---

## 2. Observed Result on Track B (`visaitech_clip_001`)

- Event count moved from **313 (v0) → 79 (v1) → 5 (v2 ByteTrack) / 4 (v2 OC-SORT)**.
- In the v2 ByteTrack funnel, **178 of 186 tracked spatial interactions** were suppressed by the stationary/non-converging motion rules before triggering a candidate conflict, and 3×3 cell merging consolidated 8 raw triggers into **5** candidate events (`20.5/min`).
- Track fragmentation dropped sharply (`39 → 23` unique pedestrians; `20 → 11` unique vehicles under ByteTrack).

---

## 3. Residual False-Positive & Domain-Shift Risks Observed in v2

1. **Non-vehicle object misclassified as `car`:** Event `evt_eee6887896` (`car #33 ↔ car #65`) stems from COCO YOLOX classifying a stationary roadside tarp/bag beside the handcart as `car` (`real_sample_top_event.png`). Domain-adapted India training (`UVH-26` + pedestrian fusion) is required to eliminate non-vehicle hallucinations.
2. **Perspective overlap on oblique roadside cameras:** In `evt_ff8ea00af4` (`ped #44 ↔ truck #6`), a vendor walking behind/beside a stationary bread cart looks close in 2D image depth, producing `TTC_img ≈ 0.63 s` without 3D depth or calibrated homography.
3. **Unreviewed status:** All 5 remaining ByteTrack events are **candidate conflicts** pending independent human review via [visaitech_clip001_human_review_sheet.csv](file:///c:/Users/Ankit/Desktop/New%20folder%20(2)/Road%20safety/CrossingRisk-AI/docs/research/visaitech_clip001_human_review_sheet.csv). Visually, `evt_1e67d0e2ec` (`#65` dark SUV passing close to standing `#40` pedestrian, merged from 2 detections) illustrates real Indian roadside lateral friction, though fixed-camera calibrated footage is needed to measure physical clearance.
