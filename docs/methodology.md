# Scientific Methodology — CrossingRisk AI

## 1. End-to-End 10-Stage Pipeline

1. **Video Acquisition & Validation** — Decode MP4/AVI/MOV, inspect FPS, duration, resolution, frame count, and data-source provenance tag (`field_fixed_cctv`, `public_sample_dashcam`, or `synthetic_benchmark`).
2. **Camera Motion Screening** — Estimate sparse optical-flow (Lucas-Kanade) median background displacement across sampled frame pairs to detect moving/handheld cameras. Static-zone metrics carry a warning flag whenever camera motion exceeds threshold.
3. **Object Detection** — YOLOX-Tiny / YOLOX-Nano (`416×416`, Apache-2.0) maps COCO classes to CrossingRisk AI's canonical taxonomy:
   - `pedestrian` (COCO 0: `person`)
   - `bicycle` (COCO 1: `bicycle`)
   - `motorcycle` (COCO 3: `motorcycle`) — grouped as `two_wheeler` (with `bicycle` flagged separately for NMT exposure)
   - `car` (COCO 2: `car`)
   - `bus` (COCO 5: `bus`)
   - `truck` (COCO 7: `truck`)
   - `three_wheeler` — **explicitly documented as unavailable in COCO weights**; supported in taxonomy for future fine-tuned UVH-26/Visaitech adapters.
4. **Multi-Object Tracking** — Assign persistent IDs via:
   - **ByteTrack (default):** Two-stage IoU + Hungarian matching (high-confidence detections first, then low-confidence recovery for occluded VRUs) with constant-velocity Kalman smoothing.
   - **OC-SORT (optional):** Adds observation-centric velocity direction consistency (momentum cost) and virtual-trajectory recovery after occlusion gaps to resist drift during motorcycle swerving.
5. **Ground-Contact Point & Optional Calibration** — Use bottom-center of bounding box `( (x1+x2)/2, y2 )` as the road-plane contact point (much more accurate for ground distance than bbox center).
   - **Mode A — Calibrated Road-Plane (`is_calibrated = True`):** User marks ≥4 non-collinear road-plane reference points (e.g., lane corners, zebra-crossing corners) and enters real-world width `W` (m) and length `L` (m). OpenCV computes homography `H` (`cv2.getPerspectiveTransform`), projects points into top-down metric coordinates `(X_m, Y_m)`, verifies Jacobian/aspect sanity, and computes physical distances (m), speeds (m/s, km/h), TTC (s), PET (s), and deceleration (m/s²).
   - **Mode B — Uncalibrated Image-Space (`is_calibrated = False`, default):** Refuses to compute physical speed (km/h) or metric distance (m). Reports explicitly tagged **image-space / temporal** measures:
     - Frame-timestamp **PET (s)** across the user-defined crossing polygon (scale-invariant for a static camera!).
     - **Time-to-Conflict-Zone (TTCZ, s):** `d_px / v_px` toward the crossing ROI boundary (unit `px / (px/s) = s` — scale-invariant along a constant-depth ray, though perspective affects curved/approaching paths, explicitly labeled *uncalibrated approximation*).
     - **Normalized Proximity (`d_norm`):** Center-to-center or contact-point distance divided by the larger object's characteristic bbox diagonal/height (dimensionless ratio).
     - **Image-Space TTC Proxy (`TTC_img`, s):** Closest-point-of-approach (CPA) temporal projection in normalized pixel velocity vectors (flagged as *uncalibrated approximation*).
6. **Trajectory Smoothing & Kinematics** — Apply exponential moving average / sliding regression over consecutive valid track points to suppress 1–2 px detector jitter before deriving velocity vectors, heading angle, and sudden speed/heading change proxies (braking/swerving cues).
7. **Conflict Event Identification** — For every active pair `(A, B)` where at least one user is a VRU (`pedestrian`, `bicycle`, `motorcycle`) or both are inside/approaching the crossing ROI:
   - Check crossing-zone **PET** (`|t_enter(B) - t_exit(A)|` ≤ 4.0 s, or simultaneous overlap = `0.0 s` critical encroachment).
   - Check linear projected **TTC / TTC_img** (`0 < TTC ≤ 3.5 s` and projected miss distance below collision envelope).
   - Check **TTCZ** convergence (both users closing toward the ROI simultaneously within 3.5 s).
   - Check **sudden maneuver + close proximity** (sharp heading change ≥25° or velocity drop ≥35% while `d_norm ≤ 2.2`).
   - Deduplicate repeated detections for the same track pair within a configurable cooldown window (default 3.0 s), retaining the *peak-severity* timestamp and full metric trace.
8. **Interpretable Risk Screening Score (0–100)** — Explicitly a *screening indicator* (NOT a calibrated crash probability):

   $$\text{Score} = \text{clip}\!\Big(w_t S_{\text{temporal}} + w_c S_{\text{convergence}} + w_p S_{\text{proximity}} + w_v S_{\text{VRU}} + w_m S_{\text{maneuver}} + w_r S_{\text{recurrence}},\; 0,\; 100\Big) \times Q_{\text{obs}}$$

   Default transparent weights:
   - **Temporal separation (`S_temporal`, max 35 pts):** Based on `min(TTC, PET)` (stronger score for `< 1.0 s`, graded decay up to `4.0 s`).
   - **Trajectory convergence (`S_convergence`, max 15 pts):** Crossing/head-on/oblique angle alignment (peak for 60°–120° crossing angles and closing range rate).
   - **Relative proximity (`S_proximity`, max 15 pts):** Physical clearance (`m` when calibrated) or `d_norm` (when uncalibrated).
   - **VRU & mass asymmetry (`S_VRU`, max 15 pts):** Highest for `pedestrian ↔ heavy vehicle (bus/truck)`, then `pedestrian ↔ car/two-wheeler`, `bicycle ↔ motor vehicle`, `two-wheeler ↔ heavy vehicle`.
   - **Sudden maneuver proxy (`S_maneuver`, max 10 pts):** Braking/deceleration or abrupt swerve cue.
   - **Spatial recurrence bonus (`S_recurrence`, max 10 pts):** Higher if ≥2 distinct conflict events share the same crossing grid cell.
   - **Observation quality multiplier (`Q_obs ∈ [0.65, 1.0]`):** Penalizes short tracklets, low detector confidence, moving-camera warnings, or uncalibrated TTC proxies.
   - **Screening Tiers:** **High** (`≥ 65`), **Medium** (`40–64`), **Low** (`< 40`).
9. **Optional Supervised ML Refiner** — Disabled by default until a human reviewer verifies ≥20 events (`genuine_conflict` vs `false_positive`). Once threshold is met, trains a lightweight `scikit-learn` Random Forest with stratified cross-validation reporting real precision/recall—never fabricating model accuracy on synthetic labels.
10. **Explanation & Evidence-to-IRC Recommendations** — Every event stores a structured factor breakdown explaining *why* it was flagged. Site-level aggregates link observed patterns (e.g., high night/dusk pedestrian crossing rate, repeated two-wheeler–pedestrian low-PET events, heavy-vehicle speed approach conflicts) to IRC:103-2022, IRC:99-2018, IRC:SP:88-2019, IRC:35, and IRC:67 recommendations—always accompanied by a qualified-engineer RSA review notice.
