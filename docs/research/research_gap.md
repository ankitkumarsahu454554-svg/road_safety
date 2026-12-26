# Research Gap Analysis & Defensible Contribution

**Project:** CrossingRisk AI  
**Date:** December 2026  

---

## 1. Comparison of Existing Approaches vs. Rural Indian Crossing Needs

| Existing Solution / Paradigm | What Is Already Established | Concrete Limitations at Indian Village Crossings |
| :--- | :--- | :--- |
| **Crash-only blackspot mapping (MoRTH / police FIR records)** | Identifies corridors with historic fatalities at state/national level. | Reactive (requires deaths before action), severe underreporting of minor/VRU crashes, lacks pre-crash speed/trajectory/conflict-zone evidence. |
| **Manual Traffic Conflict Surveys (Swedish TCT observers)** | Validated conceptual pyramid (Hydén, 1987); rich behavioral context. | Labor-intensive, subjective inter-observer variance, impractical to deploy across thousands of rural crossings with limited district budgets. |
| **Commercial Cloud / GPU Video Analytics (e.g., DataFromSky, paid ITS platforms)** | Automated trajectory extraction, TTC/PET exports on clean aerial/CCTV views. | Proprietary pricing, often requires high-elevation drone/HD fixed cameras, cloud dependency, Western vehicle taxonomies, and lacks IRC-linked preventive audit guidance. |
| **Academic Indian SSM Studies (e.g., Chaudhari 2021; Govinda 2022; Hasain & Ahmed 2025)** | Proven feasibility of PET/TTC/DRAC in Indian mixed traffic; context-specific threshold concepts. | Research outputs remain offline scripts/SPSS models tied to single urban corridors; rarely packaged into reproducible, license-clean, calibration-honest software usable by district engineers. |
| **Generic YOLO + DeepSORT/ByteTrack "Accident Detection" Demos** | Frame-level bounding-box overlap or naive pixel-distance alerts using Ultralytics YOLO. | **Three major flaws:** (1) Reactive crash focus rather than preventive near-miss screening; (2) **Scientifically invalid computation of "km/h" or "TTC (s)" directly from uncalibrated image pixels** (ignoring perspective distortion); (3) **AGPL-3.0 licensing traps** in closed/municipal deployments. |
| **COCO-only vs. India-specific Vehicle Datasets (UVH-26, Visaitech)** | UVH-26 provides 1.8M Bengaluru CCTV vehicle boxes; Visaitech adds 3-wheelers in South Asian dashcam clips. | UVH-26 omits `pedestrian`; Visaitech v0.1 has only 293 annotated frames and moving dashcam perspective; **neither contains labelled conflict/near-miss events**. |

---

## 2. Specific Technical & Methodological Challenges in Indian Mixed Traffic

1. **Perspective & Calibration Honesty:** A 40-pixel gap near the top (far horizon) of an oblique highway CCTV frame may represent 4 meters, whereas 40 pixels near the bottom represents <0.5 meters. Treating uncalibrated image-space distances as physical meters—or reporting fabricated physical speeds—produces dangerously misleading safety rankings.
2. **Non-Lane-Based, Heterogeneous Interactions:** Motorcycles weave laterally alongside trucks and cross behind stopped buses; pedestrians pause mid-road or cross diagonally near markets/schools. Fixed lane-based car-following TTC misses lateral encroachment and sudden path changes.
3. **Occlusion & Tracking Fragmentation:** Large buses/trucks temporarily hide pedestrians and two-wheelers, causing track ID switches and ghost double-counting unless association handles low-confidence recoveries and non-linear motion.
4. **Domain Shift & Taxonomy Mismatch:** Standard Apache-2.0 COCO models miss auto-rickshaws (`three-wheeler`) or occasionally misclassify cargo trikes/e-rickshaws as `car`, `truck`, or `motorcycle`. Conversely, current India-trained CCTV models (UVH-26) omit `pedestrian`.
5. **Compute & Licensing Constraints at District Level:** Rural PWD/district road safety cells and student innovators lack dedicated GPUs and cannot violate AGPL-3.0 copyleft or pay recurring cloud API fees.

---

## 3. What Is Defensible — and What We Do NOT Claim

We explicitly **do NOT claim** CrossingRisk AI is the "first-ever AI traffic conflict detector," nor do we claim validated crash-prediction probabilities, nor do we claim full auto-rickshaw detection accuracy from COCO weights.

**Defensible Research & Engineering Contribution:**
1. **Calibration-Aware Dual-Mode Surrogate Safety Engine:** Enforces a strict scientific boundary in code:
   - *Calibrated Road-Plane Mode (4-point homography with user-supplied ground dimensions):* Computes perspective-corrected world-plane meters, estimated speeds (m/s, km/h), physical TTC (s), PET (s) at crossing/conflict zones, and DRAC indicators.
   - *Uncalibrated Image-Space Mode (default when field measurements are absent):* Refuses to print fake km/h or physical meters. Instead reports explicitly labeled **image-space temporal/proximity indicators**: normalized crossing-zone PET (s, frame-timestamp based—valid in static cameras without metric scale!), Time-to-Conflict-Zone (TTCZ, s, scale-invariant ratio of pixel distance to pixel speed!), trajectory convergence angle, bounding-box-normalized relative proximity, and sudden kinematic maneuver proxies.
   - *Camera Motion Guard:* Flags when input footage exhibits global optical-flow / moving-camera behavior (e.g., dashcam clips) and downgrades static-zone PET confidence accordingly.
2. **VRU-Prioritized, Explainable Screening Score (No Black-Box Magic):** Combines temporal separation, trajectory convergence, relative proximity, VRU class asymmetry (pedestrian/bicycle/two-wheeler vs. heavy bus/truck), spatial recurrence, and track/observation quality into transparent Low/Medium/High screening tiers with **natural-language per-event explanations** and human-in-the-loop verification (`Genuine Conflict` / `False Positive` / `Uncertain`).
3. **Evidence-to-IRC Recommendation Bridge & Honest Before-After Comparison:** Maps observed spatial/temporal conflict patterns directly to **IRC:103-2022, IRC:99-2018, IRC:SP:88-2019, IRC:35, and IRC:67** engineering clauses (never claiming causal crash reductions without proper observational design).
4. **License-Clean, CPU-First Architecture:** Apache-2.0 **YOLOX (Nano/Tiny)** ONNX executed via OpenCV DNN (with BSD-3-Clause `torchvision` fallback) + MIT-compatible **ByteTrack / OC-SORT** tracker + local SQLite + Streamlit—zero paid APIs, zero AGPL-3.0 copyleft, runnable on an 8 GB RAM Ryzen laptop.
5. **Active Dataset Audit & Taxonomy Honesty:** Documents exact `UVH-26`, `Visaitech`, `ITD`, and `IDD` trade-offs, surfaces a **class-taxonomy note** when COCO detects South Asian scenes, and builds a ready-to-deploy **human verification log** to bootstrap locally labelled near-miss datasets for future ML classifiers (Random Forest / XGBoost).

This directly advances the operationalization gaps identified in **Hasain & Ahmed (2025, *IATSS Research*)** and **Arun et al. (2021, *AAP*)** for low-resource Indian rural crossings.
