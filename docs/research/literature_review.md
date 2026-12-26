# Literature Review: Surrogate Safety Measures and Vision-Based Conflict Analysis in Indian Mixed Traffic

**Project:** CrossingRisk AI — AI-Powered Village Crossing Conflict Detection and Preventive Road Safety Intelligence  
**Hackathon Themes:** Theme 02 (Protecting Two-Wheeler Riders and Pedestrians) | Supporting Theme 01 (Safer Speeds on Rural Roads and Highways)  
**Review Date:** December 2026  

---

## 1. Ground-Level Burden: Rural Roads, Two-Wheelers, and Pedestrians in India

Official crash statistics published by the Ministry of Road Transport and Highways (MoRTH) establish why reactive, crash-only monitoring fails vulnerable road users (VRUs) on Indian highways and village crossings:

- **National Crash Magnitude (MoRTH, 2022 & 2023):**
  - *Road Accidents in India 2022*: 4,61,312 reported crashes, 1,68,491 fatalities, and 4,43,366 injuries (+11.9% crashes, +9.4% deaths YoY). Over-speeding accounted for 71.2% of fatalities; two-wheelers represented ~44.5% and pedestrians ~19.5% of fatalities. [MoRTH 2022; SaveLIFE Foundation summary]
  - *Road Accidents in India 2023*: **4,80,583** reported crashes, **1,72,890** fatalities, and **4,62,825** injuries (+4.2% crashes, +2.6% deaths YoY). **Two-wheeler riders accounted for 44.8%** of total fatalities and **pedestrians accounted for ~20.4%**, meaning these two VRU groups together represent roughly **65%** of reported road deaths. Over-speeding was recorded in **68.1%** of total fatalities. [MoRTH 2023, https://morth.gov.in/]
- **Rural and "Other Roads" Concentration:**
  - In MoRTH 2023, **68.5%** of road-crash fatalities occurred in rural areas (versus urban municipal boundaries), and National Highways accounted for ~31.2% of crashes and ~36% of fatalities (63,112 deaths), State Highways ~22.8% (39,439 deaths), and "Other Roads" (district, rural, village, and local roads) ~40.7% of fatalities (70,339 deaths). [MoRTH 2023]
  - *Operational reality at uncontrolled village crossings:* High-speed intercity flows (cars, buses, trucks) traverse built-up ribbon settlements containing schools, markets, bus stops, and temples without grade separation, refuge islands, functional street lighting, or enforceable speed transitions. Motorized two-wheelers (M2Ws), auto-rickshaws (M3Ws), bicycles, tractors, and pedestrians share narrow shoulders and unpaved aprons with minimal lane discipline.
- **Underreporting & Reactive Bias:** Crash databases suffer severe underreporting for non-fatal and minor VRU incidents and lack granular behavioral pre-crash context (Hasain & Ahmed, 2025, DOI: `10.1016/j.iatssr.2025.04.004`). Waiting years for statistically significant crash counts at an individual village crossing is ethically unacceptable.

---

## 2. Official Indian Engineering & Audit Standards

Preventive interventions triggered by conflict screening must align with codified Indian Roads Congress (IRC) and MoRTH guidance—not ad-hoc AI prescriptions:

| Standard | Revision | Core Provisions Relevant to Village Crossings |
| :--- | :--- | :--- |
| **IRC:103** | **2022** (supersedes 2012, 1989) | Guidelines for Pedestrian Facilities: "Complete Streets" approach, minimum clear footpath widths (≥1.8 m residential; wider for markets), kerb ramps (≤1:12), tactile paving, at-grade zebra crossings, pedestrian refuge islands, signalized/grade-separated crossing warrants, bus stop integration & lighting. |
| **IRC:SP:88** | **2019** (1st Revision) | Manual on Road Safety Audit (RSA): 5-stage proactive audit framework (Feasibility, Preliminary Design, Detailed Design, Pre-Opening, Post-Opening/Existing Roads) requiring independent qualified safety auditors to assess sight splays, alignments, signage, and VRU hazards. |
| **IRC:99** | **2018** (1st Revision) | Guidelines for Traffic Calming Measures in Urban and Rural Areas: circular/trapezoidal humps (~100 mm rise calibrated to 20–30 km/h targets), raised crosswalks/speed tables, chicanes, median islands, rumble strips, transverse bar markings, and bus-route restrictions. |
| **IRC:35** | Current practice | Code of Practice for Road Markings: thermoplastic zebra stripes, stop lines, advance warning pavement markings, retro-reflectivity under MoRTH Clause 803. |
| **IRC:67** | Current practice | Code of Practice for Road Signs: triangular warning signs (pedestrian crossing, school/hospital ahead), regulatory speed-limit signs, lateral clearance (0.75–1.0 m), advance siting (50–120 m on highways depending on design speed), high-intensity retro-reflective sheeting. |

---

## 3. Evolution of Traffic Conflict Technique (TCT) & Surrogate Safety Measures (SSMs)

1. **Swedish Traffic Conflict Technique — Hydén (1987):** Introduced the *safety pyramid* linking undisturbed passages, minor conflicts, serious conflicts, and crashes. A conflict requires road users to approach in space and time such that collision is imminent without evasive action (braking or steering). Severity combines *proximity* and *potential consequence* (speed/mass).
2. **Continuous Micro-Level Behavioural Analysis — Laureshyn, Svensson & Hydén (2010), *AAP* 42(6), 1637–1646 (DOI: `10.1016/j.aap.2010.03.021`):** Advanced TCT beyond single observer thresholds toward continuous trajectory-based safety indicators covering the entire interaction process—enabling automated computer-vision tracking pipelines.
3. **Systematic Mapping Review — Arun, Haque, Bhaskar, Washington & Sayed (2021), *AAP* 153, 106016 (DOI: `10.1016/j.aap.2021.106016`):** Synthesized >500 SSM studies globally. Identified three persistent gaps: (a) empirical crash–conflict statistical validation, (b) severity integration beyond binary thresholds, and (c) adaptation to heterogeneous, non-lane-based traffic and VRUs.

---

## 4. Surrogate Safety Measures in Indian Mixed Traffic (2020–2025)

1. **Chaudhari, Gore, Arkatkar, Joshi & Pulugurtha (2021), *IATSS Research* 45(1), 87–101 (DOI: `10.1016/j.iatssr.2020.06.001`):** Examined pedestrian SSMs by road geometry at midblock crosswalks under Indian mixed-traffic conditions. Demonstrated that crossing width, median presence, and heterogeneous vehicle composition fundamentally shift gap acceptance and safe-crossing thresholds compared to Western standards.
2. **Govinda, Raju & Shankar (2022), *Safety Science* 153, 105806 (DOI: `10.1016/j.ssci.2022.105806`):** Applied machine learning models to classify pedestrian–vehicle interaction severity levels at uncontrolled Indian intersections using surrogate indicators and approach speeds.
3. **Hasain & Ahmed (2025), *IATSS Research* 49(2), 201–219 (DOI: `10.1016/j.iatssr.2025.04.004`):** *Critical Review of SSMs in Indian Mixed Traffic.* Confirmed that:
   - Non-lane-based, side-by-side filtering of M2Ws and M3Ws invalidates 1D car-following assumptions.
   - Standard Western fixed TTC/PET thresholds (e.g., TTC < 1.5 s) over-flag benign close passes in dense Indian streams unless contextualized by road-user type, speed, and geometry.
   - Key bottlenecks in Indian SSM studies remain: automated extraction under heavy occlusion, perspective calibration errors, lack of open multi-site near-miss video benchmarks, and difficulty linking SSMs to site-level engineering interventions.
4. **Lamsal, Pradhananga & Pandey (2025), *Transportation Research Interdisciplinary Perspectives* 34, 101681 (DOI: `10.1016/j.trip.2025.101681`):** Used survival analysis and regression on Post-Encroachment Time (PET) at unsignalized South Asian midblock crosswalks, finding curb waiting time, vehicle class (heavy vehicles & M2Ws), driver yielding, and crossing speed significantly shift PET distributions, motivating *context-sensitive* Low/Medium/High thresholds rather than universal cutoffs.

---

## 5. Computer Vision, Tracking, and Indian Traffic Datasets

### 5.1 Licensing-Safe Detection & Tracking Models
- **Ultralytics YOLOv8/v11 (AGPL-3.0):** Strong CPU speed via OpenVINO/ONNX, *but* strict AGPL-3.0 copyleft requires either open-sourcing the entire networked application or buying a commercial license. Avoided in CrossingRisk AI's default pipeline.
- **YOLOX (Ge et al., 2021, arXiv:2107.08430, Apache-2.0):** Anchor-free CNN with decoupled head and SimOTA label assignment. Official ONNX weights (`yolox_nano.onnx`: 3.66 MB; `yolox_tiny.onnx`: 20.2 MB; `yolox_s.onnx`: 35.9 MB) run directly via OpenCV DNN (`cv2.dnn`) with low RAM footprint on ordinary laptops and permissive Apache-2.0 licensing. Limitation: trained on MS COCO (80 classes) — detects `person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`, but **has no `auto-rickshaw` / `three-wheeler` class**.
- **RT-DETR / RT-DETRv2 & RF-DETR (Apache-2.0 for core/Nano–Large):** Strong transformer accuracy, but heavier CPU latency than CNNs like YOLOX-Tiny/Nano on 6-core Ryzen laptops without GPU.
- **ByteTrack (Zhang et al., 2022, MIT License) vs. OC-SORT (Cao et al., 2023, MIT License):**
  - *ByteTrack* excels at retaining low-confidence partially occluded detections (e.g., pedestrians emerging from behind buses/stalls) with minimal compute overhead.
  - *OC-SORT* reduces Kalman drift during non-linear swerving (aggressive M2W weaving) via observation-centric re-update and momentum costs.
  - CrossingRisk AI implements **ByteTrack-style two-stage association** (default for speed & occluded pedestrian retention) *plus* **optional OC-SORT-style observation-centric momentum recovery** selectable in the UI—both clean-room MIT-compatible Python implementations using `scipy.optimize.linear_sum_assignment`.

### 5.2 Comparative Dataset Audit (Verified December 2026)

| Dataset | Source / Host | License | Camera View | Classes & India Fit | Video Availability | Labelled Near-Misses? | Limitations Verified |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Visaitech Mixed-Traffic (v0.1)** | Hugging Face (`visaitech/vehicle-mixed-traffic-detection`) | **CC BY 4.0** | Moving dashcam (ego-vehicle) | 4 classes: `pedestrian`, `2-wheeler`, `3-wheeler`, `4-wheeler` | **Yes** — 203 raw anonymized MP4 clips (~12 GB archive; e.g., `clip_001.mp4` 7.7 MB) | **No** (object detection only) | Only 293 annotated frames (6 videos); `pedestrian` is ~2.6% with zero occluded boxes; daytime only; mixed header FPS (first ~100 clips play 1.3–3.3× real time); moving camera invalidates static homography. |
| **UVH-26 (v1.0)** | IISc Bengaluru AIM (`iisc-aim/UVH-26`, arXiv:2511.02563) | **CC BY 4.0** (dataset) / **Apache 2.0** (DAMO-YOLO, RT-DETRv2 weights)* | **Fixed CCTV** (~2,800 Bengaluru Safe City cameras) | 14 India vehicle classes (incl. `Two-wheeler`, `Three-wheeler`, `LCV`, `Bus`, `Truck`, `Bicycle`) | Images only (26,646 1080p frames; 1.8M boxes; MV & ST consensus splits) | **No** | **No `pedestrian` class**! Cannot be used alone for pedestrian–vehicle conflict detection; urban Bengaluru focus (not rural village crossings). *Note: UVH-26 also distributes YOLOv11 `.pt` weights; architecture originates from AGPL-3.0 Ultralytics, requiring legal review vs. Apache-2.0 DAMO-YOLO/RT-DETRv2. |
| **ITD (Indian Traffic Dataset v1.2)** | IIT Roorkee T-Sim Lab (`tsim-iitr/ITD-Indian-traffic-dataset`) | Research / check repo license before commercial use | **Fixed CCTV** (25+ locations, 14 Indian states, day & night) | 9 Indo-HCM aligned vehicle classes (M2W, 3W/auto, e-rickshaw, car, LCV, bus, truck, NMT) | 9,200+ annotated frames (280k+ boxes) | **No** | Primarily vehicle classification/TMC rather than continuous pedestrian near-miss conflict labels. |
| **IDD (Indian Driving Dataset)** | IIIT Hyderabad (INSAAN portal) | Academic / non-commercial registration required | Moving ego-vehicle dashcam | Person, rider, motorcycle, bicycle, auto-rickshaw, car, bus, truck, etc. | Frame sequences | **No** | Non-commercial registration gate; ego-centric perspective rather than fixed crossing CCTV. |

**Key Audit Conclusion:** *No publicly accessible, permissively licensed, fixed-camera Indian village-crossing video dataset with ground-truth near-miss/conflict annotations was found.* Consequently, CrossingRisk AI adopts a **transparent 3-tier evidence workflow** (Public sample footage clearly flagged as dashcam/uncalibrated + Deterministic synthetic benchmark footage with known ground-truth TTC/PET for unit verification + Upload workflow for user-collected fixed roadside field video with optional homography calibration and human-in-the-loop verification).

---
*Note on Citation Verification:* All DOIs, license tags, counts, and URLs above were verified directly against official repositories, API responses, and search records in December 2026. No unpublished or unverified claims are asserted. Full bibliographic links are maintained in [references.md](file:///c:/Users/Ankit/Desktop/New%20folder%20(2)/Road%20safety/CrossingRisk-AI/docs/research/references.md).
