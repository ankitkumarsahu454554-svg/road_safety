# Field-Level Road Site Assessment & Data Collection Protocol

**Purpose:** Structured protocol for district engineers, road safety researchers, and student teams surveying uncontrolled village crossings, school zones, bus stops, and rural highway intersections prior to or alongside CrossingRisk AI video analysis.

> **Integrity Notice:** This project does **not** fabricate completed local field surveys. Use the in-app **Site Assessment** module (persisted in SQLite) to record genuine field observations.

## 1. Site Assessment Checklist & Data Collection Form

| Section | Field | Units / Options | Why It Matters |
| :--- | :--- | :--- | :--- |
| **A. Identification** | Site ID, Village/Town, District, State, Road Name (NH/SH/MDR/VR) | Text + GPS (`lat`, `lon` — optional) | Enables GIS mapping & repeat before-after tracking. |
| **A. Identification** | Crossing / Context Type | Uncontrolled midblock / T-junction / 4-arm / Highway settlement edge / School / Market / Bus stop | Matches IRC warrants & exposure profile. |
| **B. Geometry** | Number of lanes & carriageway width | Count, meters (tape/wheel measured) | Required for homography calibration & crossing exposure time. |
| **B. Geometry** | Divided median / pedestrian refuge island | Present (width m) / Absent / Narrow raised | Two-stage vs. single-stage pedestrian gap acceptance (Chaudhari et al., 2021). |
| **B. Geometry** | Footpath / paved shoulder | Continuous / Broken / Unpaved / Absent | Determines forced walking on live carriageway. |
| **C. Pedestrian Facilities** | Zebra crossing & tactile paving | Good / Faded / Absent | Links directly to IRC:103-2022 & IRC:35. |
| **C. Pedestrian Facilities** | Guard rails / kerb ramps | Present / Absent / Damaged | Controls informal midblock dart-outs. |
| **D. Traffic Control** | Advance warning & speed-limit signs | Compliant (IRC:67) / Faded / Missing / Obstructed | Driver anticipation distance (50–120 m on highways). |
| **D. Traffic Control** | Traffic calming (humps, speed table, rumble strips) | Present (type) / Absent | Speed transition at village entry (IRC:99-2018). |
| **E. Visibility & Lighting** | Street lighting & dusk visibility | Adequate / Poor / Non-functional / None | Nighttime VRU conspicuity. |
| **E. Visibility & Lighting** | Roadside obstructions | Parked autos/trucks, vendors, hoardings, trees, vegetation | Sight-triangle occlusion causing sudden pedestrian emergence. |
| **F. Traffic & Survey Conditions** | Peak vs. off-peak window, pedestrian/vehicle rough count | Count per 15-min manual tally | Validates automated detector exposure counts. |
| **F. Traffic & Survey Conditions** | Weather, surface, camera height & mounting | Clear/haze/rain, dry/wet, fixed pole/tripod, height (m), angle | Documents observation quality & domain shifts. |
| **G. Calibration Reference** | 4-point ground reference polygon | 4 image points + known real width & length (m) | Unlocks metric speed, distance, and physical TTC in CrossingRisk AI. |

## 2. Camera Placement Guidelines for Valid Conflict Screening

1. **Static Elevated Mount:** Place camera ≥4–6 m above road plane (pole, foot-over-bridge, rooftop balcony) on a stable mount—**avoid moving/handheld phones or dashcams** for PET/TTC screening.
2. **Oblique Side-Quarter View:** Avoid extreme horizontal eye-level angles (heavy truck occlusion) and ensure both crossing curb aprons remain visible.
3. **Measure One Ground Rectangle:** Measure lane width (e.g., 3.5 m or 7.0 m carriageway) and a longitudinal span (e.g., 10.0 m along markings/kerb) using a measuring tape during low-traffic hours—enter these 4 points into CrossingRisk AI's calibration panel.
4. **Ethics & Privacy:** Blur/pixelate identifiable faces and plates before publishing footage externally; comply with local administrative permissions when recording public highways.

## 3. Recommended Minimum Before-and-After Study Design

To avoid invalid causal claims (regression-to-the-mean, weather/festival shifts):
- Record **matched time-of-day and day-of-week** windows (e.g., 3 peak hours across 3 weekdays before, and equivalent period 2–4 weeks after intervention).
- Normalize conflict counts by **pedestrian and vehicle exposure** (conflicts per 100 pedestrians, per 100 vehicles, per hour).
- Compare traffic composition and average volume alongside conflict rates.
- Where possible, include a nearby **control site** without intervention.
