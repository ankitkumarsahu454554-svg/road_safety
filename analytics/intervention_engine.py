"""Evidence-to-IRC preventive road-safety recommendation engine.

Every recommendation explicitly links observable conflict/site evidence to
Indian Roads Congress (IRC) / MoRTH guidance and reminds readers that qualified
road-safety engineers must review all civil interventions (IRC:SP:88-2019).
"""

from __future__ import annotations

from typing import Dict, List, Optional


def generate_recommendations(
    analysis: Dict,
    events: List[dict],
    site: Optional[Dict] = None,
) -> List[Dict[str, str]]:
    """Produce prioritized, evidence-grounded engineering investigation prompts."""
    recs: List[Dict[str, str]] = []
    total = len(events)
    if total == 0 and not site:
        return [
            {
                "priority": "Info",
                "intervention": "Complete longer peak-hour fixed-camera observation",
                "evidence": "Zero flagged conflict events in the current clip.",
                "irc_reference": "IRC:SP:88-2019 (Stage 5 Post-Opening Audit)",
                "rationale": "Short clips may miss peak school/market surges; collect matched peak and off-peak windows before ruling out crossing hazards.",
            }
        ]

    ped_events = [e for e in events if e.get("track_a_class") == "pedestrian" or e.get("track_b_class") == "pedestrian"]
    m2w_events = [e for e in events if e.get("track_a_class") == "motorcycle" or e.get("track_b_class") == "motorcycle"]
    heavy_events = [
        e for e in events
        if e.get("track_a_class") in ("bus", "truck") or e.get("track_b_class") in ("bus", "truck")
    ]
    high_events = [e for e in events if e.get("risk_level") == "high"]
    low_pet = [e for e in events if e.get("pet_s") is not None and float(e["pet_s"]) <= 2.0]
    maneuver_events = [e for e in events if e.get("maneuver_flag")]
    out_of_roi = [e for e in events if not e.get("in_roi")]

    # High-risk or speed/braking -> Traffic calming investigation
    if high_events or len(maneuver_events) >= 2 or (site and site.get("traffic_calming") == "Absent"):
        ev_bits = []
        if high_events:
            ev_bits.append(f"{len(high_events)} high-risk conflict(s)")
        if maneuver_events:
            ev_bits.append(f"{len(maneuver_events)} sudden braking/swerving proxy event(s)")
        if site and site.get("traffic_calming") == "Absent":
            ev_bits.append("site survey reports absent traffic calming")
        recs.append(
            {
                "priority": "High" if high_events else "Medium",
                "intervention": "Investigate speed-transition & traffic-calming measures",
                "evidence": "; ".join(ev_bits) + ".",
                "irc_reference": "IRC:99-2018 (Traffic Calming — Urban & Rural Areas)",
                "rationale": "Evaluate rumble strips, transverse bar markings, or flat-top raised crosswalks (speed tables calibrated for 20–30 km/h in school/market zones; apply bus-friendly profiles on primary bus corridors).",
            }
        )

    # Pedestrian conflicts / markings
    if ped_events or (site and site.get("crossing_markings") in ("Absent", "Faded")):
        ev_bits = []
        if ped_events:
            ev_bits.append(f"{len(ped_events)}/{total} flagged interaction(s) involve pedestrians")
        if low_pet:
            ev_bits.append(f"{len(low_pet)} event(s) with PET ≤ 2.0 s")
        if site and site.get("crossing_markings") in ("Absent", "Faded"):
            ev_bits.append(f"crossing markings marked '{site.get('crossing_markings')}'")
        recs.append(
            {
                "priority": "High" if len(ped_events) >= 2 or low_pet else "Medium",
                "intervention": "Upgrade pedestrian crossing visibility & thermoplastic markings",
                "evidence": "; ".join(ev_bits) + ".",
                "irc_reference": "IRC:103-2022 & IRC:35 (MoRTH Clause 803)",
                "rationale": "Refresh high-visibility retro-reflective zebra stripes, advance stop lines, and tactile kerb ramps; ensure crossing alignment matches observed pedestrian desire lines.",
            }
        )

    # Heavy vehicle or wide multi-lane -> Refuge island
    if heavy_events or (site and int(site.get("lanes") or 2) >= 4 and site.get("median_refuge") == "Absent"):
        ev_bits = []
        if heavy_events:
            ev_bits.append(f"{len(heavy_events)} event(s) involve buses/trucks with high mass asymmetry")
        if site and site.get("median_refuge") == "Absent":
            ev_bits.append(f"site reports {site.get('lanes', '?')} lanes without median refuge")
        recs.append(
            {
                "priority": "High" if heavy_events else "Medium",
                "intervention": "Consider two-stage pedestrian refuge island & kerb extensions",
                "evidence": "; ".join(ev_bits) + ".",
                "irc_reference": "IRC:103-2022 (At-Grade Crossings & Refuge Warrants)",
                "rationale": "Refuge islands allow pedestrians to negotiate one direction of traffic at a time, reducing exposure across high-speed multi-lane rural highways.",
            }
        )

    # Two-wheeler weaving / informal crossing outside ROI
    if len(m2w_events) >= 2 or (total > 0 and len(out_of_roi) / total >= 0.4):
        ev_bits = []
        if m2w_events:
            ev_bits.append(f"{len(m2w_events)} conflict(s) involve two-wheelers")
        if out_of_roi and total > 0:
            ev_bits.append(f"{len(out_of_roi)}/{total} conflict(s) occurred outside the primary crossing ROI")
        recs.append(
            {
                "priority": "Medium",
                "intervention": "Review crossing placement, channelization & pedestrian guard rails",
                "evidence": "; ".join(ev_bits) + ".",
                "irc_reference": "IRC:103-2022 & MoRTH Highway Pedestrian Safety Circulars",
                "rationale": "Scattered informal crossings conflict with weaving motorcycles; relocate formal crossings to bus-stop/market desire lines and assess selective guard-rail channelling (avoiding pedestrian detours).",
            }
        )

    # Signage & advance warning
    if site and site.get("signage_status") in ("Missing", "Faded", "Obstructed") or total >= 2:
        ev_msg = (
            f"Site survey reports signage as '{site.get('signage_status')}'."
            if site and site.get("signage_status") in ("Missing", "Faded", "Obstructed")
            else f"{total} potential conflict(s) warrant advance driver warning review."
        )
        recs.append(
            {
                "priority": "Medium",
                "intervention": "Audit advance warning, school-zone & speed-limit signage",
                "evidence": ev_msg,
                "irc_reference": "IRC:67 (Road Signs — Advance Siting & Retro-Reflectivity)",
                "rationale": "Verify high-intensity retro-reflective triangular crossing/school signs placed 50–120 m upstream with 0.75–1.0 m lateral clearance and bilingual legends.",
            }
        )

    # Lighting & sight obstructions
    if site and (site.get("lighting_status") in ("None", "Poor", "Non-functional") or (site.get("obstructions") or "").strip()):
        ev_bits = []
        if site.get("lighting_status") in ("None", "Poor", "Non-functional"):
            ev_bits.append(f"street lighting rated '{site.get('lighting_status')}'")
        if (site.get("obstructions") or "").strip():
            ev_bits.append(f"obstructions noted: {site.get('obstructions')}")
        recs.append(
            {
                "priority": "High" if site.get("lighting_status") == "None" else "Medium",
                "intervention": "Inspect street lighting & clear roadside sight-distance obstructions",
                "evidence": "; ".join(ev_bits) + ".",
                "irc_reference": "IRC:103-2022 & IRC:SP:88-2019 (Sight-Splay Check)",
                "rationale": "Clear parked vehicles, vending stalls, hoardings, and overhanging foliage within crossing visibility triangles; provide glare-free overhead lighting over crosswalk aprons.",
            }
        )

    # Calibration / study-design note if uncalibrated
    if not analysis.get("is_calibrated"):
        recs.append(
            {
                "priority": "Study Quality",
                "intervention": "Perform 4-point road-plane calibration & matched multi-hour survey",
                "evidence": "Current analysis ran in uncalibrated image-space mode (no metric speed/distance).",
                "irc_reference": "IRC:SP:88-2019 & Hasain & Ahmed (2025, IATSS Research)",
                "rationale": "Tape-measure one 4-point rectangle on the carriageway and re-run from a fixed elevated pole to unlock metric speeds (km/h), physical TTC (s), and 85th-percentile speed checks.",
            }
        )

    return recs
