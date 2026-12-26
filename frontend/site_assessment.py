"""Field-Level Road Site Assessment Form (persisted to SQLite)."""

from __future__ import annotations

import uuid

import pandas as pd
import streamlit as st

from database.repositories import CrossingRiskRepository
from frontend.styles import render_hero


def render_site_assessment(repo: CrossingRiskRepository) -> None:
    render_hero(
        "Field Road-Site Assessment & Survey Form",
        "Record real geometric, infrastructure, lighting, signage, visibility, and traffic-volume observations for village crossings and highway settlements.",
        tag="PHASE 2 · FIELD SURVEY PROTOCOL",
    )

    st.caption(
        "Complete this form during an on-site road survey (see `docs/field_study.md`). "
        "Do **not** enter fabricated field studies — leave GPS blank if unavailable."
    )

    with st.form("site_survey_form", clear_on_submit=False):
        st.markdown("#### A. Site Identification & Location")
        c1, c2, c3 = st.columns(3)
        site_id = c1.text_input("Site ID", value=f"SITE-{uuid.uuid4().hex[:5].upper()}")
        site_name = c2.text_input("Site Name *", placeholder="e.g., NH-48 School Crossing (km 42)")
        village = c3.text_input("Village / Town")

        c4, c5, c6 = st.columns(3)
        district = c4.text_input("District")
        state = c5.text_input("State / UT")
        road_name = c6.text_input("Road Name / Number", placeholder="e.g., NH-44 / SH-12")

        c7, c8, c9 = st.columns(3)
        road_class = c7.selectbox(
            "Road Class",
            ["National Highway", "State Highway", "Major District Road", "Rural / Village Road", "Urban Arterial"],
        )
        crossing_type = c8.selectbox(
            "Crossing Type",
            [
                "Uncontrolled Midblock",
                "Uncontrolled T-Junction",
                "4-Arm Unsignalized Intersection",
                "Highway Village Settlement Edge",
                "School / College Gate Crossing",
                "Market / Bus Stop Crossing",
            ],
        )
        context_tags = c9.text_input("Nearby Generators", placeholder="School, Market, Bus stop, Temple")

        g1, g2 = st.columns(2)
        lat_str = g1.text_input("Latitude (optional, decimal °)", placeholder="e.g., 26.9124")
        lon_str = g2.text_input("Longitude (optional, decimal °)", placeholder="e.g., 75.7873")

        st.markdown("#### B. Geometry & Pedestrian Infrastructure")
        b1, b2, b3, b4 = st.columns(4)
        lanes = b1.number_input("Number of Lanes", 1, 8, 2)
        width_m = b2.number_input("Carriageway Width (m)", 0.0, 40.0, 7.0, 0.5)
        median_refuge = b3.selectbox("Median / Refuge Island", ["Absent", "Narrow Raised", "Refuge Island Present", "Divided Median"])
        footpath = b4.selectbox("Footpath / Paved Shoulder", ["Absent", "Unpaved Shoulder", "Broken / Obstructed", "Continuous ≥1.8 m"])

        p1, p2, p3, p4 = st.columns(4)
        markings = p1.selectbox("Crossing Markings (IRC:35)", ["Absent", "Faded", "Good"])
        guard_rails = p2.selectbox("Guard Rails / Channelization", ["Absent", "Damaged", "Present"])
        signage = p3.selectbox("Advance Signage (IRC:67)", ["Missing", "Obstructed", "Faded", "Compliant"])
        calming = p4.selectbox("Traffic Calming (IRC:99)", ["Absent", "Rumble Strips", "Road Hump", "Raised Speed Table"])

        st.markdown("#### C. Visibility, Lighting & Recording Conditions")
        v1, v2, v3 = st.columns(3)
        lighting = v1.selectbox("Street Lighting", ["None", "Non-functional", "Poor", "Adequate"])
        weather = v2.selectbox("Weather & Surface", ["Clear / Dry", "Haze / Dry", "Overcast / Dry", "Rain / Wet", "Dusk / Low-light"])
        peak_win = v3.text_input("Peak Observation Window", placeholder="e.g., 07:30–09:00 school rush")

        obstructions = st.text_input("Roadside Obstructions (sight triangle)", placeholder="Parked trucks, vendors, hoardings, overhanging trees")
        visibility_notes = st.text_input("Visibility Issues", placeholder="Curve crest, glare, dust, unmarked median gap")

        t1, t2, t3 = st.columns(3)
        man_ped = t1.number_input("Manual 15-min Pedestrian Tally (0 if not done)", 0, 5000, 0)
        man_veh = t2.number_input("Manual 15-min Vehicle Tally (0 if not done)", 0, 10000, 0)
        cam_h = t3.number_input("Camera Mount Height (m, 0 if unknown)", 0.0, 40.0, 0.0, 0.5)
        notes = st.text_area("Additional Field Auditor Notes")

        submitted = st.form_submit_button("Save Site Assessment", type="primary")
        if submitted:
            if not site_name.strip():
                st.error("Site Name is required.")
            else:
                lat_val = None
                lon_val = None
                try:
                    if lat_str.strip():
                        lat_val = float(lat_str.strip())
                    if lon_str.strip():
                        lon_val = float(lon_str.strip())
                except ValueError:
                    st.error("Latitude / Longitude must be numeric decimal degrees.")
                    lat_val = lon_val = None
                else:
                    repo.upsert_site(
                        {
                            "site_id": site_id.strip(),
                            "site_name": site_name.strip(),
                            "village_or_town": village.strip(),
                            "district": district.strip(),
                            "state": state.strip(),
                            "road_name": road_name.strip(),
                            "road_class": road_class,
                            "crossing_type": crossing_type,
                            "context_tags": context_tags.strip(),
                            "latitude": lat_val,
                            "longitude": lon_val,
                            "lanes": int(lanes),
                            "carriageway_width_m": float(width_m) if width_m > 0 else None,
                            "median_refuge": median_refuge,
                            "footpath_status": footpath,
                            "crossing_markings": markings,
                            "guard_rails": guard_rails,
                            "signage_status": signage,
                            "traffic_calming": calming,
                            "lighting_status": lighting,
                            "obstructions": obstructions.strip(),
                            "visibility_notes": visibility_notes.strip(),
                            "peak_window": peak_win.strip(),
                            "weather_surface": weather,
                            "manual_ped_count_15m": int(man_ped) if man_ped > 0 else None,
                            "manual_veh_count_15m": int(man_veh) if man_veh > 0 else None,
                            "camera_height_m": float(cam_h) if cam_h > 0 else None,
                            "notes": notes.strip(),
                        }
                    )
                    st.success(f"Saved site assessment `{site_id}` — {site_name}.")

    st.markdown("#### Saved Site Survey Records")
    sites = repo.list_sites()
    if sites:
        df = pd.DataFrame(sites)[
            ["site_id", "site_name", "village_or_town", "road_class", "crossing_type", "lanes", "crossing_markings", "traffic_calming", "lighting_status"]
        ]
        st.dataframe(df, width="stretch", hide_index=True)
    else:
        st.info("No field site assessments saved yet.")
