"""Spatial Crossing Risk Map (renders only when reliable GPS coordinates exist)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from database.repositories import CrossingRiskRepository
from frontend.styles import render_disclaimer, render_hero


def render_risk_map(repo: CrossingRiskRepository) -> None:
    render_hero(
        "Geospatial Crossing Risk Map",
        "Visualize surveyed crossings and linked conflict intensities across a corridor when real GPS coordinates are supplied.",
        tag="GEOSPATIAL CORRIDOR VIEW",
    )
    render_disclaimer("Coordinates are plotted strictly from user-entered Site Assessments — no dummy/fabricated village locations are invented.")

    sites = repo.list_sites()
    analyses = repo.list_analyses(limit=200)

    # Aggregate conflicts per site_id
    site_stats = {}
    for a in analyses:
        sid = a.get("site_id")
        if not sid:
            continue
        st_entry = site_stats.setdefault(sid, {"videos": 0, "conflicts": 0, "high": 0, "peds": 0})
        st_entry["videos"] += 1
        st_entry["conflicts"] += int(a.get("total_conflicts", 0))
        st_entry["high"] += int(a.get("high_risk_count", 0))
        st_entry["peds"] += int(a.get("total_unique_pedestrians", 0))

    geo_rows = []
    for s in sites:
        lat, lon = s.get("latitude"), s.get("longitude")
        if lat is None or lon is None:
            continue
        if not (-90.0 <= float(lat) <= 90.0 and -180.0 <= float(lon) <= 180.0):
            continue
        stats = site_stats.get(s["site_id"], {"videos": 0, "conflicts": 0, "high": 0, "peds": 0})
        geo_rows.append(
            {
                "Site ID": s["site_id"],
                "Site Name": s["site_name"],
                "Village / Town": s.get("village_or_town", ""),
                "Road Class": s.get("road_class", ""),
                "Crossing Type": s.get("crossing_type", ""),
                "lat": float(lat),
                "lon": float(lon),
                "Conflicts": stats["conflicts"],
                "High Risk": stats["high"],
                "Videos": stats["videos"],
                "MarkerSize": max(10, stats["conflicts"] * 4 + 10),
            }
        )

    if not geo_rows:
        st.info(
            "No geocoded sites found yet. Open **Site Assessment**, enter a real crossing's latitude & longitude "
            "(optional), and link your video analysis to display it on the interactive map."
        )
        return

    df = pd.DataFrame(geo_rows)
    fig = px.scatter_mapbox(
        df,
        lat="lat",
        lon="lon",
        size="MarkerSize",
        color="High Risk",
        hover_name="Site Name",
        hover_data=["Village / Town", "Road Class", "Crossing Type", "Conflicts", "High Risk", "Videos"],
        color_continuous_scale=["#059669", "#D97706", "#DC2626"],
        zoom=10,
        height=470,
    )
    fig.update_layout(mapbox_style="open-street-map", margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(df.drop(columns=["MarkerSize"]), width="stretch", hide_index=True)
