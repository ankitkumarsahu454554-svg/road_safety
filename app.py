"""CrossingRisk AI — Main 12-Page Streamlit Product Entrypoint (v3)."""

from __future__ import annotations

import streamlit as st

from config import APP_NAME, APP_VERSION, HACKATHON_THEME
from database.repositories import CrossingRiskRepository
from frontend.cache import configure_logging, get_job_manager
from frontend.conflict_monitor import render_conflict_monitor
from frontend.dashboard import render_dashboard
from frontend.human_review import render_human_review
from frontend.intervention_analysis import render_intervention_analysis
from frontend.reports import render_reports
from frontend.risk_analytics import render_risk_analytics
from frontend.risk_map import render_risk_map
from frontend.site_assessment import render_site_assessment
from frontend.styles import inject_theme
from frontend.system_info import render_system_info
from frontend.tracking_monitor import render_tracking_monitor
from frontend.video_analysis import render_video_analysis

st.set_page_config(
    page_title=f"{APP_NAME} — Preventive Road Safety Intelligence",
    page_icon="▲",
    layout="wide",
    initial_sidebar_state="expanded",
)

configure_logging()
inject_theme()
repo = CrossingRiskRepository()
job_mgr = get_job_manager()

NAV_ITEMS = [
    "Overview Dashboard",
    "Live Demo / Video Analysis",
    "Detection and Tracking Monitor",
    "Near-Miss Intelligence",
    "Human Event Review",
    "Road Risk Analytics",
    "GIS Risk Map",
    "Field Site Assessment",
    "Preventive Intervention Recommendations",
    "Before-and-After Analysis",
    "Reports and Exports",
    "System Information",
]

PAGE_MAP = {
    "Overview Dashboard": render_dashboard,
    "Live Demo / Video Analysis": render_video_analysis,
    "Detection and Tracking Monitor": render_tracking_monitor,
    "Near-Miss Intelligence": render_conflict_monitor,
    "Human Event Review": render_human_review,
    "Road Risk Analytics": render_risk_analytics,
    "GIS Risk Map": render_risk_map,
    "Field Site Assessment": render_site_assessment,
    "Preventive Intervention Recommendations": lambda r: render_intervention_analysis(r, default_tab="rec"),
    "Before-and-After Analysis": lambda r: render_intervention_analysis(r, default_tab="ba"),
    "Reports and Exports": render_reports,
    "System Information": render_system_info,
}

# Handle programmatic navigation requests safely before rendering the radio widget
if "nav_target" in st.session_state:
    target = st.session_state.pop("nav_target")
    if target in NAV_ITEMS:
        st.session_state["nav_radio"] = target
if "nav_radio" not in st.session_state:
    st.session_state["nav_radio"] = NAV_ITEMS[0]

with st.sidebar:
    st.markdown(
        f"""
        <div style="padding:6px 2px 12px 2px;border-bottom:1px solid #2A313E;margin-bottom:10px;">
            <div style="font-size:1.18rem;font-weight:800;color:#FFFFFF;letter-spacing:-0.02em;">
                <span style="color:#EA580C;">&#9650;</span> {APP_NAME}
            </div>
            <div style="font-size:0.71rem;color:#9CA3AF;margin-top:2px;">Road Safety Intelligence · v{APP_VERSION}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    selected_page = st.radio("Navigation", NAV_ITEMS, key="nav_radio")

    # Live session & job status panel
    snap = job_mgr.get_snapshot()
    status_color = "#EA580C" if snap.status == "running" else ("#10B981" if snap.status == "completed" else "#64748B")
    sel_aid = st.session_state.get("selected_analysis_id") or "Auto (Latest Demo)"
    st.markdown(
        f"""
        <div style="margin-top:20px;padding:10px 11px;border-radius:7px;background:#11151C;border:1px solid #2A313E;font-size:0.72rem;line-height:1.45;">
            <div style="font-size:0.65rem;font-weight:700;color:#9CA3AF;letter-spacing:0.08em;">PROCESSING STATUS</div>
            <div style="margin-top:3px;"><span style="color:{status_color};font-weight:700;">●</span> {snap.status.upper()} — {snap.stage}</div>
            <div style="margin-top:8px;padding-top:7px;border-top:1px solid #232A36;color:#9CA3AF;">
                <div><b style="color:#E5E7EB;">Active Session:</b> {sel_aid}</div>
                <div style="margin-top:2px;">{HACKATHON_THEME}</div>
                <div style="margin-top:2px;color:#6B7280;">Local CPU · Apache-2.0 YOLOX · Zero paid APIs</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

PAGE_MAP[selected_page](repo)
