"""Page 1 — Overview Dashboard with Experience CrossingRisk AI real/synthetic demo launcher."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.demo_service import load_saved_demo_manifest
from config import DATA_SOURCE_LABELS, DEMO_DIR, RISK_COLORS_HEX
from database.repositories import CrossingRiskRepository
from frontend.styles import (
    provenance_badge_html,
    render_disclaimer,
    render_hero,
    render_kpi,
)


def render_dashboard(repo: CrossingRiskRepository) -> None:
    render_hero(
        "Overview Dashboard",
        "Preventive road-safety screening powered by local computer vision, tracking, and surrogate safety analysis.",
        tag="Overview",
    )

    # Prominent Demo Launch Card
    st.markdown(
        """
        <div class="cr-exp-box">
            <h2>Experience CrossingRisk AI</h2>
            <p>See how artificial intelligence transforms ordinary road traffic footage into actionable road-safety intelligence.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    b1, b2, b3 = st.columns([1.3, 1.3, 1.8])
    if b1.button("RUN REAL TRAFFIC DEMO", type="primary", width="stretch"):
        st.session_state["launch_action"] = "real_demo"
        st.session_state["nav_target"] = "Live Demo / Video Analysis"
        st.rerun()
    if b2.button("RUN CONTROLLED SYNTHETIC TEST", width="stretch"):
        st.session_state["launch_action"] = "synthetic_demo"
        st.session_state["nav_target"] = "Live Demo / Video Analysis"
        st.rerun()
    if b3.button("Upload Your Own Road Video", width="stretch"):
        st.session_state["launch_action"] = "upload"
        st.session_state["nav_target"] = "Live Demo / Video Analysis"
        st.rerun()

    render_disclaimer()

    # Check persisted demo manifest freshness
    demo_state = load_saved_demo_manifest()
    if demo_state.get("exists") and demo_state.get("stale"):
        st.warning(f"Saved demonstration artifacts are outdated: {demo_state.get('reason')} Re-run the demo to refresh.")

    analyses = repo.list_analyses(limit=100)
    if not analyses:
        st.info(
            "No completed analyses in the local database yet. Click **RUN REAL TRAFFIC DEMO** above "
            "to process the bundled South Asian CC BY 4.0 clip through YOLOX, ByteTrack, and the conflict engine."
        )
        return

    # Session Selector (no silent mixing of runs!)
    default_aid = None
    if demo_state.get("exists") and not demo_state.get("stale"):
        default_aid = (demo_state.get("summary") or {}).get("analysis_id")
    if st.session_state.get("selected_analysis_id"):
        default_aid = st.session_state["selected_analysis_id"]

    options = {}
    default_idx = 0
    for idx, a in enumerate(analyses):
        tag = "Bundled Demo" if a.get("intervention_stage") == "bundled_demo" else (
            "Synthetic GT" if a.get("data_source") == "synthetic_benchmark" else "Analysis"
        )
        lbl = f"[{tag}] {a['analysis_id']} — {a['video_name']} ({a.get('total_conflicts', 0)} candidates)"
        options[lbl] = a
        if default_aid and a["analysis_id"] == default_aid:
            default_idx = idx

    chosen_lbl = st.selectbox("Active Analysis Session (single-session view — no silent cross-run mixing)", list(options.keys()), index=default_idx)
    active = options[chosen_lbl]
    aid = active["analysis_id"]
    st.session_state["selected_analysis_id"] = aid
    events = repo.list_events(analysis_id=aid)

    source_badge = provenance_badge_html(active.get("data_source", ""))
    mode_lbl = "Calibrated (m, km/h)" if active.get("is_calibrated") else "Uncalibrated Image-Space"
    st.markdown(
        f"{source_badge} &nbsp; "
        f"<span style='font-size:0.80rem;color:#525B6A;'><b>Session:</b> `{aid}` · "
        f"<b>Source:</b> {DATA_SOURCE_LABELS.get(active.get('data_source', ''), active.get('data_source', ''))} · "
        f"<b>Mode:</b> {mode_lbl} · <b>Date:</b> {str(active.get('created_at', ''))[:19].replace('T', ' ')} UTC</span>",
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # Row 1 KPIs (100% actual DB values)
    reviewed_n = sum(1 for e in events if e.get("review_status") != "unreviewed")
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi("Analysed Duration", f"{active.get('video_duration_s', 0):.1f} s", f"{active.get('sampled_frames', 0)} frames processed", "")
    with k2:
        render_kpi("Pedestrian Tracks", str(active.get("total_unique_pedestrians", 0)), "Unique tracked pedestrians", "orange")
    with k3:
        render_kpi("Vehicle Tracks", str(active.get("total_unique_vehicles", 0)), "2W / Cycle / Car / Bus / Truck", "")
    with k4:
        render_kpi(
            "Candidate Conflicts",
            str(len(events)),
            f"Reviewed: {reviewed_n} / {len(events)}",
            "danger" if active.get("high_risk_count", 0) > 0 else "muted",
        )
    with k5:
        render_kpi(
            "Runtime / Speed",
            f"{active.get('effective_fps', 0):.1f} FPS",
            f"{active.get('processing_time_s', 0):.1f} s total CPU time",
            "",
        )

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # Quick annotated preview strip if demo video exists
    ann_path = Path(active.get("annotated_video_path") or "") if active.get("annotated_video_path") else None
    if ann_path and ann_path.is_file():
        with st.expander("Preview Annotated Output Video for Active Session", expanded=(active.get("intervention_stage") == "bundled_demo")):
            st.video(str(ann_path))

    # Real charts (A–D + E)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("A. Road-User Distribution")
        cc = active.get("class_counts") or {}
        if cc:
            cdf = pd.DataFrame([{"Class": k, "Tracks": v} for k, v in sorted(cc.items(), key=lambda x: x[1], reverse=True)])
            fig_a = px.bar(cdf, x="Class", y="Tracks", color_discrete_sequence=["#1A1F29"], text="Tracks")
            fig_a.update_layout(height=270, margin=dict(l=8, r=8, t=14, b=8), plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
            st.plotly_chart(fig_a, width="stretch")
        else:
            st.info("No road-user tracks recorded in this session.")

    with c2:
        st.subheader("B. Conflict-Event Timeline")
        if events:
            edf = pd.DataFrame(events)
            fig_b = px.scatter(
                edf, x="timestamp_s", y="risk_score", color="risk_level", size="risk_score",
                color_discrete_map=RISK_COLORS_HEX,
                hover_data=["event_id", "interaction_type", "conflict_category"],
                labels={"timestamp_s": "Timestamp (s)", "risk_score": "Screening Score (0–100)"},
            )
            fig_b.update_layout(height=270, yaxis_range=[0, 105], margin=dict(l=8, r=8, t=14, b=8), plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
            st.plotly_chart(fig_b, width="stretch")
        else:
            st.info("No candidate conflict events in this session.")

    c3, c4, c5 = st.columns(3)
    with c3:
        st.subheader("C. Conflict Categories")
        if events:
            cat_s = pd.Series([e.get("conflict_category", "Unknown") for e in events]).value_counts().reset_index()
            cat_s.columns = ["Category", "Count"]
            fig_c = px.bar(cat_s, x="Count", y="Category", orientation="h", color_discrete_sequence=["#EA580C"], text="Count")
            fig_c.update_layout(height=250, margin=dict(l=8, r=8, t=14, b=8), plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
            st.plotly_chart(fig_c, width="stretch")
        else:
            st.info("No conflict categories.")

    with c4:
        st.subheader("D. Risk-Level Distribution")
        rdf = pd.DataFrame({
            "Severity": ["High", "Medium", "Low"],
            "Events": [
                int(active.get("high_risk_count", 0)),
                int(active.get("medium_risk_count", 0)),
                int(active.get("low_risk_count", 0)),
            ],
        })
        fig_d = px.bar(
            rdf, x="Severity", y="Events", color="Severity", text="Events",
            color_discrete_map={"High": RISK_COLORS_HEX["high"], "Medium": RISK_COLORS_HEX["medium"], "Low": RISK_COLORS_HEX["low"]},
        )
        fig_d.update_layout(showlegend=False, height=250, margin=dict(l=8, r=8, t=14, b=8), plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
        st.plotly_chart(fig_d, width="stretch")

    with c5:
        st.subheader("E. Filtering Funnel")
        fdf = pd.DataFrame({
            "Stage": ["Interactions", "Suppressed", "Raw Triggers", "Candidates"],
            "Count": [
                int(active.get("total_interactions") or 0),
                int(active.get("suppressed_stationary") or 0),
                int(active.get("raw_candidate_triggers") or 0),
                len(events),
            ],
        })
        fig_e = px.bar(fdf, x="Stage", y="Count", color_discrete_sequence=["#475569"], text="Count")
        fig_e.update_layout(height=250, margin=dict(l=8, r=8, t=14, b=8), plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
        st.plotly_chart(fig_e, width="stretch")

    # F. Site-level risk summary ONLY if genuine geocoded site records exist
    sites = [s for s in repo.list_sites() if s.get("latitude") is not None and s.get("longitude") is not None]
    if sites:
        st.subheader("F. Geocoded Site-Level Summary")
        st.dataframe(pd.DataFrame(sites)[["site_id", "site_name", "road_class", "crossing_type", "latitude", "longitude"]], width="stretch", hide_index=True)

    st.subheader("Most Recent Completed Sessions")
    hist = [
        {
            "Session ID": a["analysis_id"],
            "Video": a["video_name"],
            "Provenance": DATA_SOURCE_LABELS.get(a.get("data_source", ""), a.get("data_source", "")),
            "Peds / Vehs": f"{a.get('total_unique_pedestrians', 0)} / {a.get('total_unique_vehicles', 0)}",
            "Candidates (H/M/L)": f"{a.get('total_conflicts', 0)} ({a.get('high_risk_count', 0)}/{a.get('medium_risk_count', 0)}/{a.get('low_risk_count', 0)})",
            "FPS": round(float(a.get("effective_fps") or 0.0), 1),
            "Status": str(a.get("status", "")).title(),
        }
        for a in analyses[:12]
    ]
    st.dataframe(pd.DataFrame(hist), width="stretch", hide_index=True)
