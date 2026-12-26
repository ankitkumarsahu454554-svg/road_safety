"""Page 6 — Road Risk Analytics (8 real DB-driven charts + filtered CSV export)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analytics.exposure_analysis import compute_exposure_metrics
from analytics.spatial_analysis import compute_conflict_heatmap, identify_recurring_hotspots
from analytics.temporal_analysis import compute_time_bins
from config import RISK_COLORS_HEX
from database.repositories import CrossingRiskRepository
from frontend.styles import provenance_badge_html, render_disclaimer, render_hero, render_kpi


def render_risk_analytics(repo: CrossingRiskRepository) -> None:
    render_hero(
        "Road Risk Analytics",
        "Database-driven distributions, conflict timelines, exposure rates, track counts, processing statistics, and human-review outcomes.",
        tag="Risk Analytics",
    )
    render_disclaimer("Conflict frequency is NOT accident probability. Exposure-normalized indicators require sufficient observation duration.")

    analyses = repo.list_analyses(limit=100)
    if not analyses:
        st.info("No completed analyses yet. Run **RUN REAL TRAFFIC DEMO** first.")
        return

    a_map = {f"{a['analysis_id']} — {a['video_name']}": a for a in analyses}
    sel_id = st.session_state.get("selected_analysis_id")
    default_idx = 0
    if sel_id:
        for i, a in enumerate(a_map.values()):
            if a["analysis_id"] == sel_id:
                default_idx = i
                break

    active = a_map[st.selectbox("Select Analysis Session", list(a_map.keys()), index=default_idx)]
    aid = active["analysis_id"]
    st.session_state["selected_analysis_id"] = aid
    events = repo.list_events(analysis_id=aid)
    st.markdown(provenance_badge_html(active.get("data_source", "")), unsafe_allow_html=True)

    exp = compute_exposure_metrics(
        len(events),
        int(active.get("high_risk_count", 0)),
        int(active.get("total_unique_pedestrians", 0)),
        int(active.get("total_unique_vehicles", 0)),
        float(active.get("video_duration_s", 0.0)),
    )
    k1, k2, k3, k4 = st.columns(4)
    with k1: render_kpi("Candidates / Min", f"{exp['conflicts_per_min']:.1f}" if exp["conflicts_per_min"] is not None else "N/A", "Time-normalized rate", "orange")
    with k2: render_kpi("Per 100 Pedestrians", f"{exp['conflicts_per_100_peds']:.1f}" if exp["conflicts_per_100_peds"] is not None else "N/A", f"Peds: {active.get('total_unique_pedestrians', 0)}", "")
    with k3: render_kpi("Per 100 Vehicles", f"{exp['conflicts_per_100_vehicles']:.1f}" if exp["conflicts_per_100_vehicles"] is not None else "N/A", f"Vehs: {active.get('total_unique_vehicles', 0)}", "")
    with k4: render_kpi("Processing Speed", f"{active.get('effective_fps', 0):.1f} FPS", f"{active.get('processing_time_s', 0):.1f} s runtime", "")

    # 1. Track counts by class + 2. Processing performance across sessions
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("1. Track Counts by Road-User Class")
        cc = active.get("class_counts") or {}
        if cc:
            cdf = pd.DataFrame([{"Class": k, "Tracks": v} for k, v in sorted(cc.items(), key=lambda x: x[1], reverse=True)])
            fig = px.bar(cdf, x="Class", y="Tracks", color_discrete_sequence=["#1A1F29"], text="Tracks")
            fig.update_layout(height=265, margin=dict(l=8, r=8, t=12, b=8), plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("No tracks recorded.")

    with c2:
        st.subheader("2. Processing Performance Across Sessions")
        perf_df = pd.DataFrame([
            {"Session": a["analysis_id"][-6:], "FPS": float(a.get("effective_fps") or 0.0), "Frames": int(a.get("sampled_frames") or 0)}
            for a in analyses[:10]
        ])
        fig_perf = px.bar(perf_df, x="Session", y="FPS", hover_data=["Frames"], color_discrete_sequence=["#475569"], text="FPS")
        fig_perf.update_layout(height=265, margin=dict(l=8, r=8, t=12, b=8), plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
        st.plotly_chart(fig_perf, width="stretch")

    if not events:
        st.info("No candidate conflict events in this session to chart.")
        return

    df_ev = pd.DataFrame(events)

    # CSV download of filtered records
    st.download_button(
        "Download Filtered Event Records (CSV)",
        data=df_ev.drop(columns=["score_breakdown", "score_breakdown_json"], errors="ignore").to_csv(index=False).encode("utf-8"),
        file_name=f"{aid}_analytics_events.csv",
        mime="text/csv",
    )

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("3. Conflict Frequency by Timestamp Bin")
        bin_s = st.slider("Bin size (s)", 2, 15, 3, 1)
        tdf = compute_time_bins(events, float(active.get("video_duration_s", 10.0)), float(bin_s))
        tm = tdf.melt(id_vars=["window"], value_vars=["high", "medium", "low"], var_name="Severity", value_name="Events")
        fig_t = px.bar(tm, x="window", y="Events", color="Severity", barmode="stack", color_discrete_map=RISK_COLORS_HEX)
        fig_t.update_layout(height=275, margin=dict(l=8, r=8, t=12, b=8), plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
        st.plotly_chart(fig_t, width="stretch")

    with c4:
        st.subheader("4. Risk Indicator Distribution")
        fig_p = px.pie(df_ev, names="risk_level", color="risk_level", color_discrete_map=RISK_COLORS_HEX, hole=0.55)
        fig_p.update_layout(height=275, margin=dict(l=8, r=8, t=12, b=8))
        st.plotly_chart(fig_p, width="stretch")

    c5, c6 = st.columns(2)
    with c5:
        st.subheader("5. Conflict Types by Road-User Pair")
        ip = df_ev["interaction_type"].value_counts().reset_index()
        ip.columns = ["Road-User Pair", "Events"]
        fig_ip = px.bar(ip, x="Events", y="Road-User Pair", orientation="h", color_discrete_sequence=["#EA580C"], text="Events")
        fig_ip.update_layout(height=265, margin=dict(l=8, r=8, t=12, b=8), plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
        st.plotly_chart(fig_ip, width="stretch")

    with c6:
        st.subheader("6. Event Duration Distribution (s)")
        dur_col = df_ev["duration_s"].fillna(0.0) if "duration_s" in df_ev.columns else pd.Series([0.0] * len(df_ev))
        fig_dur = px.histogram(pd.DataFrame({"Duration (s)": dur_col}), x="Duration (s)", nbins=10, color_discrete_sequence=["#1A1F29"])
        fig_dur.update_layout(height=265, margin=dict(l=8, r=8, t=12, b=8), plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
        st.plotly_chart(fig_dur, width="stretch")

    c7, c8 = st.columns(2)
    with c7:
        st.subheader("7. Human-Review Outcomes")
        rv = df_ev["review_status"].value_counts().reset_index()
        rv.columns = ["Review Status", "Count"]
        fig_rv = px.bar(rv, x="Review Status", y="Count", color_discrete_sequence=["#475569"], text="Count")
        fig_rv.update_layout(height=265, margin=dict(l=8, r=8, t=12, b=8), plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
        st.plotly_chart(fig_rv, width="stretch")

    with c8:
        st.subheader("8. Spatial Conflict-Zone Heatmap")
        grid = compute_conflict_heatmap(events, cols=10, rows=8, weighted_by_risk=True)
        fig_h = go.Figure(data=go.Heatmap(z=grid, colorscale="Oranges", hoverongaps=False))
        fig_h.update_layout(height=265, margin=dict(l=8, r=8, t=12, b=8), yaxis_autorange="reversed")
        st.plotly_chart(fig_h, width="stretch")

    hs = identify_recurring_hotspots(events, cols=8, rows=6, min_count=2)
    if hs:
        st.subheader("Recurring Conflict-Zone Cells (≥2 Events)")
        st.dataframe(pd.DataFrame(hs), width="stretch", hide_index=True)
