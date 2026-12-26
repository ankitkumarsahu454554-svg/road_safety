"""Page 4 — Near-Miss Intelligence (Event Investigation & Video Timestamp Jump)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from config import REVIEW_STATUS_OPTIONS
from database.repositories import CrossingRiskRepository
from frontend.styles import provenance_badge_html, render_disclaimer, render_hero, risk_badge_html


def render_conflict_monitor(repo: CrossingRiskRepository) -> None:
    render_hero(
        "Near-Miss Intelligence",
        "Investigate automatically screened candidate conflict events, inspect evidence snapshots and TTC/PET proxies, and jump directly to the event timestamp.",
        tag="Near-Miss Intelligence",
    )
    render_disclaimer(
        "Candidate events are automatically screened indicators — NOT confirmed ground-truth near-misses until reviewed on the Human Event Review page."
    )

    analyses = repo.list_analyses(limit=100)
    if not analyses:
        st.info("No analyses found yet. Run the **Real Traffic Demo** first.")
        return

    a_map = {f"{a['analysis_id']} — {a['video_name']} ({a.get('total_conflicts', 0)} candidates)": a for a in analyses}
    sel_id = st.session_state.get("selected_analysis_id")
    default_idx = 0
    if sel_id:
        for i, a in enumerate(a_map.values()):
            if a["analysis_id"] == sel_id:
                default_idx = i
                break

    f1, f2, f3, f4 = st.columns([2.0, 1.0, 1.0, 1.0])
    active = a_map[f1.selectbox("Analysis Session", list(a_map.keys()), index=default_idx)]
    aid = active["analysis_id"]
    st.session_state["selected_analysis_id"] = aid
    risk_filter = f2.multiselect("Risk Tier", ["high", "medium", "low"], default=["high", "medium", "low"])
    review_filter = f3.selectbox("Review Status", ["all"] + REVIEW_STATUS_OPTIONS)
    user_filter = f4.selectbox("Road-User Filter", ["All", "pedestrian", "motorcycle", "bicycle", "car", "bus", "truck"])

    st.markdown(provenance_badge_html(active.get("data_source", "")), unsafe_allow_html=True)

    # Filtering funnel KPIs
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tracked Interactions", int(active.get("total_interactions") or 0))
    m2.metric("Stationary Suppressed", int(active.get("suppressed_stationary") or 0))
    m3.metric("Raw Triggers", int(active.get("raw_candidate_triggers") or 0))
    m4.metric("Merged Candidates", int(active.get("total_conflicts") or 0))

    events = repo.list_events(
        analysis_id=aid,
        risk_levels=risk_filter if risk_filter else None,
        review_status=None if review_filter == "all" else review_filter,
    )
    if user_filter != "All":
        events = [e for e in events if e["track_a_class"] == user_filter or e["track_b_class"] == user_filter]

    if not events:
        st.info("No candidate events match the active filters.")
        return

    # Optional time-period slice slider
    max_t = max(float(e.get("end_time_s", e["timestamp_s"])) for e in events)
    t_range = st.slider("Filter by Time Period (seconds)", 0.0, max(1.0, round(max_t + 0.5, 1)), (0.0, max(1.0, round(max_t + 0.5, 1))), 0.5)
    events = [e for e in events if t_range[0] <= float(e["timestamp_s"]) <= t_range[1]]

    st.caption(f"Showing **{len(events)}** candidate conflict event(s).")

    # Video seek target player
    seek_s = int(st.session_state.get("nm_seek_s", 0))
    ann_raw = str(active.get("annotated_video_path") or "").strip()
    ann_path = Path(ann_raw) if ann_raw else None
    if ann_path and ann_path.is_file():
        with st.expander(f"Annotated Video Player (playing from t={seek_s}s)", expanded=True):
            st.video(str(ann_path), start_time=seek_s)

    for ev in events:
        st.markdown("<div class='cr-card'>", unsafe_allow_html=True)
        cl, cm, cr = st.columns([1.15, 2.0, 1.0])
        with cl:
            sp = str(ev.get("snapshot_path") or "")
            if sp and Path(sp).is_file():
                st.image(sp, width="stretch")
            else:
                st.caption("No snapshot image")
        with cm:
            st.markdown(
                f"{risk_badge_html(ev['risk_level'])} &nbsp; "
                f"**{ev['event_id']}** · `{ev['conflict_category']}` · Score **{ev['risk_score']:.1f}/100** "
                f"(Obs. quality: `{ev['obs_quality']:.2f}`)",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"**Window:** `{ev.get('start_time_s', ev['timestamp_s']):.2f}–{ev.get('end_time_s', ev['timestamp_s']):.2f}s` "
                f"(merged `{ev.get('merged_count', 1)}×`) · "
                f"**Users:** `{ev['track_a_class']} #{ev['track_a_id']}` ({ev.get('motion_state_a', '?')}) ↔ "
                f"`{ev['track_b_class']} #{ev['track_b_id']}` ({ev.get('motion_state_b', '?')})"
            )
            t_lbl = "TTC" if ev.get("is_calibrated") else "TTC_img*"
            st.caption(
                f"{t_lbl}: `{ev['ttc_s']}` s | PET: `{ev['pet_s']}` s | TTCZ: `{ev['ttcz_s']}` s | "
                f"Angle: `{ev.get('convergence_angle_deg')}°` | Review: **`{ev.get('review_status', 'unreviewed').replace('_', ' ').title()}`**"
            )
            st.write(ev.get("explanation_text", ""))
        with cr:
            if st.button("View Event in Video", key=f"nm_view_{ev['event_id']}", width="stretch"):
                st.session_state["nm_seek_s"] = max(0, int(float(ev.get("start_time_s", ev["timestamp_s"]))))
                st.rerun()
            if st.button("Open in Human Review", key=f"nm_rev_{ev['event_id']}", type="primary", width="stretch"):
                st.session_state["review_target_event_id"] = ev["event_id"]
                st.session_state["nav_target"] = "Human Event Review"
                st.rerun()
            bd = ev.get("score_breakdown") or {}
            st.caption(
                f"Temp: {bd.get('temporal_separation', 0)} · Conv: {bd.get('trajectory_convergence', 0)} · "
                f"Prox: {bd.get('relative_proximity', 0)} · VRU: {bd.get('vru_mass_asymmetry', 0)}"
            )
        st.markdown("</div>", unsafe_allow_html=True)
