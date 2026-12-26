"""Page 5 — Dedicated Human Event Review Queue (SQLite Persisted)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from config import REVIEW_STATUS_OPTIONS
from database.repositories import CrossingRiskRepository
from frontend.styles import render_disclaimer, render_hero, risk_badge_html
from intelligence.event_classifier import train_optional_review_classifier


def render_human_review(repo: CrossingRiskRepository) -> None:
    render_hero(
        "Human Event Review",
        "Verify candidate conflicts against video snapshots, reject false alarms (e.g. misclassified roadside objects), and record traceable audit notes in SQLite.",
        tag="Human Review",
    )
    render_disclaimer("Every verification label is saved persistently in SQLite alongside video provenance and config. Supervised ML stays locked until ≥20 verified labels exist.")

    analyses = repo.list_analyses(limit=100)
    if not analyses:
        st.info("No analyses found yet. Run **RUN REAL TRAFFIC DEMO** first.")
        return

    a_map = {"All Sessions": None}
    for a in analyses:
        a_map[f"{a['analysis_id']} — {a['video_name']}"] = a["analysis_id"]
    chosen_aid = a_map[st.selectbox("Filter by Session", list(a_map.keys()))]
    events = repo.list_events(analysis_id=chosen_aid)
    if not events:
        st.info("No candidate events to review in this selection.")
        return

    # Summary bar
    counts = pd.Series([e.get("review_status", "unreviewed") for e in events]).value_counts().reset_index()
    counts.columns = ["Status", "Count"]
    c1, c2 = st.columns([1.2, 2.2])
    with c1:
        st.metric("Unreviewed", sum(1 for e in events if e.get("review_status") == "unreviewed"))
        st.metric("Genuine / False Pos.", f"{sum(1 for e in events if e.get('review_status')=='genuine_conflict')} / {sum(1 for e in events if e.get('review_status')=='false_positive')}")
    with c2:
        fig = px.bar(counts, x="Status", y="Count", color_discrete_sequence=["#EA580C"], text="Count", title="Review Outcome Distribution")
        fig.update_layout(height=210, margin=dict(l=8, r=8, t=30, b=8), plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
        st.plotly_chart(fig, width="stretch")

    # Event picker honoring jump target from Near-Miss Intelligence
    ev_map = {
        f"{e['event_id']} | t={e['timestamp_s']:.1f}s | {e['interaction_type']} | {e['review_status'].upper()}": e
        for e in events
    }
    target_eid = st.session_state.pop("review_target_event_id", None)
    idx_default = 0
    if target_eid:
        for i, ev in enumerate(ev_map.values()):
            if ev["event_id"] == target_eid:
                idx_default = i
                break

    chosen_ev = ev_map[st.selectbox("Select Candidate Event to Verify", list(ev_map.keys()), index=idx_default)]
    parent = repo.get_analysis(chosen_ev["analysis_id"]) or {}

    left, right = st.columns([1.25, 1.0])
    with left:
        sp = str(chosen_ev.get("snapshot_path") or "")
        if sp and Path(sp).is_file():
            st.image(sp, caption=f"Peak snapshot at t={chosen_ev['timestamp_s']:.2f}s", width="stretch")
        ann_raw = str(parent.get("annotated_video_path") or "").strip()
        if ann_raw and Path(ann_raw).is_file():
            st.video(ann_raw, start_time=max(0, int(float(chosen_ev.get("start_time_s", chosen_ev["timestamp_s"])))))

    with right:
        st.markdown(
            f"{risk_badge_html(chosen_ev['risk_level'])} &nbsp; **{chosen_ev['event_id']}** · "
            f"Score **{chosen_ev['risk_score']:.1f}/100**",
            unsafe_allow_html=True,
        )
        st.write(chosen_ev.get("explanation_text", ""))
        st.caption(
            f"**Traceability:** Video `{parent.get('video_name', '')}` · Session `{chosen_ev['analysis_id']}` · "
            f"Model `{parent.get('detector_key', '')}` · Tracker `{parent.get('tracker_type', '')}`"
        )

        # Quick one-click review buttons
        q1, q2, q3 = st.columns(3)
        if q1.button("Mark Genuine Conflict", type="primary", width="stretch"):
            repo.update_event_review(chosen_ev["event_id"], "genuine_conflict", chosen_ev.get("review_notes", ""))
            st.success("Marked Genuine Conflict.")
            st.rerun()
        if q2.button("Mark False Positive", width="stretch"):
            repo.update_event_review(chosen_ev["event_id"], "false_positive", chosen_ev.get("review_notes", ""))
            st.success("Marked False Positive.")
            st.rerun()
        if q3.button("Mark Uncertain", width="stretch"):
            repo.update_event_review(chosen_ev["event_id"], "uncertain", chosen_ev.get("review_notes", ""))
            st.success("Marked Uncertain.")
            st.rerun()

        with st.form(f"hr_notes_{chosen_ev['event_id']}"):
            cur = chosen_ev.get("review_status", "unreviewed")
            new_st = st.selectbox("Full Status", REVIEW_STATUS_OPTIONS, index=REVIEW_STATUS_OPTIONS.index(cur) if cur in REVIEW_STATUS_OPTIONS else 0)
            notes = st.text_area("Reviewer Notes", value=chosen_ev.get("review_notes", ""), placeholder="e.g., Roadside tarp misclassified as car; not a real vehicle conflict.")
            if st.form_submit_button("Save Status & Notes"):
                repo.update_event_review(chosen_ev["event_id"], new_st, notes)
                st.success(f"Saved `{new_st}` for `{chosen_ev['event_id']}`.")
                st.rerun()

    st.markdown("---")
    with st.expander("Optional Supervised ML Refiner (Locked Until ≥20 Human-Verified Labels)"):
        labeled = repo.list_labeled_events_for_ml()
        st.write(f"Verified `genuine_conflict` / `false_positive` records in SQLite: **{len(labeled)}**")
        if st.button("Check ML Readiness / Train Random Forest"):
            res = train_optional_review_classifier(labeled, min_samples=20)
            if res["trained"]:
                st.success(f"Trained RF ({res['sample_count']} samples): P={res['precision']}, R={res['recall']}, F1={res['f1']}")
            else:
                st.info(res["reason"])
