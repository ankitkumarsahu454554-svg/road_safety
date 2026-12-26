"""Pages 9 & 10 — Preventive Intervention Recommendations & Before-and-After Analysis."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from analytics.comparison import compare_analyses
from analytics.intervention_engine import generate_recommendations
from database.repositories import CrossingRiskRepository
from frontend.styles import provenance_badge_html, render_disclaimer, render_hero


def render_intervention_analysis(repo: CrossingRiskRepository, default_tab: str = "rec") -> None:
    if default_tab == "ba":
        render_hero(
            "Before-and-After Analysis",
            "Compare two analysis sessions from the same site using exposure-normalized rates and explicit non-causality safeguards.",
            tag="Before-and-After",
        )
    else:
        render_hero(
            "Preventive Intervention Recommendations",
            "Evidence-linked engineering investigation prompts mapped to Indian Roads Congress (IRC) & MoRTH safety standards.",
            tag="Recommendations",
        )
    render_disclaimer("Suggestions require field verification and sign-off by qualified road-safety engineers (IRC:SP:88-2019). Differences between two clips do NOT establish causation.")

    analyses = repo.list_analyses(limit=100)
    if not analyses:
        st.info("No analyses available yet. Run **RUN REAL TRAFFIC DEMO** first.")
        return

    if default_tab == "rec":
        _render_recommendations_view(repo, analyses)
    else:
        _render_before_after_view(repo, analyses)


def _render_recommendations_view(repo: CrossingRiskRepository, analyses: list) -> None:
    a_map = {f"{a['analysis_id']} — {a['video_name']}": a for a in analyses}
    sel_id = st.session_state.get("selected_analysis_id")
    default_idx = 0
    if sel_id:
        for i, a in enumerate(a_map.values()):
            if a["analysis_id"] == sel_id:
                default_idx = i
                break
    chosen = a_map[st.selectbox("Select Analysis Session", list(a_map.keys()), index=default_idx)]
    events = repo.list_events(analysis_id=chosen["analysis_id"])
    site = repo.get_site(chosen["site_id"]) if chosen.get("site_id") else None
    recs = generate_recommendations(chosen, events, site=site)

    st.markdown(provenance_badge_html(chosen.get("data_source", "")), unsafe_allow_html=True)
    if site:
        st.caption(f"Linked field survey (user-entered): **{site['site_id']} — {site['site_name']}**")
    else:
        st.caption("No field site survey linked — recommendations rely strictly on observed video evidence.")

    conf_note = "Low–Moderate (uncalibrated single clip; awaiting human review & site audit)" if not chosen.get("is_calibrated") else "Moderate (calibrated clip; requires multi-hour matched RSA verification)"
    for r in recs:
        prio = r["priority"]
        badge_cls = "cr-badge-high" if prio == "High" else ("cr-badge-medium" if prio == "Medium" else "cr-badge-low")
        st.markdown(
            f"""
            <div class="cr-card">
                <span class="cr-badge {badge_cls}">{prio.upper()}</span>
                &nbsp;&nbsp;<span style="font-size:0.78rem;color:#EA580C;font-weight:700;">{r['irc_reference']}</span>
                <h4 style="margin:6px 0 4px 0;color:#181C23;">{r['intervention']}</h4>
                <p style="margin:0 0 3px 0;font-size:0.84rem;color:#181C23;"><b>1. Observed Evidence:</b> {r['evidence']}</p>
                <p style="margin:0 0 3px 0;font-size:0.83rem;color:#374151;"><b>2. Engineering Investigation:</b> {r['rationale']}</p>
                <p style="margin:0;font-size:0.77rem;color:#64748B;"><b>3. Confidence &amp; Limitations:</b> {conf_note}. Never prescribe civil works solely from automated video screening.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_before_after_view(repo: CrossingRiskRepository, analyses: list) -> None:
    if len(analyses) < 2:
        st.info("Process at least **two analysis sessions** (baseline and follow-up) to compare them.")
        return
    a_map = {f"{a['analysis_id']} — {a['video_name']} ({a.get('intervention_stage', '')})": a for a in analyses}
    keys = list(a_map.keys())
    c1, c2 = st.columns(2)
    b_run = a_map[c1.selectbox("Baseline ('Before') Session", keys, index=min(1, len(keys) - 1))]
    a_run = a_map[c2.selectbox("Follow-Up ('After') Session", keys, index=0)]

    b_ev = repo.list_events(analysis_id=b_run["analysis_id"])
    a_ev = repo.list_events(analysis_id=a_run["analysis_id"])
    comp = compare_analyses(b_run, b_ev, a_run, a_ev)

    for w in comp["warnings"]:
        st.warning(w)

    m1, m2, m3 = st.columns(3)
    d_tot = comp["deltas_pct"]["total_conflicts"]
    d_min = comp["deltas_pct"]["conflicts_per_min"]
    d_usr = comp["deltas_pct"]["conflicts_per_100_users"]
    m1.metric("Candidate Conflicts", comp["after_counts"]["total_conflicts"], f"{d_tot:+.1f}%" if d_tot is not None else "N/A", delta_color="inverse")
    m2.metric("Candidates / min", comp["after_exposure"]["conflicts_per_min"] or "N/A", f"{d_min:+.1f}%" if d_min is not None else "N/A", delta_color="inverse")
    m3.metric("Per 100 Users", comp["after_exposure"]["conflicts_per_100_users"] or "N/A", f"{d_usr:+.1f}%" if d_usr is not None else "N/A", delta_color="inverse")

    st.dataframe(
        pd.DataFrame([
            {"Metric": "Candidate Conflicts", "Before": comp["before_counts"]["total_conflicts"], "After": comp["after_counts"]["total_conflicts"]},
            {"Metric": "High-Risk Candidates", "Before": comp["before_counts"]["high"], "After": comp["after_counts"]["high"]},
            {"Metric": "Unique Pedestrians", "Before": comp["before_counts"]["pedestrians"], "After": comp["after_counts"]["pedestrians"]},
            {"Metric": "Unique Vehicles", "Before": comp["before_counts"]["vehicles"], "After": comp["after_counts"]["vehicles"]},
            {"Metric": "Observation Duration (s)", "Before": round(comp["before_counts"]["duration_s"], 1), "After": round(comp["after_counts"]["duration_s"], 1)},
        ]),
        width="stretch", hide_index=True,
    )

    if comp["category_comparison"]:
        cdf = pd.DataFrame(comp["category_comparison"]).melt(id_vars=["category"], var_name="Period", value_name="Events")
        fig = px.bar(cdf, x="category", y="Events", color="Period", barmode="group", color_discrete_map={"before": "#1A1F29", "after": "#EA580C"})
        fig.update_layout(height=290, margin=dict(l=8, r=8, t=16, b=8), plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
        st.plotly_chart(fig, width="stretch")
