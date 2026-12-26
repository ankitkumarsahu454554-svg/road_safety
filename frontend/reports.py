"""MODULE 8 — Reports & Multi-Format Export Center."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from backend.report_service import ReportService
from database.repositories import CrossingRiskRepository
from frontend.styles import render_disclaimer, render_hero, render_workflow_strip


def render_reports(repo: CrossingRiskRepository) -> None:
    render_hero(
        "Reports & Export Center",
        "Export annotated MP4 video, conflict-event CSV ledger, structured JSON bundle, and PDF road-safety screening assessment.",
        tag="MODULE 8 · AUDIT DELIVERABLES",
    )
    render_workflow_strip(active_index=5)
    render_disclaimer()

    analyses = repo.list_analyses(limit=100)
    if not analyses:
        st.info("No analyses found yet. Process a road video first.")
        return

    a_map = {f"{a['analysis_id']} — {a['video_name']} ({a.get('total_conflicts', 0)} conflicts)": a for a in analyses}
    chosen = a_map[st.selectbox("Select Analysis Run to Export", list(a_map.keys()))]
    aid = chosen["analysis_id"]

    if st.button("Generate PDF, CSV & JSON Report Bundle", type="primary"):
        with st.spinner("Generating assessment PDF with embedded charts..."):
            try:
                bundle = ReportService(repo=repo).build_bundle(aid)
                st.session_state[f"bundle_{aid}"] = {k: str(v) for k, v in bundle.items()}
                st.success("Report bundle generated successfully!")
            except Exception as exc:
                st.error(f"Report generation failed: {exc}")

    bundle_paths = st.session_state.get(f"bundle_{aid}")
    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:
        st.markdown("#### PDF Assessment")
        if bundle_paths and Path(bundle_paths["pdf"]).exists():
            p = Path(bundle_paths["pdf"])
            st.download_button("Download PDF", p.read_bytes(), file_name=p.name, mime="application/pdf", width="stretch")
        else:
            st.caption("Click **Generate** above.")

    with c2:
        st.markdown("#### CSV Ledger")
        if bundle_paths and Path(bundle_paths["csv"]).exists():
            p = Path(bundle_paths["csv"])
            st.download_button("Download CSV", p.read_bytes(), file_name=p.name, mime="text/csv", width="stretch")
        else:
            st.caption("Click **Generate** above.")

    with c3:
        st.markdown("#### Human Review CSV")
        if bundle_paths and bundle_paths.get("review_csv") and Path(bundle_paths["review_csv"]).exists():
            p = Path(bundle_paths["review_csv"])
            st.download_button("Review Sheet", p.read_bytes(), file_name=p.name, mime="text/csv", width="stretch")
        else:
            st.caption("Click **Generate** above.")

    with c4:
        st.markdown("#### JSON Bundle")
        if bundle_paths and Path(bundle_paths["json"]).exists():
            p = Path(bundle_paths["json"])
            st.download_button("Download JSON", p.read_bytes(), file_name=p.name, mime="application/json", width="stretch")
        else:
            st.caption("Click **Generate** above.")

    with c5:
        st.markdown("#### Annotated MP4")
        mp4_raw = str(chosen.get("annotated_video_path") or "").strip()
        mp4 = Path(mp4_raw) if mp4_raw else None
        if mp4 is not None and mp4.is_file() and mp4.stat().st_size > 0:
            st.download_button("Download MP4", mp4.read_bytes(), file_name=mp4.name, mime="video/mp4", width="stretch")
        else:
            st.caption("No MP4 stored for this run.")

    if st.button("Delete Selected Analysis Record", type="secondary"):
        repo.delete_analysis(aid)
        st.session_state.pop(f"bundle_{aid}", None)
        st.success(f"Deleted analysis `{aid}` from local SQLite.")
        st.rerun()
