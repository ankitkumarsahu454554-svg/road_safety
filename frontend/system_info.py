"""Page 12 — System Information, Health Checks & Manifest Verification."""

from __future__ import annotations

import json
import os
import platform
from pathlib import Path

import pandas as pd
import streamlit as st

from backend.demo_service import load_saved_demo_manifest
from backend.video_service import get_ffmpeg_exe, get_free_disk_mb
from config import APP_VERSION, DB_PATH, LOG_PATH, MAX_UPLOAD_MB, STORAGE_DIR
from database.repositories import CrossingRiskRepository
from frontend.cache import get_model_availability
from frontend.styles import render_hero, render_kpi


def render_system_info(repo: CrossingRiskRepository) -> None:
    render_hero(
        "System Information & Health Diagnostics",
        "Inspect model availability, encoder/browser playback capability, database health, storage limits, demo manifest hashes, and runtime logs.",
        tag="System Info",
    )

    ffmpeg_exe = get_ffmpeg_exe()
    free_gb = get_free_disk_mb(STORAGE_DIR) / 1024.0
    db_ok = DB_PATH.is_file()
    db_mb = round(DB_PATH.stat().st_size / (1024 * 1024), 2) if db_ok else 0.0
    demo_state = load_saved_demo_manifest()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi("Application Version", f"v{APP_VERSION}", f"Python {platform.python_version()}", "orange")
    with c2:
        render_kpi("H.264 / FFmpeg", "AVAILABLE" if ffmpeg_exe else "MISSING", "Browser inline MP4 transcoding", "")
    with c3:
        render_kpi("Free Disk Space", f"{free_gb:.1f} GB", f"Upload cap: {MAX_UPLOAD_MB} MB", "")
    with c4:
        render_kpi("SQLite Database", "HEALTHY" if db_ok else "INIT", f"{db_mb:.2f} MB · WAL mode", "")

    st.subheader("Model Availability & Licensing")
    avail = get_model_availability()
    rows = [
        {
            "Model Key": k,
            "Display Name": v["display_name"],
            "License": v["license"],
            "Available": "YES" if v["available"] else "NO",
            "Size (MB)": f"{v['size_mb']:.2f}" if v["size_mb"] is not None else "Builtin",
            "Path": v["path"],
        }
        for k, v in avail.items()
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.subheader("Runtime Environment & Media Stack")
    st.markdown(
        f"- **OS / Host:** `{platform.platform()}` · `{os.cpu_count()}` logical CPUs\n"
        f"- **FFmpeg Binary:** `{ffmpeg_exe or 'Not found (falls back to mp4v)'}`\n"
        f"- **Streamlit Upload Limit:** `maxUploadSize = {MAX_UPLOAD_MB} MB` (configured in `.streamlit/config.toml`; CORS/XSRF remain protected)\n"
        f"- **Zero AGPL-3.0 Runtime:** Default YOLOX ONNX weights are Apache-2.0; ByteTrack & OC-SORT are clean-room MIT-style Python implementations.\n"
        f"- **Third-Party Attribution:** See `THIRD_PARTY_NOTICES.md`."
    )

    st.subheader("Persisted Real Demo Manifest Status")
    if demo_state.get("exists"):
        if demo_state.get("stale"):
            st.warning(f"Manifest STALE: {demo_state.get('reason')}")
        else:
            st.success("Persisted real demo manifest matches current sample video, model weights, and config hashes.")
        st.json(demo_state.get("manifest", {}))
    else:
        st.info(demo_state.get("reason", "No demo manifest found."))

    st.subheader("Recent Application Log Tail")
    if LOG_PATH.is_file():
        lines = LOG_PATH.read_text(encoding="utf-8", errors="ignore").splitlines()[-40:]
        st.code("\n".join(lines) or "(Log file empty)", language="text")
    else:
        st.caption("No log entries recorded yet.")
