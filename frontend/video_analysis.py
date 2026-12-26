"""Page 2 — Live Demo / Video Analysis (Real Demo, Synthetic Test & Streaming Upload)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from backend.analysis_orchestrator import AnalysisConfig, AnalysisOrchestrator
from backend.demo_service import (
    DEMO_CONF,
    DEMO_MODEL_KEY,
    DEMO_SAMPLE_FPS,
    DEMO_TRACKER,
    get_real_demo_video_path,
    get_synthetic_demo_paths,
    load_saved_demo_manifest,
    run_real_traffic_demo,
    run_synthetic_demo,
)
from backend.video_service import (
    ensure_browser_playable_mp4,
    get_free_disk_mb,
    read_preview_frame,
    save_uploaded_stream,
)
from config import (
    DATA_SOURCE_LABELS,
    DEMO_DIR,
    MAX_RECOMMENDED_DURATION_S,
    MAX_UPLOAD_MB,
    MODEL_REGISTRY,
    MODELS_DIR,
    REAL_DEMO_ATTRIBUTION,
    RISK_COLORS_HEX,
    SUPPORTED_VIDEO_EXTS,
)
from database.repositories import CrossingRiskRepository
from frontend.cache import (
    get_cached_detector,
    get_cached_video_metadata,
    get_job_manager,
)
from frontend.styles import provenance_badge_html, render_disclaimer, render_hero, render_kpi
from vision.calibration import CameraCalibration, build_homography_calibration
from vision.detector import download_model_weights
from vision.road_segmentation import default_crossing_roi


def _draw_roi_preview(frame_bgr: np.ndarray, roi_pts: List[Tuple[float, float]], cal_pts=None) -> np.ndarray:
    canvas = frame_bgr.copy()
    if len(roi_pts) >= 3:
        arr = np.array(roi_pts, dtype=np.int32).reshape((-1, 1, 2))
        ov = canvas.copy()
        cv2.fillPoly(ov, [arr], (12, 88, 234))  # safety orange in BGR
        cv2.addWeighted(ov, 0.18, canvas, 0.82, 0, canvas)
        cv2.polylines(canvas, [arr], True, (12, 88, 234), 2, cv2.LINE_AA)
    if cal_pts and len(cal_pts) == 4:
        carr = np.array(cal_pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [carr], True, (50, 200, 90), 2, cv2.LINE_AA)
        for idx, (x, y) in enumerate(cal_pts, start=1):
            cv2.circle(canvas, (int(x), int(y)), 5, (50, 200, 90), -1)
            cv2.putText(canvas, f"P{idx}", (int(x) + 6, int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 230, 95), 2)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def _render_live_job_panel(repo: CrossingRiskRepository) -> bool:
    """Thread-safe live telemetry fragment; returns True if a background job is currently running."""
    jm = get_job_manager()
    snap = jm.get_snapshot()
    if snap.status == "idle":
        return False

    if snap.status == "running":
        st.markdown(f"#### Live Job Progress — `{snap.job_name}`")
        st.progress(max(0.0, min(1.0, float(snap.progress))), text=f"{snap.stage}")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Frames", f"{snap.processed_frames} / {snap.total_frames or '?'}")
        m2.metric("Speed", f"{snap.current_fps:.1f} FPS" if snap.current_fps > 0 else "—")
        m3.metric("Elapsed", f"{snap.elapsed_s:.1f} s")
        m4.metric("ETA", f"{snap.eta_s:.1f} s" if snap.eta_s is not None else "Calculating")
        m5.metric("Candidates", str(snap.candidate_conflicts))
        if snap.latest_frame_path and Path(snap.latest_frame_path).is_file():
            st.image(snap.latest_frame_path, caption=f"Live output ({snap.backend_name} | active tracks: {snap.active_tracks})", width="stretch")
        if st.button("Cancel Running Job", type="secondary"):
            jm.request_cancel()
            st.warning("Cancellation requested — stopping cleanly after current frame.")
        return True

    if snap.status == "completed":
        st.success(f"Job `{snap.job_name}` completed in {snap.elapsed_s:.1f}s (Session `{snap.analysis_id}`).")
        if snap.analysis_id:
            st.session_state["selected_analysis_id"] = snap.analysis_id
        if st.button("Dismiss Job Banner"):
            jm.clear()
            st.rerun()
        return False

    if snap.status == "cancelled":
        st.warning(f"Job `{snap.job_name}` was cancelled by user after {snap.elapsed_s:.1f}s.")
        if st.button("Dismiss Cancelled Banner"):
            jm.clear()
            st.rerun()
        return False

    if snap.status == "failed":
        st.error(f"Job `{snap.job_name}` failed: {snap.error_message}")
        if st.button("Clear Failed Status"):
            jm.clear()
            st.rerun()
        return False
    return False


def _render_result_playback(
    orig_video: Path | None,
    ann_video: Path | None,
    events: List[dict],
    key_prefix: str,
) -> None:
    """Side-by-side Original vs Annotated H.264 playback with event timestamp seeking."""
    seek_key = f"{key_prefix}_seek_s"
    if seek_key not in st.session_state:
        st.session_state[seek_key] = 0

    seek_s = int(st.session_state[seek_key])
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Original Road Video**")
        if orig_video and orig_video.is_file():
            st.video(str(orig_video), start_time=seek_s)
        else:
            st.caption("Original preview unavailable.")
    with c2:
        st.markdown(f"**Annotated AI Output** (seeking to `t={seek_s}s`)")
        if ann_video and ann_video.is_file():
            st.video(str(ann_video), start_time=seek_s)
            st.download_button(
                "Download Annotated H.264 MP4",
                data=ann_video.read_bytes(),
                file_name=ann_video.name,
                mime="video/mp4",
                key=f"{key_prefix}_dl_mp4",
            )
        else:
            st.info("No annotated video available — re-run analysis with MP4 export enabled.")

    if events:
        st.markdown("##### Event Timeline — Click any event to jump video playback")
        edf = pd.DataFrame(events)
        fig = px.scatter(
            edf, x="timestamp_s", y="risk_score", color="risk_level", size="risk_score",
            color_discrete_map=RISK_COLORS_HEX,
            hover_data=["event_id", "interaction_type", "conflict_category"],
            labels={"timestamp_s": "Timestamp (s)", "risk_score": "Screening Score"},
        )
        fig.update_layout(height=210, yaxis_range=[0, 105], margin=dict(l=8, r=8, t=10, b=8), plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
        st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_timeline")

        cols = st.columns(min(4, len(events)))
        for idx, ev in enumerate(events[:8]):
            col = cols[idx % len(cols)]
            ts_int = max(0, int(float(ev.get("start_time_s", ev["timestamp_s"]))))
            lbl = f"{ev['risk_level'].upper()} · t={ev['timestamp_s']:.1f}s ({ev['track_a_class']}–{ev['track_b_class']})"
            if col.button(lbl, key=f"{key_prefix}_jump_{ev['event_id']}", width="stretch"):
                st.session_state[seek_key] = ts_int
                st.rerun()


def _start_real_demo_job(repo: CrossingRiskRepository) -> None:
    jm = get_job_manager()
    if jm.is_running():
        st.warning("A processing job is already running. Wait or cancel it before starting another.")
        return
    live_frame_file = DEMO_DIR / "_live_preview.jpg"

    def _worker(mgr, stop_evt):
        class _Ctrl:
            def should_stop(self): return stop_evt.is_set()
            is_running = True
            current_analysis_id = None

        def _prog(frac, count, frame_ann, stats):
            fp_str = ""
            if frame_ann is not None and (count % 3 == 1 or frac >= 0.99):
                cv2.imwrite(str(live_frame_file), frame_ann, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                fp_str = str(live_frame_file)
            mgr.update(
                stage=stats.get("stage", "Processing frames"),
                progress=frac,
                processed_frames=count,
                total_frames=stats.get("total_frames", 0),
                active_tracks=stats.get("active_tracks", 0),
                candidate_conflicts=stats.get("total_conflicts", 0),
                camera_motion_flagged=stats.get("camera_motion_flagged", False),
                backend_name=stats.get("backend", ""),
                latest_frame_path=fp_str or mgr.get_snapshot().latest_frame_path,
            )

        out = run_real_traffic_demo(
            repo=repo,
            progress_cb=_prog,
            run_control=_Ctrl(),
            stage_cb=lambda s: mgr.update(stage=s),
        )
        return out["analysis"] if "analysis" in out else out

    jm.start_job("Real Traffic Demo (visaitech clip_001)", _worker)


def _start_synthetic_demo_job(repo: CrossingRiskRepository) -> None:
    jm = get_job_manager()
    if jm.is_running():
        st.warning("A processing job is already running.")
        return
    live_frame_file = DEMO_DIR / "_live_syn_preview.jpg"

    def _worker(mgr, stop_evt):
        class _Ctrl:
            def should_stop(self): return stop_evt.is_set()
            is_running = True
            current_analysis_id = None

        def _prog(frac, count, frame_ann, stats):
            fp_str = ""
            if frame_ann is not None and (count % 3 == 1):
                cv2.imwrite(str(live_frame_file), frame_ann, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                fp_str = str(live_frame_file)
            mgr.update(
                stage=stats.get("stage", "Running synthetic benchmark"),
                progress=frac,
                processed_frames=count,
                total_frames=stats.get("total_frames", 0),
                active_tracks=stats.get("active_tracks", 0),
                candidate_conflicts=stats.get("total_conflicts", 0),
                backend_name=stats.get("backend", "GTMockDetector"),
                latest_frame_path=fp_str or mgr.get_snapshot().latest_frame_path,
            )

        res = run_synthetic_demo(repo=repo, progress_cb=_prog, run_control=_Ctrl())
        return {**res["analysis"], "syn_bundle": res}

    jm.start_job("Controlled Synthetic Test", _worker)


@st.fragment(run_every=1.0)
def _polling_job_fragment(repo: CrossingRiskRepository) -> None:
    still_running = _render_live_job_panel(repo)
    if not still_running:
        return


def render_video_analysis(repo: CrossingRiskRepository) -> None:
    render_hero(
        "Live Demo & Video Analysis",
        "Run the bundled real South Asian sample clip, inspect the controlled synthetic GT test, or upload your own road crossing video.",
        tag="Live Demo & Upload",
    )
    render_disclaimer()

    # Check if triggered from Overview Dashboard CTA
    launch = st.session_state.pop("launch_action", None)
    default_tab_idx = 0
    if launch == "real_demo":
        default_tab_idx = 0
    elif launch == "synthetic_demo":
        default_tab_idx = 1
    elif launch == "upload":
        default_tab_idx = 2

    jm = get_job_manager()
    if jm.is_running():
        _polling_job_fragment(repo)
    else:
        _render_live_job_panel(repo)

    mode = st.radio(
        "Select Analysis Workflow",
        ["Real Traffic Demo (Bundled CC BY 4.0)", "Controlled Synthetic Test (Known GT)", "Upload Your Road Traffic Video"],
        index=default_tab_idx,
        horizontal=True,
    )

    # ------------------------------------------------------------------
    # MODE 1: BUNDLED REAL TRAFFIC DEMO
    # ------------------------------------------------------------------
    if mode.startswith("Real Traffic"):
        real_path = get_real_demo_video_path()
        if not real_path.is_file():
            st.error(f"Bundled real sample video is missing at `{real_path}`.")
            return
        meta = get_cached_video_metadata(str(real_path), real_path.stat().st_mtime)
        demo_state = load_saved_demo_manifest()

        st.markdown(
            f"{provenance_badge_html('public_sample_dashcam')} &nbsp; "
            f"<span style='font-size:0.82rem;color:#525B6A;'><b>File:</b> `{real_path.name}` · "
            f"{meta.width}×{meta.height} · {meta.fps:.1f} FPS header · {meta.duration_s:.1f} s · {meta.file_size_mb:.2f} MB</span>",
            unsafe_allow_html=True,
        )
        st.caption(f"**Attribution:** {REAL_DEMO_ATTRIBUTION}")

        b1, b2, _ = st.columns([1.2, 1.2, 2.0])
        if b1.button("RUN REAL TRAFFIC DEMO" if not demo_state.get("exists") else "Run Demo Again (Fresh Inference)", type="primary", width="stretch", disabled=jm.is_running()):
            _start_real_demo_job(repo)
            st.rerun()

        if demo_state.get("exists"):
            if demo_state.get("stale"):
                st.warning(f"Saved demo is outdated: {demo_state.get('reason')} Click **Run Demo Again**.")
            summ = demo_state.get("summary") or {}
            manifest = demo_state.get("manifest") or {}
            events = repo.list_events(analysis_id=summ.get("analysis_id")) if summ.get("analysis_id") else (demo_state.get("events") or [])
            st.caption(
                f"Config: `{DEMO_MODEL_KEY}` · `{DEMO_TRACKER}` · `conf={DEMO_CONF}` · `{DEMO_SAMPLE_FPS} FPS` · "
                f"Processed: `{str(summ.get('processed_at_utc', ''))[:19].replace('T', ' ')} UTC` · "
                f"Manifest SHA-256: `{str(manifest.get('input_sha256', ''))[:12]}…`"
            )
            k1, k2, k3, k4, k5 = st.columns(5)
            with k1: render_kpi("Pedestrian Tracks", str(summ.get("unique_pedestrians", 0)), "Unique tracked", "orange")
            with k2: render_kpi("Vehicle Tracks", str(summ.get("unique_vehicles", 0)), ", ".join(f"{k}:{v}" for k, v in (summ.get("class_counts") or {}).items() if k != "pedestrian") or "—", "")
            with k3: render_kpi("Candidate Conflicts", str(len(events)), f"H:{summ.get('high_risk_count',0)} M:{summ.get('medium_risk_count',0)} L:{summ.get('low_risk_count',0)}", "danger" if summ.get("high_risk_count", 0) else "muted")
            with k4: render_kpi("Actual Speed", f"{summ.get('effective_fps', 0):.1f} FPS", f"{summ.get('processing_time_s', 0):.1f} s runtime", "")
            with k5:
                rev_n = sum(1 for e in events if e.get("review_status") != "unreviewed")
                render_kpi("Human Reviewed", f"{rev_n} / {len(events)}", "Precision: unmeasured", "muted")

            orig_prev = DEMO_DIR / "original_preview.mp4"
            ann_prev = DEMO_DIR / "annotated_demo.mp4"
            _render_result_playback(orig_prev if orig_prev.is_file() else real_path, ann_prev, events, key_prefix="real_demo")

            if events:
                st.markdown("##### Candidate Event Explanations")
                for ev in events:
                    with st.expander(f"{ev['risk_level'].upper()} · t={ev['start_time_s']:.1f}–{ev['end_time_s']:.1f}s · {ev['interaction_type']} (Score {ev['risk_score']:.1f})"):
                        st.write(ev.get("explanation_text", ""))
                        st.caption(f"Tracks: `{ev['track_a_class']} #{ev['track_a_id']}` ({ev.get('motion_state_a')}) ↔ `{ev['track_b_class']} #{ev['track_b_id']}` ({ev.get('motion_state_b')}) · Review: `{ev.get('review_status')}`")
                        sp = ev.get("snapshot_path") or ""
                        if sp and Path(sp).is_file():
                            st.image(sp, width=420)

    # ------------------------------------------------------------------
    # MODE 2: CONTROLLED SYNTHETIC BENCHMARK (SEPARATE TRACK A)
    # ------------------------------------------------------------------
    elif mode.startswith("Controlled Synthetic"):
        st.markdown(provenance_badge_html("synthetic_benchmark"), unsafe_allow_html=True)
        st.caption(
            "**Track A — Strictly Separated From Real Traffic Metrics.** Evaluates tracking, motion filtering, "
            "homography math, TTC/PET edge cases, and event merging against deterministic planted trajectories."
        )
        syn_mp4, syn_gt = get_synthetic_demo_paths()
        if st.button("RUN CONTROLLED SYNTHETIC TEST", type="primary", disabled=jm.is_running()):
            _start_synthetic_demo_job(repo)
            st.rerun()

        import scripts.expanded_benchmark as eb
        bench = eb.run_expanded_benchmark("bytetrack")
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Scenarios", bench["scenario_count"])
        m2.metric("True Positives", bench["tp"])
        m3.metric("False Positives", bench["fp"])
        m4.metric("False Negatives", bench["fn"])
        m5.metric("Precision / Recall", f"{bench['precision']:.2f} / {bench['recall']:.2f}")
        m6.metric("F1 Score", f"{bench['f1']:.2f}")

        st.dataframe(
            pd.DataFrame([
                {
                    "Scenario": r["scenario"], "Category": r["category"],
                    "Expected": r["expected"], "Detected": r["detected"],
                    "TP": r["tp"], "FP": r["fp"], "FN": r["fn"],
                    "Suppressed Stationary": r["suppressed_stationary"],
                }
                for r in bench["per_scenario"]
            ]),
            width="stretch", hide_index=True,
        )
        syn_ann = DEMO_DIR / "annotated_synthetic_demo.mp4"
        if syn_mp4.is_file() and syn_ann.is_file():
            st.markdown("##### Synthetic Crossing Video Playback (Planted GT: ped–M2W ~3.0s, ped–car ~7.0s)")
            c1, c2 = st.columns(2)
            with c1: st.video(str(syn_mp4))
            with c2: st.video(str(syn_ann))

    # ------------------------------------------------------------------
    # MODE 3: STREAMING UPLOAD YOUR OWN ROAD VIDEO
    # ------------------------------------------------------------------
    else:
        st.markdown("#### Upload your road traffic video")
        st.caption(
            f"Supported: **{', '.join(sorted(e.upper().lstrip('.') for e in SUPPORTED_VIDEO_EXTS))}** · "
            f"Max size: **{MAX_UPLOAD_MB} MB** · Recommended duration on CPU laptop: **≤ {MAX_RECOMMENDED_DURATION_S // 60} min** · "
            f"Free disk: **{get_free_disk_mb() / 1024:.1f} GB** (streaming transfer — no full-file RAM copy)."
        )

        up = st.file_uploader(
            "Drag and drop or browse a road traffic video",
            type=[e.lstrip(".") for e in sorted(SUPPORTED_VIDEO_EXTS)],
            max_upload_size=MAX_UPLOAD_MB,
            key="user_video_uploader",
        )
        if up is not None:
            up_key = f"{up.name}_{up.size}"
            if st.session_state.get("uploaded_video_key") != up_key:
                try:
                    saved = save_uploaded_stream(up.name, up, max_mb=MAX_UPLOAD_MB, reported_mime=getattr(up, "type", ""))
                    st.session_state["uploaded_video_path"] = str(saved)
                    st.session_state["uploaded_video_key"] = up_key
                    st.session_state["uploaded_orig_name"] = up.name
                except Exception as exc:
                    st.error(f"Upload rejected: {exc}")
                    return

        up_path_str = st.session_state.get("uploaded_video_path")
        if not up_path_str or not Path(up_path_str).is_file():
            st.info("No custom video uploaded yet. Drag a clip above, or switch to **Real Traffic Demo** to test instantly.")
            return

        up_path = Path(up_path_str)
        meta = get_cached_video_metadata(str(up_path), up_path.stat().st_mtime)
        if not meta.is_valid:
            st.error(f"Unreadable video file: {meta.error}")
            if st.button("Remove Invalid Video"):
                up_path.unlink(missing_ok=True)
                st.session_state.pop("uploaded_video_path", None)
                st.session_state.pop("uploaded_video_key", None)
                st.rerun()
            return

        # Display metadata & preview immediately
        col_meta, col_act = st.columns([3.0, 1.0])
        with col_meta:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("File", st.session_state.get("uploaded_orig_name", meta.name)[:18])
            m2.metric("Size", f"{meta.file_size_mb:.2f} MB")
            m3.metric("Duration", f"{meta.duration_s:.1f} s")
            m4.metric("Resolution", f"{meta.width}×{meta.height}")
            m5.metric("FPS", f"{meta.fps:.1f}")
        with col_act:
            if st.button("Remove Video", width="stretch"):
                st.session_state.pop("uploaded_video_path", None)
                st.session_state.pop("uploaded_video_key", None)
                st.rerun()

        if meta.duration_s > MAX_RECOMMENDED_DURATION_S:
            st.warning(f"Long video ({meta.duration_s / 60:.1f} min). Use **Quick CPU Mode** or lower Max Duration below to keep processing responsive.")

        prev_frame = read_preview_frame(up_path, 0.15)
        with st.form("upload_analysis_form"):
            st.markdown("#### Analysis Configuration (applies only when you click Start Analysis)")
            preset = st.radio(
                "Processing Preset",
                ["Quick CPU Mode (YOLOX-Nano, 5 FPS, fast)", "Balanced Mode (YOLOX-Tiny, 8 FPS — recommended)", "Detailed Mode (YOLOX-Tiny, 10 FPS)"],
                index=1,
                horizontal=True,
            )
            c1, c2 = st.columns(2)
            with c1:
                tracker_type = st.selectbox("Tracker", ["bytetrack", "ocsort"], format_func=lambda x: "ByteTrack (Fast, occluded VRUs)" if x == "bytetrack" else "OC-SORT (Erratic 2W motion)")
                conf_thresh = st.slider("Detection Confidence", 0.20, 0.70, 0.35, 0.02)
                max_dur_s = st.number_input("Max Processing Duration (s)", 10, 600, min(120, max(15, int(meta.duration_s))), 10)
            with c2:
                roi_preset = st.selectbox("Crossing ROI", ["Mid-Lower Crossing Band", "Full Frame"])
                sites = repo.list_sites()
                site_opts = {"(Unassigned Site)": (None, "Unassigned Site")}
                for s in sites:
                    site_opts[f"{s['site_id']} — {s['site_name']}"] = (s["site_id"], s["site_name"])
                chosen_site = st.selectbox("Link to Field Site", list(site_opts.keys()))
                privacy_blur = st.checkbox("Privacy pixelation on head regions (Ped/2W)", value=True)
            submitted = st.form_submit_button("Start Analysis", type="primary", disabled=jm.is_running())

        if prev_frame is not None:
            roi_pts = default_crossing_roi(meta.width, meta.height) if roi_preset.startswith("Mid") else [
                (0.0, 0.0), (float(meta.width), 0.0), (float(meta.width), float(meta.height)), (0.0, float(meta.height))
            ]
            st.image(_draw_roi_preview(prev_frame, roi_pts), caption="Preview frame with Crossing ROI overlay", width="stretch")

        if submitted and not jm.is_running():
            if preset.startswith("Quick"):
                mk, sfps = "yolox_nano", 5.0
            elif preset.startswith("Detailed"):
                mk, sfps = "yolox_tiny", 10.0
            else:
                mk, sfps = "yolox_tiny", 8.0
            sfps = min(sfps, float(meta.fps))
            max_fr = max(15, int(round(max_dur_s * sfps)))
            sid, slbl = site_opts[chosen_site]
            det_cached = get_cached_detector(mk, conf_thresh)
            roi_pts = default_crossing_roi(meta.width, meta.height) if roi_preset.startswith("Mid") else [
                (0.0, 0.0), (float(meta.width), 0.0), (float(meta.width), float(meta.height)), (0.0, float(meta.height))
            ]
            cfg = AnalysisConfig(
                detector_key=mk,
                tracker_type=tracker_type,
                conf_threshold=conf_thresh,
                sample_fps=sfps,
                max_frames=max_fr,
                roi_polygon=roi_pts,
                calibration=CameraCalibration(),
                save_annotated_video=True,
                save_event_snapshots=True,
                privacy_blur_heads=privacy_blur,
                data_source="field_fixed_cctv",
                intervention_stage="user_upload",
                site_id=sid,
                site_label=slbl,
            )
            live_file = DEMO_DIR / "_live_upload_preview.jpg"

            def _upload_worker(mgr, stop_evt):
                class _Ctrl:
                    def should_stop(self): return stop_evt.is_set()
                    is_running = True
                    current_analysis_id = None

                def _prog(frac, count, frame_ann, stats):
                    fp_str = ""
                    if frame_ann is not None and count % 3 == 1:
                        cv2.imwrite(str(live_file), frame_ann, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                        fp_str = str(live_file)
                    mgr.update(
                        stage=stats.get("stage", "Processing uploaded video"),
                        progress=frac,
                        processed_frames=count,
                        total_frames=stats.get("total_frames", max_fr),
                        active_tracks=stats.get("active_tracks", 0),
                        candidate_conflicts=stats.get("total_conflicts", 0),
                        backend_name=stats.get("backend", mk),
                        latest_frame_path=fp_str or mgr.get_snapshot().latest_frame_path,
                    )

                return AnalysisOrchestrator(repo=repo).run(up_path, cfg, detector_override=det_cached, progress_cb=_prog, run_control=_Ctrl())

            jm.start_job(f"Upload: {st.session_state.get('uploaded_orig_name', up_path.name)}", _upload_worker)
            st.rerun()
