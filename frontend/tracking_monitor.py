"""Page 3 — Detection and Tracking Monitor with configurable visual overlay layers."""

from __future__ import annotations

from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from config import DEMO_DIR, REAL_DEMO_FILENAME
from database.repositories import CrossingRiskRepository
from frontend.cache import get_cached_detector
from frontend.styles import provenance_badge_html, render_hero
from vision.frame_processor import draw_annotated_frame
from vision.road_segmentation import default_crossing_roi
from vision.tracker import create_tracker


def render_tracking_monitor(repo: CrossingRiskRepository) -> None:
    render_hero(
        "Detection & Tracking Monitor",
        "Inspect live YOLOX detections, tracking IDs, trajectories, ROI boundaries, and conflict overlays with toggleable visual layers.",
        tag="Detection & Tracking",
    )

    analyses = repo.list_analyses(limit=50)
    if not analyses:
        st.info("No analyses found yet. Run **RUN REAL TRAFFIC DEMO** on the Overview Dashboard first.")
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
    st.session_state["selected_analysis_id"] = active["analysis_id"]
    st.markdown(provenance_badge_html(active.get("data_source", "")), unsafe_allow_html=True)

    # Toggleable overlay controls
    st.markdown("#### Overlay Layer Controls")
    t1, t2, t3, t4, t5, t6 = st.columns(6)
    show_boxes = t1.checkbox("Detection Boxes", value=True)
    show_ids = t2.checkbox("Track IDs", value=True)
    show_conf = t3.checkbox("Confidence", value=True)
    show_trails = t4.checkbox("Trajectories", value=True)
    show_conflicts = t5.checkbox("Conflict Markers", value=True)
    privacy_blur = t6.checkbox("Privacy Blur", value=True)

    orig_path = Path(active.get("original_video_path") or "") if active.get("original_video_path") else None
    if not orig_path or not orig_path.is_file():
        st.warning("Source video file is not available locally for interactive frame overlay inspection.")
    else:
        cap = cv2.VideoCapture(str(orig_path))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
        cap.release()

        frame_idx = st.slider("Inspect Frame Position", 0, max(0, n_frames - 1), min(max(0, n_frames - 1), n_frames // 2), 1)
        if active.get("detector_key") == "GTMockDetector":
            st.info("This session used the synthetic GT mock detector — displaying stored annotated video below.")
        else:
            # Render real single-frame detection using cached ONNX detector (zero re-loading!)
            cap = cv2.VideoCapture(str(orig_path))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            cap.release()
            if ok and frame is not None:
                det_key = "yolox_nano" if "nano" in str(active.get("detector_key", "")).lower() else "yolox_tiny"
                conf = float((active.get("config") or {}).get("conf_threshold", 0.35))
                det = get_cached_detector(det_key, conf)
                dets = det.detect(frame)
                trk = create_tracker(active.get("tracker_type", "bytetrack"), min_hits=1)
                tracks = trk.update(dets, frame_idx, frame_idx / max(fps, 1.0))

                # Pull stored trajectories & events near this timestamp for visual overlay fidelity
                t_sec = frame_idx / max(fps, 1.0)
                stored_tracks = repo.list_track_summaries(active["analysis_id"])
                trail_map = {
                    int(tr["track_id"]): [(p[0], p[1]) for p in (tr.get("path") or []) if p[2] <= t_sec][-20:]
                    for tr in stored_tracks
                }
                evs_near = [
                    e for e in repo.list_events(active["analysis_id"])
                    if float(e.get("start_time_s", e["timestamp_s"])) - 0.5 <= t_sec <= float(e.get("end_time_s", e["timestamp_s"])) + 0.5
                ]
                roi = active.get("roi_polygon") or default_crossing_roi(frame.shape[1], frame.shape[0])
                ann = draw_annotated_frame(
                    frame_bgr=frame,
                    tracks=tracks,
                    trail_map=trail_map,
                    roi_polygon=roi,
                    active_conflicts=evs_near,
                    timestamp_s=t_sec,
                    is_calibrated=bool(active.get("is_calibrated")),
                    camera_motion_flagged=bool(active.get("camera_motion_flagged")),
                    privacy_blur_heads=privacy_blur,
                    show_boxes=show_boxes,
                    show_ids=show_ids,
                    show_trails=show_trails,
                    show_conflicts=show_conflicts,
                    show_conf=show_conf,
                )
                c1, c2 = st.columns(2)
                with c1:
                    st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption=f"Original Frame #{frame_idx} (t={t_sec:.2f}s)", width="stretch")
                with c2:
                    st.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), caption=f"Overlay Output · {len(dets)} detections ({det.backend_name})", width="stretch")

    st.markdown("#### Tracked Road-User Inventory (Persisted SQLite Summaries)")
    summaries = repo.list_track_summaries(active["analysis_id"])
    if summaries:
        st.dataframe(
            pd.DataFrame([
                {
                    "Track ID": s["track_id"],
                    "Class": s["class_name"],
                    "Motion State": s.get("motion_state", "unknown"),
                    "First (s)": s["first_time_s"],
                    "Last (s)": s["last_time_s"],
                    "Obs Count": s["obs_count"],
                    "Avg Conf": s["avg_conf"],
                    "Entered ROI": "Yes" if s["entered_roi"] else "No",
                    "Speed (km/h)*": s["mean_speed_kmh"] if s["mean_speed_kmh"] is not None else "— (uncalibrated)",
                }
                for s in summaries
            ]),
            width="stretch", hide_index=True,
        )
        st.caption("*Physical speed is populated only for 4-point calibrated sessions.")
    else:
        st.info("No track summaries stored for this run.")
