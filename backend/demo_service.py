"""Bundled real traffic demo & controlled synthetic demo runner with SHA-256 manifests.

Ensures:
- Real demo results NEVER use hardcoded metrics; every number comes from actual YOLOX + tracker + SSM execution.
- Saves complete verifiable artifacts under storage/demo/.
- Detects stale artifacts when input hash, model weights hash, or pipeline config changes.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2

from backend.analysis_orchestrator import AnalysisConfig, AnalysisOrchestrator
from backend.report_service import ReportService
from backend.session_manager import RunControl
from backend.video_service import ensure_browser_playable_mp4, probe_video
from config import (
    APP_VERSION,
    DEMO_DIR,
    DEMO_SCREENSHOTS_DIR,
    MODELS_DIR,
    REAL_DEMO_ATTRIBUTION,
    REAL_DEMO_FILENAME,
    SAMPLE_VIDEOS_DIR,
    SYNTHETIC_DEMO_FILENAME,
    SYNTHETIC_GT_FILENAME,
)
from database.models import Detection
from database.repositories import CrossingRiskRepository
from reporting.csv_exporter import export_events_csv
from vision.calibration import build_homography_calibration
from vision.detector import CallableDetector

DEMO_MODEL_KEY = "yolox_tiny"
DEMO_TRACKER = "bytetrack"
DEMO_CONF = 0.35
DEMO_SAMPLE_FPS = 8.0
DEMO_MAX_FRAMES = 300  # Full 14.65s clip @ 8 FPS = ~147 sampled frames
DEMO_ENGINE_VERSION = "v3.0"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def current_demo_config() -> Dict[str, Any]:
    return {
        "engine_version": DEMO_ENGINE_VERSION,
        "app_version": APP_VERSION,
        "model_key": DEMO_MODEL_KEY,
        "tracker_type": DEMO_TRACKER,
        "conf_threshold": DEMO_CONF,
        "sample_fps": DEMO_SAMPLE_FPS,
        "max_frames": DEMO_MAX_FRAMES,
        "privacy_blur_heads": True,
        "save_annotated_video": True,
    }


def _config_fingerprint(input_hash: str, weights_hash: str, cfg_dict: Dict[str, Any]) -> str:
    payload = json.dumps(
        {"input": input_hash, "weights": weights_hash, "cfg": cfg_dict},
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def get_real_demo_video_path() -> Path:
    return SAMPLE_VIDEOS_DIR / REAL_DEMO_FILENAME


def get_synthetic_demo_paths() -> Tuple[Path, Path]:
    return SAMPLE_VIDEOS_DIR / SYNTHETIC_DEMO_FILENAME, SAMPLE_VIDEOS_DIR / SYNTHETIC_GT_FILENAME


def load_saved_demo_manifest() -> Dict[str, Any]:
    manifest_path = DEMO_DIR / "demo_run_manifest.json"
    if not manifest_path.exists():
        return {"exists": False, "stale": False, "reason": "No persisted real demo run found yet."}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"exists": False, "stale": True, "reason": f"Manifest unreadable: {exc}"}

    video_path = get_real_demo_video_path()
    weights_path = MODELS_DIR / "yolox_tiny.onnx"
    if not video_path.exists():
        return {"exists": True, "stale": True, "reason": "Bundled sample video missing.", "manifest": manifest}

    ann_mp4 = DEMO_DIR / "annotated_demo.mp4"
    if not ann_mp4.exists() or ann_mp4.stat().st_size < 1000:
        return {"exists": True, "stale": True, "reason": "Annotated demo video missing.", "manifest": manifest}

    cur_in_hash = sha256_file(video_path)
    cur_w_hash = sha256_file(weights_path) if weights_path.exists() else "missing"
    expected_fp = _config_fingerprint(cur_in_hash, cur_w_hash, current_demo_config())
    is_stale = manifest.get("config_fingerprint") != expected_fp
    reason = ""
    if is_stale:
        reason = "Saved demo artifacts were produced with a different video, model weight, or configuration."
    return {
        "exists": True,
        "stale": is_stale,
        "reason": reason,
        "manifest": manifest,
        "summary": json.loads((DEMO_DIR / "demo_summary.json").read_text(encoding="utf-8"))
        if (DEMO_DIR / "demo_summary.json").exists()
        else {},
        "events": json.loads((DEMO_DIR / "demo_events.json").read_text(encoding="utf-8"))
        if (DEMO_DIR / "demo_events.json").exists()
        else [],
    }


def run_real_traffic_demo(
    repo: CrossingRiskRepository,
    progress_cb=None,
    run_control: Optional[RunControl] = None,
    stage_cb=None,
) -> Dict[str, Any]:
    """Execute the full real YOLOX + ByteTrack + SSM pipeline on the bundled South Asian video."""
    video_path = get_real_demo_video_path()
    if not video_path.exists():
        raise FileNotFoundError(f"Bundled sample video not found: {video_path}")
    meta = probe_video(video_path)
    if not meta.is_valid:
        raise ValueError(f"Bundled sample video is invalid: {meta.error}")

    weights_path = MODELS_DIR / "yolox_tiny.onnx"
    input_hash = sha256_file(video_path)
    weights_hash = sha256_file(weights_path) if weights_path.exists() else "fallback"
    cfg_dict = current_demo_config()

    if stage_cb:
        stage_cb("Running YOLOX detection, tracking & conflict engine")

    orch = AnalysisOrchestrator(repo=repo)
    cfg = AnalysisConfig(
        detector_key=DEMO_MODEL_KEY,
        tracker_type=DEMO_TRACKER,
        conf_threshold=DEMO_CONF,
        sample_fps=DEMO_SAMPLE_FPS,
        max_frames=DEMO_MAX_FRAMES,
        save_annotated_video=True,
        save_event_snapshots=True,
        privacy_blur_heads=True,
        data_source="public_sample_dashcam",
        intervention_stage="bundled_demo",
        site_label="Bundled Real Sample — Visaitech CC BY 4.0 (clip_001)",
    )
    analysis = orch.run(video_path, cfg, progress_cb=progress_cb, run_control=run_control)
    if analysis.get("status") != "completed":
        return analysis

    aid = analysis["analysis_id"]
    events = repo.list_events(analysis_id=aid)

    if stage_cb:
        stage_cb("Generating reports, browser H.264 video & demo manifest")

    # Build reports inside storage/reports/
    bundle = ReportService(repo=repo).build_bundle(aid)

    # Persist standardized storage/demo/ bundle
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    DEMO_SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    for old_shot in DEMO_SCREENSHOTS_DIR.glob("*.png"):
        old_shot.unlink(missing_ok=True)

    # 1. Browser-compatible original preview reference
    orig_ref_path = DEMO_DIR / "original_video_reference.json"
    orig_preview_mp4 = DEMO_DIR / "original_preview.mp4"
    orig_ok, orig_codec = ensure_browser_playable_mp4(video_path, orig_preview_mp4)
    orig_ref_path.write_text(
        json.dumps(
            {
                "filename": video_path.name,
                "path": str(video_path),
                "browser_preview_path": str(orig_preview_mp4) if orig_ok else "",
                "browser_preview_codec": orig_codec,
                "sha256": input_hash,
                "width": meta.width,
                "height": meta.height,
                "fps": meta.fps,
                "frame_count": meta.frame_count,
                "duration_s": round(meta.duration_s, 2),
                "file_size_mb": meta.file_size_mb,
                "provenance": "public_sample_dashcam",
                "attribution": REAL_DEMO_ATTRIBUTION,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 2. Browser-compatible annotated_demo.mp4
    src_ann = Path(analysis.get("annotated_video_path") or "")
    dst_ann = DEMO_DIR / "annotated_demo.mp4"
    ann_codec = "unknown"
    if src_ann.is_file():
        _, ann_codec = ensure_browser_playable_mp4(src_ann, dst_ann)
        # Also point analysis record to browser-playable file for inline UI playback
        if dst_ann.is_file():
            shutil.copy2(dst_ann, src_ann)

    # 3. Demo CSV, JSON, Summary
    demo_csv = export_events_csv(events, DEMO_DIR / "demo_events.csv")
    demo_json = DEMO_DIR / "demo_events.json"
    demo_json.write_text(json.dumps(events, indent=2, default=str), encoding="utf-8")

    # 4. Screenshots (start, mid, end + top 3 peak conflict snapshots)
    saved_shots: List[str] = []
    if dst_ann.is_file():
        cap = cv2.VideoCapture(str(dst_ann))
        n_fr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        for label, frac in (("frame_early", 0.25), ("frame_mid", 0.55), ("frame_late", 0.85)):
            if n_fr > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(n_fr - 1, int(n_fr * frac))))
                ok, fr = cap.read()
                if ok and fr is not None:
                    sp = DEMO_SCREENSHOTS_DIR / f"{label}.png"
                    cv2.imwrite(str(sp), fr)
                    saved_shots.append(str(sp))
        cap.release()
    for idx, ev in enumerate(events[:3], start=1):
        sp_src = Path(ev.get("snapshot_path") or "")
        if sp_src.is_file():
            sp_dst = DEMO_SCREENSHOTS_DIR / f"event_{idx}_{ev['event_id']}.png"
            shutil.copy2(sp_src, sp_dst)
            saved_shots.append(str(sp_dst))

    summary_payload = {
        "analysis_id": aid,
        "label": "REAL SAMPLE VIDEO — AI PROCESSING RESULT",
        "video_name": video_path.name,
        "attribution": REAL_DEMO_ATTRIBUTION,
        "data_source": "public_sample_dashcam",
        "resolution": f"{meta.width}×{meta.height}",
        "duration_s": analysis.get("video_duration_s", round(meta.duration_s, 2)),
        "sampled_frames": analysis.get("sampled_frames", 0),
        "processing_time_s": analysis.get("processing_time_s", 0.0),
        "effective_fps": analysis.get("effective_fps", 0.0),
        "unique_pedestrians": analysis.get("total_unique_pedestrians", 0),
        "unique_vehicles": analysis.get("total_unique_vehicles", 0),
        "class_counts": analysis.get("class_counts", {}),
        "total_interactions": analysis.get("total_interactions", 0),
        "suppressed_stationary": analysis.get("suppressed_stationary", 0),
        "raw_candidate_triggers": analysis.get("raw_candidate_triggers", 0),
        "total_conflicts": analysis.get("total_conflicts", 0),
        "high_risk_count": analysis.get("high_risk_count", 0),
        "medium_risk_count": analysis.get("medium_risk_count", 0),
        "low_risk_count": analysis.get("low_risk_count", 0),
        "camera_motion_flagged": analysis.get("camera_motion_flagged", False),
        "camera_motion_median_px": analysis.get("camera_motion_median_px", 0.0),
        "annotated_codec": ann_codec,
        "processed_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "screenshots": saved_shots,
        "report_pdf": str(bundle["pdf"]),
        "report_csv": str(bundle["csv"]),
        "review_csv": str(bundle["review_csv"]),
        "report_json": str(bundle["json"]),
        "real_world_precision": "unmeasured (awaiting independent human review)",
        "real_world_recall": "unmeasured (awaiting independent human review)",
    }
    demo_summary_path = DEMO_DIR / "demo_summary.json"
    demo_summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # 5. Manifest with exact input & output SHA-256 hashes
    out_hashes = {}
    for p in (dst_ann, demo_csv, demo_json, demo_summary_path, orig_ref_path):
        if p.is_file():
            out_hashes[p.name] = sha256_file(p)
    manifest = {
        "schema_version": "3.0",
        "analysis_id": aid,
        "input_filename": video_path.name,
        "input_sha256": input_hash,
        "input_provenance": REAL_DEMO_ATTRIBUTION,
        "model_version": analysis.get("detector_key", DEMO_MODEL_KEY),
        "weights_filename": weights_path.name if weights_path.exists() else "",
        "weights_sha256": weights_hash,
        "detection_config": {"conf_threshold": DEMO_CONF, "nms_mode": "class_agnostic_vehicle_with_rider_filter"},
        "tracking_config": {"tracker": DEMO_TRACKER, "min_hits": 2, "class_compatibility_gated": True},
        "conflict_engine_config": {
            "version": DEMO_ENGINE_VERSION,
            "stationary_suppression": True,
            "merge_window_s": 3.0,
            "min_track_obs": 4,
            "calibrated": False,
        },
        "frame_sampling": {"sample_fps": DEMO_SAMPLE_FPS, "max_frames": DEMO_MAX_FRAMES},
        "config_fingerprint": _config_fingerprint(input_hash, weights_hash, cfg_dict),
        "processed_at_utc": summary_payload["processed_at_utc"],
        "runtime_s": analysis.get("processing_time_s", 0.0),
        "effective_fps": analysis.get("effective_fps", 0.0),
        "annotated_codec": ann_codec,
        "output_hashes": out_hashes,
    }
    (DEMO_DIR / "demo_run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {"analysis": analysis, "events": events, "summary": summary_payload, "manifest": manifest}


def run_synthetic_demo(
    repo: CrossingRiskRepository,
    progress_cb=None,
    run_control: Optional[RunControl] = None,
) -> Dict[str, Any]:
    """Run the controlled synthetic crossing video + 18-scenario GT benchmark (strictly separate from real track)."""
    import scripts.expanded_benchmark as eb

    syn_mp4, syn_gt_path = get_synthetic_demo_paths()
    if not syn_mp4.is_file() or not syn_gt_path.is_file():
        raise FileNotFoundError("Synthetic benchmark files missing in assets/sample_videos/.")

    gt = json.loads(syn_gt_path.read_text(encoding="utf-8"))
    f_idx = {"i": 0}
    frames_gt = gt["frames"]

    def _gt_det(_fr):
        idx = min(len(frames_gt) - 1, f_idx["i"])
        f_idx["i"] += 2
        return [
            Detection(tuple(o["bbox"]), 0.92, 0 if o["class_name"] == "pedestrian" else 2, o["class_name"])
            for o in frames_gt[idx]["objects"]
        ]

    cal = build_homography_calibration(
        [tuple(p) for p in gt["calibration_quad"]],
        gt["calibration_real_width_m"],
        gt["calibration_real_length_m"],
    )
    orch = AnalysisOrchestrator(repo=repo)
    cfg = AnalysisConfig(
        detector_key="gt_mock",
        tracker_type="bytetrack",
        sample_fps=7.5,
        roi_polygon=[tuple(p) for p in gt["roi_polygon"]],
        calibration=cal,
        save_annotated_video=True,
        save_event_snapshots=True,
        data_source="synthetic_benchmark",
        intervention_stage="controlled_synthetic_demo",
        site_label="Controlled Synthetic Crossing (Known GT — Not Real Footage)",
    )
    analysis = orch.run(
        syn_mp4, cfg,
        detector_override=CallableDetector(_gt_det, "GTMockDetector"),
        progress_cb=progress_cb, run_control=run_control,
    )
    src_ann = Path(analysis.get("annotated_video_path") or "")
    if src_ann.is_file():
        dst_syn = DEMO_DIR / "annotated_synthetic_demo.mp4"
        ensure_browser_playable_mp4(src_ann, dst_syn)
        if dst_syn.is_file():
            shutil.copy2(dst_syn, src_ann)

    events = repo.list_events(analysis["analysis_id"])
    bench_18 = eb.run_expanded_benchmark("bytetrack")
    return {
        "analysis": analysis,
        "events": events,
        "planted_gt": gt.get("expected_conflicts", []),
        "expanded_benchmark": bench_18,
    }
