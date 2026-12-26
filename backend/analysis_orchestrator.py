"""End-to-end streaming video analysis orchestrator."""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.session_manager import RunControl
from backend.video_service import create_video_writer, ensure_browser_playable_mp4, probe_video
from config import (
    DEFAULT_CAMERA_MOTION_PX_THRESHOLD,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_EVENT_COOLDOWN_S,
    DEFAULT_EVENT_MERGE_WINDOW_S,
    DEFAULT_MAX_FRAMES,
    DEFAULT_MIN_TRACK_DURATION_S,
    DEFAULT_MIN_TRACK_OBS,
    DEFAULT_PET_THRESHOLD_S,
    DEFAULT_SAMPLE_FPS,
    DEFAULT_TTC_THRESHOLD_S,
    EVENT_SNAPSHOTS_DIR,
    PROCESSED_VIDEOS_DIR,
)
from database.repositories import CrossingRiskRepository
from intelligence.conflict_detector import ConflictDetector
from intelligence.motion_estimator import estimate_kinematics
from intelligence.trajectory_engine import TrajectoryEngine
from vision.calibration import CameraCalibration
from vision.detector import load_detector
from vision.frame_processor import draw_annotated_frame, estimate_camera_motion
from vision.road_segmentation import default_crossing_roi, point_in_polygon
from vision.tracker import create_tracker

logger = logging.getLogger(__name__)


@dataclass
class AnalysisConfig:
    detector_key: str = "yolox_tiny"
    tracker_type: str = "bytetrack"
    conf_threshold: float = DEFAULT_CONF_THRESHOLD
    sample_fps: float = DEFAULT_SAMPLE_FPS
    max_frames: int = DEFAULT_MAX_FRAMES
    ttc_threshold_s: float = DEFAULT_TTC_THRESHOLD_S
    pet_threshold_s: float = DEFAULT_PET_THRESHOLD_S
    cooldown_s: float = DEFAULT_EVENT_COOLDOWN_S
    merge_window_s: float = DEFAULT_EVENT_MERGE_WINDOW_S
    min_track_obs: int = DEFAULT_MIN_TRACK_OBS
    min_track_duration_s: float = DEFAULT_MIN_TRACK_DURATION_S
    roi_polygon: Optional[List[Tuple[float, float]]] = None
    calibration: CameraCalibration = field(default_factory=CameraCalibration)
    save_annotated_video: bool = True
    save_event_snapshots: bool = True
    privacy_blur_heads: bool = False
    data_source: str = "field_fixed_cctv"
    intervention_stage: str = "baseline"
    site_id: Optional[str] = None
    site_label: str = "Unassigned Site"


class AnalysisOrchestrator:
    """Runs detection -> tracking -> calibration -> trajectory -> conflict -> SQLite persistence."""

    def __init__(self, repo: Optional[CrossingRiskRepository] = None) -> None:
        self.repo = repo or CrossingRiskRepository()

    def run(
        self,
        video_path: Path,
        cfg: AnalysisConfig,
        detector_override=None,
        progress_cb: Optional[Callable[[float, int, Optional[np.ndarray], dict], None]] = None,
        run_control: Optional[RunControl] = None,
    ) -> Dict:
        meta = probe_video(video_path)
        if not meta.is_valid:
            raise ValueError(f"Invalid video: {meta.error}")

        analysis_id = f"an_{uuid.uuid4().hex[:10]}"
        roi = cfg.roi_polygon if (cfg.roi_polygon and len(cfg.roi_polygon) >= 3) else default_crossing_roi(meta.width, meta.height)

        out_video_path: Optional[Path] = None
        if cfg.save_annotated_video:
            out_video_path = PROCESSED_VIDEOS_DIR / f"{analysis_id}_annotated.mp4"

        self.repo.create_analysis(
            {
                "analysis_id": analysis_id,
                "video_name": meta.name,
                "original_video_path": str(meta.path),
                "annotated_video_path": str(out_video_path) if out_video_path else "",
                "site_id": cfg.site_id,
                "site_label": cfg.site_label,
                "data_source": cfg.data_source,
                "intervention_stage": cfg.intervention_stage,
                "detector_key": cfg.detector_key,
                "tracker_type": cfg.tracker_type,
                "is_calibrated": 1 if cfg.calibration.is_calibrated else 0,
                "calibration_json": cfg.calibration.to_dict(),
                "roi_polygon_json": [[round(float(x), 1), round(float(y), 1)] for x, y in roi],
                "video_width": meta.width,
                "video_height": meta.height,
                "video_fps": round(meta.fps, 2),
                "video_duration_s": round(meta.duration_s, 2),
                "sample_fps": float(cfg.sample_fps),
                "status": "running",
                "config_json": {
                    "conf_threshold": cfg.conf_threshold,
                    "ttc_threshold_s": cfg.ttc_threshold_s,
                    "pet_threshold_s": cfg.pet_threshold_s,
                    "max_frames": cfg.max_frames,
                    "privacy_blur_heads": cfg.privacy_blur_heads,
                },
            }
        )

        if run_control:
            run_control.is_running = True
            run_control.current_analysis_id = analysis_id

        t_start = time.perf_counter()
        cap = cv2.VideoCapture(str(meta.path))
        writer = None
        try:
            detector = detector_override or load_detector(
                model_key=cfg.detector_key,
                conf_threshold=cfg.conf_threshold,
                allow_download=False,
            )
            tracker = create_tracker(cfg.tracker_type, min_hits=2)
            traj = TrajectoryEngine()
            conflict_det = ConflictDetector(
                analysis_id=analysis_id,
                frame_width=meta.width,
                frame_height=meta.height,
                roi_polygon=roi,
                is_calibrated=cfg.calibration.is_calibrated,
                ttc_threshold_s=cfg.ttc_threshold_s,
                pet_threshold_s=cfg.pet_threshold_s,
                cooldown_s=cfg.cooldown_s,
                merge_window_s=cfg.merge_window_s,
                min_track_obs=cfg.min_track_obs,
                min_track_duration_s=cfg.min_track_duration_s,
            )
            snap_dir = EVENT_SNAPSHOTS_DIR / analysis_id
            if cfg.save_event_snapshots:
                snap_dir.mkdir(parents=True, exist_ok=True)

            stride = max(1, int(round(meta.fps / max(0.5, cfg.sample_fps))))
            effective_out_fps = max(1.0, meta.fps / stride)
            if out_video_path:
                writer, _ = create_video_writer(out_video_path, meta.width, meta.height, effective_out_fps)

            if progress_cb is not None:
                progress_cb(0.0, 0, None, {
                    "stage": "Model initialized — starting frame decoding",
                    "total_frames": min(cfg.max_frames, max(1, (meta.frame_count + stride - 1) // stride) if meta.frame_count > 0 else cfg.max_frames),
                    "timestamp_s": 0.0,
                    "active_tracks": 0,
                    "total_conflicts": 0,
                    "camera_motion_flagged": False,
                    "backend": getattr(detector, "backend_name", cfg.detector_key),
                })

            prev_gray = None
            motion_samples: List[float] = []
            camera_motion_flagged = False
            sampled_count = 0
            raw_idx = 0
            stopped_early = False

            total_est_samples = min(
                cfg.max_frames,
                max(1, (meta.frame_count + stride - 1) // stride) if meta.frame_count > 0 else cfg.max_frames,
            )

            while True:
                if run_control and run_control.should_stop():
                    stopped_early = True
                    break
                if sampled_count >= cfg.max_frames:
                    break

                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                if raw_idx % stride != 0:
                    raw_idx += 1
                    continue

                timestamp_s = raw_idx / max(meta.fps, 1.0)
                gray_small = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2GRAY)
                cam_dx_full = 0.0
                cam_dy_full = 0.0
                if prev_gray is not None:
                    mv, dx_s, dy_s = estimate_camera_motion(prev_gray, gray_small)
                    motion_samples.append(mv)
                    # Rescale median background flow vector back to full frame coordinates
                    cam_dx_full = dx_s * (meta.width / 320.0)
                    cam_dy_full = dy_s * (meta.height / 180.0)
                    if len(motion_samples) >= 3:
                        med_mv = float(np.median(motion_samples))
                        camera_motion_flagged = med_mv >= DEFAULT_CAMERA_MOTION_PX_THRESHOLD
                prev_gray = gray_small

                detections = detector.detect(frame)
                active_tracks = tracker.update(detections, raw_idx, timestamp_s)

                # Apply homography projection to active tracks if calibrated
                roi_flags: Dict[int, bool] = {}
                for tr in active_tracks:
                    roi_flags[tr.track_id] = point_in_polygon(tr.ground_point, roi)
                    if cfg.calibration.is_calibrated:
                        tr.world_point = cfg.calibration.image_to_world_m(tr.ground_point)

                # Only subtract camera background delta when camera motion is meaningful
                cam_delta = (cam_dx_full, cam_dy_full) if camera_motion_flagged else (0.0, 0.0)
                traj.update(active_tracks, roi_flags, cam_delta_px=cam_delta)
                frame_conflicts = conflict_det.step(
                    active_tracks=active_tracks,
                    traj_engine=traj,
                    frame_index=raw_idx,
                    timestamp_s=timestamp_s,
                    camera_motion_flagged=camera_motion_flagged,
                )

                annotated = None
                need_ann = writer is not None or progress_cb is not None or (
                    cfg.save_event_snapshots and any(ev.get("_is_new_peak") for ev in frame_conflicts)
                )
                if need_ann:
                    annotated = draw_annotated_frame(
                        frame_bgr=frame,
                        tracks=active_tracks,
                        trail_map=traj.get_trail_map(22),
                        roi_polygon=roi,
                        active_conflicts=frame_conflicts,
                        timestamp_s=timestamp_s,
                        is_calibrated=cfg.calibration.is_calibrated,
                        camera_motion_flagged=camera_motion_flagged,
                        privacy_blur_heads=cfg.privacy_blur_heads,
                        calibration_points=cfg.calibration.image_points if cfg.calibration.is_calibrated else None,
                    )
                    if writer is not None:
                        writer.write(annotated)
                    if cfg.save_event_snapshots:
                        for ev in frame_conflicts:
                            if ev.get("_is_new_peak"):
                                sp = snap_dir / f"{ev['event_id']}.png"
                                cv2.imwrite(str(sp), annotated)
                                # Propagate snapshot path back to canonical event stored in conflict_det.events
                                for stored in reversed(conflict_det.events):
                                    if stored["event_id"] == ev["event_id"]:
                                        stored["snapshot_path"] = str(sp)
                                        break

                sampled_count += 1
                if progress_cb is not None:
                    frac = min(1.0, sampled_count / max(1, total_est_samples))
                    live_stats = {
                        "stage": "Detecting, tracking & analyzing traffic conflicts",
                        "total_frames": total_est_samples,
                        "timestamp_s": timestamp_s,
                        "active_tracks": len(active_tracks),
                        "total_conflicts": len(conflict_det.events),
                        "camera_motion_flagged": camera_motion_flagged,
                        "backend": getattr(detector, "backend_name", cfg.detector_key),
                    }
                    progress_cb(frac, sampled_count, annotated, live_stats)

                raw_idx += 1

            if writer is not None:
                writer.release()
                writer = None

            # Transcode annotated MP4 to browser-playable H.264/yuv420p if FFmpeg is installed
            if out_video_path and out_video_path.is_file() and out_video_path.stat().st_size > 500:
                if progress_cb is not None:
                    progress_cb(0.98, sampled_count, None, {
                        "stage": "Encoding browser-compatible H.264 preview",
                        "total_frames": total_est_samples,
                        "timestamp_s": raw_idx / max(meta.fps, 1.0),
                        "active_tracks": 0,
                        "total_conflicts": len(conflict_det.events),
                        "camera_motion_flagged": camera_motion_flagged,
                        "backend": getattr(detector, "backend_name", cfg.detector_key),
                    })
                ensure_browser_playable_mp4(out_video_path, out_video_path)

            elapsed = max(0.01, time.perf_counter() - t_start)
            eff_fps = sampled_count / elapsed
            med_motion = float(np.median(motion_samples)) if motion_samples else 0.0

            # Summarize unique valid tracks (≥2 observations reduces single-frame noise)
            min_obs_count = 2 if sampled_count >= 4 else 1
            class_counts: Dict[str, int] = {}
            speeds_kmh: Dict[int, float] = {}
            motion_states: Dict[int, str] = {}
            unique_peds = 0
            unique_vehs = 0
            for tid, th in traj.tracks.items():
                if th.obs_count < min_obs_count:
                    continue
                class_counts[th.class_name] = class_counts.get(th.class_name, 0) + 1
                if th.class_name == "pedestrian":
                    unique_peds += 1
                else:
                    unique_vehs += 1
                kin_any = estimate_kinematics(th, use_world=cfg.calibration.is_calibrated)
                if kin_any:
                    motion_states[tid] = kin_any.motion_state
                if cfg.calibration.is_calibrated and kin_any and kin_any.speed_kmh is not None and kin_any.speed_kmh > 0.5:
                    speeds_kmh[tid] = kin_any.speed_kmh

            events = conflict_det.events
            for ev in events:
                ev.pop("_is_new_peak", None)
            high_n = sum(1 for e in events if e["risk_level"] == "high")
            med_n = sum(1 for e in events if e["risk_level"] == "medium")
            low_n = sum(1 for e in events if e["risk_level"] == "low")
            analyzed_dur = (raw_idx / max(meta.fps, 1.0)) if raw_idx > 0 else meta.duration_s

            self.repo.insert_events(events)
            self.repo.insert_track_summaries(
                analysis_id,
                traj.export_summaries(min_obs=min_obs_count, speeds_kmh=speeds_kmh, motion_states=motion_states),
            )
            status = "stopped" if stopped_early else "completed"
            self.repo.update_analysis(
                analysis_id,
                {
                    "detector_key": getattr(detector, "backend_name", cfg.detector_key),
                    "camera_motion_flagged": 1 if camera_motion_flagged else 0,
                    "camera_motion_median_px": round(med_motion, 2),
                    "video_duration_s": round(analyzed_dur, 2),
                    "sampled_frames": sampled_count,
                    "processing_time_s": round(elapsed, 2),
                    "effective_fps": round(eff_fps, 2),
                    "total_unique_pedestrians": unique_peds,
                    "total_unique_vehicles": unique_vehs,
                    "class_counts_json": class_counts,
                    "total_interactions": conflict_det.total_interactions,
                    "raw_candidate_triggers": conflict_det.raw_candidate_triggers,
                    "suppressed_stationary": conflict_det.suppressed_stationary,
                    "total_conflicts": len(events),
                    "high_risk_count": high_n,
                    "medium_risk_count": med_n,
                    "low_risk_count": low_n,
                    "status": status,
                },
            )
            return self.repo.get_analysis(analysis_id) or {"analysis_id": analysis_id, "status": status}

        except Exception as exc:
            logger.exception("Analysis failed for %s", video_path)
            self.repo.update_analysis(
                analysis_id,
                {"status": "failed", "error_message": str(exc)},
            )
            raise
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if run_control:
                run_control.is_running = False
