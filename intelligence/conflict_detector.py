"""Conflict detector v2: motion-aware, class-aware, low-false-positive screening engine.

Key upgrades over v1:
1. Separates object detections -> tracked interactions -> candidate conflicts -> human-confirmed conflicts.
2. Classifies tracks into `moving`, `waiting_pedestrian`, `stationary_object`, or `unknown`.
   Suppresses stationary-vs-stationary pairs (e.g., parked vendor carts) and non-converging
   passes beside parked vehicles while STILL catching moving vehicles aimed at waiting pedestrians.
3. Fixes wide-ROI `ttcz=0.0` false triggers (TTCZ only counts when closing from OUTSIDE the zone).
4. Requires minimum track persistence (`min_track_obs`, `min_track_duration_s`) before firing.
5. Suppresses parallel same-direction passes and pure bounding-box-proximity false alarms.
6. Merges repeated/fragmented detections across track ID switches by `(sorted_classes, spatial_cell, merge_window_s)`
   and records explicit `start_time_s`, `end_time_s`, `duration_s`, `obs_frames`, and `merged_count`.
"""

from __future__ import annotations

import uuid
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import (
    DEFAULT_EVENT_COOLDOWN_S,
    DEFAULT_EVENT_MERGE_WINDOW_S,
    DEFAULT_MIN_TRACK_DURATION_S,
    DEFAULT_MIN_TRACK_OBS,
    DEFAULT_PET_THRESHOLD_S,
    DEFAULT_PROXIMITY_METERS_THRESHOLD,
    DEFAULT_PROXIMITY_NORM_THRESHOLD,
    DEFAULT_TTC_THRESHOLD_S,
    VRU_CLASSES,
)
from database.models import TrackState
from intelligence.event_classifier import classify_conflict_category, classify_interaction_type
from intelligence.explanation_engine import build_event_explanation
from intelligence.motion_estimator import convergence_angle_deg, estimate_kinematics
from intelligence.pet_calculator import CrossingPETCalculator
from intelligence.risk_scorer import score_conflict_event
from intelligence.trajectory_engine import TrajectoryEngine
from intelligence.ttc_calculator import compute_linear_ttc, compute_ttcz
from vision.road_segmentation import distance_to_polygon_px, point_in_polygon, polygon_centroid


class ConflictDetector:
    """Identifies recurring candidate traffic conflicts between VRUs and vehicles."""

    def __init__(
        self,
        analysis_id: str,
        frame_width: int,
        frame_height: int,
        roi_polygon: Optional[List[Tuple[float, float]]] = None,
        is_calibrated: bool = False,
        ttc_threshold_s: float = DEFAULT_TTC_THRESHOLD_S,
        pet_threshold_s: float = DEFAULT_PET_THRESHOLD_S,
        proximity_norm_threshold: float = DEFAULT_PROXIMITY_NORM_THRESHOLD,
        proximity_meters_threshold: float = DEFAULT_PROXIMITY_METERS_THRESHOLD,
        cooldown_s: float = DEFAULT_EVENT_COOLDOWN_S,
        merge_window_s: float = DEFAULT_EVENT_MERGE_WINDOW_S,
        min_track_obs: int = DEFAULT_MIN_TRACK_OBS,
        min_track_duration_s: float = DEFAULT_MIN_TRACK_DURATION_S,
    ) -> None:
        self.analysis_id = analysis_id
        self.frame_width = max(1, int(frame_width))
        self.frame_height = max(1, int(frame_height))
        self.roi_polygon = roi_polygon or []
        self.zone_center = polygon_centroid(self.roi_polygon) if self.roi_polygon else (
            self.frame_width * 0.5,
            self.frame_height * 0.65,
        )
        self.is_calibrated = is_calibrated
        self.ttc_threshold_s = float(ttc_threshold_s)
        self.pet_threshold_s = float(pet_threshold_s)
        self.proximity_norm_threshold = float(proximity_norm_threshold)
        self.proximity_meters_threshold = float(proximity_meters_threshold)
        self.cooldown_s = float(cooldown_s)
        self.merge_window_s = float(merge_window_s)
        self.min_track_obs = int(min_track_obs)
        self.min_track_duration_s = float(min_track_duration_s)

        self.pet_calc = CrossingPETCalculator(pet_threshold_s=self.pet_threshold_s)
        self._last_pair_event: Dict[Tuple[int, int], Tuple[float, int]] = {}
        self._last_class_cell_event: Dict[Tuple[Tuple[str, str], Tuple[int, int]], Tuple[float, int]] = {}
        self._cell_counts: Dict[Tuple[int, int], int] = {}
        self.events: List[dict] = []

        # Diagnostic funnel counters (separates detections -> interactions -> triggers -> final merged candidates)
        self.total_interactions: int = 0
        self.raw_candidate_triggers: int = 0
        self.suppressed_stationary: int = 0

    def step(
        self,
        active_tracks: List[TrackState],
        traj_engine: TrajectoryEngine,
        frame_index: int,
        timestamp_s: float,
        camera_motion_flagged: bool = False,
    ) -> List[dict]:
        """Evaluate active track pairs; returns active candidate conflict dicts for overlay."""
        roi_flags: Dict[int, bool] = {}
        for tr in active_tracks:
            in_roi = point_in_polygon(tr.ground_point, self.roi_polygon)
            roi_flags[tr.track_id] = in_roi
            xn = tr.ground_point[0] / self.frame_width
            yn = tr.ground_point[1] / self.frame_height
            self.pet_calc.update(tr.track_id, tr.class_name, timestamp_s, in_roi, xn, yn)

        frame_conflicts: List[dict] = []
        n = len(active_tracks)
        for i in range(n):
            for j in range(i + 1, n):
                ta, tb = active_tracks[i], active_tracks[j]
                if ta.track_id == tb.track_id:
                    continue

                # Pedestrian-to-pedestrian never logged as traffic conflict
                if ta.class_name == "pedestrian" and tb.class_name == "pedestrian":
                    continue

                tha = traj_engine.tracks.get(ta.track_id)
                thb = traj_engine.tracks.get(tb.track_id)
                if tha is None or thb is None:
                    continue

                # Track persistence guard (kills short fragmented ghost IDs)
                if tha.obs_count < self.min_track_obs or thb.obs_count < self.min_track_obs:
                    continue
                if tha.duration_s < self.min_track_duration_s or thb.duration_s < self.min_track_duration_s:
                    continue

                is_vru_pair = (ta.class_name in VRU_CLASSES) or (tb.class_name in VRU_CLASSES)
                in_roi_a = roi_flags.get(ta.track_id, False)
                in_roi_b = roi_flags.get(tb.track_id, False)
                in_roi = bool(in_roi_a or in_roi_b)

                # Image-space ground-plane proximity (always computed)
                dist_px = float(
                    np.hypot(
                        ta.ground_point[0] - tb.ground_point[0],
                        ta.ground_point[1] - tb.ground_point[1],
                    )
                )
                scale_ref = max(tha.latest_bbox_scale(), thb.latest_bbox_scale())
                dist_norm = dist_px / max(16.0, scale_ref)

                # Metric separation ONLY when homography calibration is valid
                dist_m: Optional[float] = None
                use_world = False
                if self.is_calibrated and ta.world_point and tb.world_point:
                    dm = float(
                        np.hypot(
                            ta.world_point[0] - tb.world_point[0],
                            ta.world_point[1] - tb.world_point[1],
                        )
                    )
                    if np.isfinite(dm) and dm < 120.0:
                        dist_m = dm
                        use_world = True

                # Fast spatial pre-filter before kinematics
                close_prefilter = (
                    dist_m <= self.proximity_meters_threshold * 1.9
                    if (use_world and dist_m is not None)
                    else dist_norm <= self.proximity_norm_threshold * 1.9
                )
                pet_s = self.pet_calc.get_pair_pet_s(
                    ta.track_id,
                    tb.track_id,
                    timestamp_s,
                    ignore_long_dwell=True,
                )
                if pet_s is None and not close_prefilter:
                    continue

                # Count meaningful spatial interaction
                self.total_interactions += 1

                # Kinematics & motion state (camera-motion compensated in image-space mode)
                ka = estimate_kinematics(tha, use_world=use_world, near_crossing_or_roi=in_roi_a)
                kb = estimate_kinematics(thb, use_world=use_world, near_crossing_or_roi=in_roi_b)
                if ka is None or kb is None:
                    continue

                sa_state, sb_state = ka.motion_state, kb.motion_state
                if sa_state == "unknown" or sb_state == "unknown":
                    continue

                # Stationary-object & roadside-vendor suppression
                a_static = sa_state in ("stationary_object", "waiting_pedestrian")
                b_static = sb_state in ("stationary_object", "waiting_pedestrian")
                if a_static and b_static:
                    self.suppressed_stationary += 1
                    continue

                # Compute TTC (calibrated world-plane vs uncalibrated image-space proxy)
                if use_world and ta.world_point and tb.world_point:
                    col_rad = 1.45 if is_vru_pair else 1.85
                    ttc_s, miss_dist = compute_linear_ttc(
                        ta.world_point, (ka.vx, ka.vy),
                        tb.world_point, (kb.vx, kb.vy),
                        collision_radius=col_rad,
                        max_ttc_s=self.ttc_threshold_s + 0.5,
                        min_closing_speed=0.75,
                    )
                    ttc_label = "TTC (calibrated, s)"
                else:
                    col_rad_px = max(18.0, min(68.0, scale_ref * 0.42))
                    ttc_s, miss_dist = compute_linear_ttc(
                        ta.ground_point, (ka.vx, ka.vy),
                        tb.ground_point, (kb.vx, kb.vy),
                        collision_radius=col_rad_px,
                        max_ttc_s=self.ttc_threshold_s + 0.5,
                        min_closing_speed=22.0,
                    )
                    ttc_label = "TTC_img (uncalibrated proxy, s)"

                # One-static + one-moving class-aware rule:
                # - Moving vehicle passing laterally beside a parked truck/cart or safe bystander -> SUPPRESS.
                # - Moving vehicle genuinely aimed at a waiting pedestrian or stationary object's core hull -> ALLOW.
                if a_static or b_static:
                    static_cls = ta.class_name if a_static else tb.class_name
                    static_state = sa_state if a_static else sb_state
                    # Require direct projected collision envelope (strict TTC)
                    strict_ttc_limit = 2.4 if static_state == "waiting_pedestrian" else 1.6
                    tight_miss_limit = (1.15 if static_state == "waiting_pedestrian" else 0.85) if use_world else (
                        max(16.0, scale_ref * (0.34 if static_state == "waiting_pedestrian" else 0.24))
                    )
                    # Roadside stationary vehicle/cart vs passing vehicle needs very direct impact vector
                    if static_cls != "pedestrian" and not (
                        ttc_s is not None and ttc_s <= strict_ttc_limit and miss_dist <= tight_miss_limit
                    ):
                        self.suppressed_stationary += 1
                        continue
                    # Waiting pedestrian only triggers if vehicle path actually aims at the pedestrian envelope
                    if static_cls == "pedestrian" and not (
                        ttc_s is not None and ttc_s <= strict_ttc_limit and miss_dist <= tight_miss_limit
                    ):
                        self.suppressed_stationary += 1
                        continue

                # Both moving: check TTCZ strictly when approaching from OUTSIDE the crossing zone
                da_roi = distance_to_polygon_px(ta.ground_point, self.roi_polygon)
                db_roi = distance_to_polygon_px(tb.ground_point, self.roi_polygon)
                ka_px = estimate_kinematics(tha, use_world=False, near_crossing_or_roi=in_roi_a)
                kb_px = estimate_kinematics(thb, use_world=False, near_crossing_or_roi=in_roi_b)
                ttcz_a = compute_ttcz(ta.ground_point, (ka_px.vx, ka_px.vy), self.zone_center, da_roi) if ka_px else None
                ttcz_b = compute_ttcz(tb.ground_point, (kb_px.vx, kb_px.vy), self.zone_center, db_roi) if kb_px else None
                ttcz_s: Optional[float] = None
                if ttcz_a is not None and ttcz_b is not None and abs(ttcz_a - ttcz_b) <= 1.8:
                    ttcz_s = max(ttcz_a, ttcz_b)

                maneuver_flag = bool(ka.sudden_maneuver or kb.sudden_maneuver)
                max_decel = max(float(ka.decel_proxy), float(kb.decel_proxy))
                conv_ang = convergence_angle_deg(ka, kb)

                # Parallel non-converging pass filter (two moving vehicles/VRUs in adjacent lanes)
                is_parallel_pass = (sa_state == "moving" and sb_state == "moving" and conv_ang < 20.0)
                if is_parallel_pass and ttc_s is None and not maneuver_flag:
                    continue

                # Vehicle-vehicle (non-VRU) requires stricter evidence (true TTC convergence or maneuver)
                if not is_vru_pair and (ttc_s is None or ttc_s > 2.2) and not (maneuver_flag and ttc_s is not None):
                    continue

                # Trigger conditions (multi-cue surrogate safety screening)
                close_ok = (
                    dist_m <= self.proximity_meters_threshold
                    if (use_world and dist_m is not None)
                    else dist_norm <= self.proximity_norm_threshold
                )
                trig_ttc = ttc_s is not None and ttc_s <= self.ttc_threshold_s and (
                    dist_m <= self.proximity_meters_threshold * 1.45
                    if (use_world and dist_m is not None)
                    else dist_norm <= self.proximity_norm_threshold * 1.45
                )
                trig_pet = (
                    pet_s is not None
                    and pet_s <= self.pet_threshold_s
                    and close_ok
                    and (conv_ang >= 28.0 or (is_vru_pair and pet_s <= 2.0))
                    and sa_state == "moving"
                    and sb_state == "moving"
                )
                trig_ttcz = ttcz_s is not None and ttcz_s <= self.ttc_threshold_s and conv_ang >= 30.0
                trig_man = maneuver_flag and close_ok and (ttc_s is not None or (pet_s is not None and pet_s <= 2.5))

                if not (trig_ttc or trig_pet or trig_ttcz or trig_man):
                    continue

                self.raw_candidate_triggers += 1

                # Spatial cell key & pair/class-cell merging keys
                cx_norm = float(np.clip(((ta.ground_point[0] + tb.ground_point[0]) * 0.5) / self.frame_width, 0.0, 1.0))
                cy_norm = float(np.clip(((ta.ground_point[1] + tb.ground_point[1]) * 0.5) / self.frame_height, 0.0, 1.0))
                cell_key = (int(cx_norm * 8), int(cy_norm * 6))
                pair_key = (min(ta.track_id, tb.track_id), max(ta.track_id, tb.track_id))
                cls_cell_key = (tuple(sorted([ta.class_name, tb.class_name])), cell_key)

                # Merge if same track pair within cooldown OR same class pair in same/adjacent cell within merge window
                merge_idx: Optional[int] = None
                prior_pair = self._last_pair_event.get(pair_key)
                if prior_pair is not None and (timestamp_s - prior_pair[0]) <= self.cooldown_s:
                    merge_idx = prior_pair[1]
                else:
                    cls_sorted = tuple(sorted([ta.class_name, tb.class_name]))
                    best_recent_t = -1.0
                    for dcx in (-1, 0, 1):
                        for dcy in (-1, 0, 1):
                            nbr = (cell_key[0] + dcx, cell_key[1] + dcy)
                            prior_cc = self._last_class_cell_event.get((cls_sorted, nbr))
                            if prior_cc is not None and (timestamp_s - prior_cc[0]) <= self.merge_window_s:
                                if prior_cc[0] > best_recent_t:
                                    best_recent_t = prior_cc[0]
                                    merge_idx = prior_cc[1]

                is_merge = merge_idx is not None
                rec_count = self._cell_counts.get(cell_key, 0) + (0 if is_merge else 1)

                avg_conf = 0.5 * (tha.avg_confidence + thb.avg_confidence)
                min_obs = min(tha.obs_count, thb.obs_count)

                score, level, obs_q, breakdown = score_conflict_event(
                    class_a=ta.class_name,
                    class_b=tb.class_name,
                    ttc_s=ttc_s,
                    pet_s=pet_s,
                    ttcz_s=ttcz_s,
                    min_distance_m=dist_m,
                    min_distance_norm=dist_norm,
                    convergence_angle_deg=conv_ang,
                    maneuver_flag=maneuver_flag,
                    avg_conf=avg_conf,
                    min_track_obs=min_obs,
                    is_calibrated=use_world,
                    camera_motion_flagged=camera_motion_flagged,
                    recurrence_count=rec_count,
                )

                # Order VRU first for cleaner readability
                if tb.class_name == "pedestrian" and ta.class_name != "pedestrian":
                    a_id, a_cls, b_id, b_cls = tb.track_id, tb.class_name, ta.track_id, ta.class_name
                    sp_a, sp_b = kb.speed_kmh, ka.speed_kmh
                    ms_a, ms_b = sb_state, sa_state
                else:
                    a_id, a_cls, b_id, b_cls = ta.track_id, ta.class_name, tb.track_id, tb.class_name
                    sp_a, sp_b = ka.speed_kmh, kb.speed_kmh
                    ms_a, ms_b = sa_state, sb_state

                int_type = classify_interaction_type(a_cls, b_cls)
                conf_cat = classify_conflict_category(conv_ang, pet_s, in_roi)

                if is_merge and merge_idx is not None:
                    existing = self.events[merge_idx]
                    start_t = float(existing["start_time_s"])
                    end_t = max(float(existing["end_time_s"]), float(timestamp_s))
                    obs_fr = int(existing["obs_frames"]) + 1
                    merged_n = int(existing["merged_count"]) + (0 if prior_pair is not None and (timestamp_s - prior_pair[0]) <= self.cooldown_s else 1)
                else:
                    start_t = float(timestamp_s)
                    end_t = float(timestamp_s)
                    obs_fr = 1
                    merged_n = 1

                explanation = build_event_explanation(
                    track_a_id=a_id, class_a=a_cls, track_b_id=b_id, class_b=b_cls,
                    conflict_category=conf_cat, is_calibrated=use_world,
                    ttc_s=ttc_s, pet_s=pet_s, ttcz_s=ttcz_s,
                    min_distance_m=dist_m, min_distance_norm=dist_norm,
                    convergence_angle_deg=conv_ang, maneuver_flag=maneuver_flag,
                    speed_a_kmh=sp_a, speed_b_kmh=sp_b,
                    in_roi=in_roi, camera_motion_flagged=camera_motion_flagged,
                    risk_score=score, risk_level=level, recurrence_count=rec_count,
                    motion_state_a=ms_a, motion_state_b=ms_b,
                    duration_s=round(end_t - start_t, 2),
                )

                ev = {
                    "event_id": f"evt_{uuid.uuid4().hex[:10]}",
                    "analysis_id": self.analysis_id,
                    "timestamp_s": round(float(timestamp_s), 2),
                    "start_time_s": round(start_t, 2),
                    "end_time_s": round(end_t, 2),
                    "duration_s": round(max(0.0, end_t - start_t), 2),
                    "obs_frames": obs_fr,
                    "merged_count": merged_n,
                    "event_stage": "candidate_conflict",
                    "frame_index": int(frame_index),
                    "track_a_id": int(a_id),
                    "track_a_class": a_cls,
                    "track_b_id": int(b_id),
                    "track_b_class": b_cls,
                    "motion_state_a": ms_a,
                    "motion_state_b": ms_b,
                    "interaction_type": int_type,
                    "conflict_category": conf_cat,
                    "is_calibrated": use_world,
                    "ttc_s": round(float(ttc_s), 3) if ttc_s is not None else None,
                    "ttc_label": ttc_label,
                    "pet_s": round(float(pet_s), 3) if pet_s is not None else None,
                    "ttcz_s": round(float(ttcz_s), 3) if ttcz_s is not None else None,
                    "min_distance_m": round(float(dist_m), 2) if dist_m is not None else None,
                    "min_distance_norm": round(float(dist_norm), 2),
                    "convergence_angle_deg": round(float(conv_ang), 1),
                    "maneuver_flag": maneuver_flag,
                    "max_decel_proxy": round(float(max_decel), 3),
                    "speed_a_kmh": round(float(sp_a), 1) if sp_a is not None else None,
                    "speed_b_kmh": round(float(sp_b), 1) if sp_b is not None else None,
                    "center_x_norm": round(cx_norm, 4),
                    "center_y_norm": round(cy_norm, 4),
                    "in_roi": in_roi,
                    "risk_score": score,
                    "risk_level": level,
                    "obs_quality": obs_q,
                    "recurrence_count": rec_count,
                    "explanation_text": explanation,
                    "score_breakdown": breakdown,
                    "snapshot_path": "",
                    "review_status": "unreviewed",
                    "review_notes": "",
                    "_is_new_peak": True,
                }

                frame_conflicts.append(ev)

                if is_merge and merge_idx is not None:
                    existing = self.events[merge_idx]
                    existing["end_time_s"] = round(end_t, 2)
                    existing["duration_s"] = round(max(0.0, end_t - start_t), 2)
                    existing["obs_frames"] = obs_fr
                    existing["merged_count"] = merged_n
                    if score > float(existing["risk_score"]):
                        ev["event_id"] = existing["event_id"]
                        ev["snapshot_path"] = existing.get("snapshot_path", "")
                        self.events[merge_idx] = ev
                    else:
                        ev["_is_new_peak"] = False
                        ev["event_id"] = existing["event_id"]
                    self._last_pair_event[pair_key] = (timestamp_s, merge_idx)
                    self._last_class_cell_event[cls_cell_key] = (timestamp_s, merge_idx)
                else:
                    self._cell_counts[cell_key] = rec_count
                    self.events.append(ev)
                    idx_new = len(self.events) - 1
                    self._last_pair_event[pair_key] = (timestamp_s, idx_new)
                    self._last_class_cell_event[cls_cell_key] = (timestamp_s, idx_new)

        return frame_conflicts
