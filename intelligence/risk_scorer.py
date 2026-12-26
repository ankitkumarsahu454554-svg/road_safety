"""Transparent, interpretable rule-based conflict screening risk scorer.

Outputs a 0–100 *screening indicator* (Low / Medium / High), NOT a validated
collision probability.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from config import HEAVY_VEHICLE_CLASSES, VRU_CLASSES


def _vru_asymmetry_score(class_a: str, class_b: str) -> float:
    """0–15 points reflecting physical vulnerability and vehicle mass asymmetry."""
    pair = {class_a, class_b}
    if "pedestrian" in pair:
        if pair & HEAVY_VEHICLE_CLASSES:
            return 15.0
        if "car" in pair or "three_wheeler" in pair:
            return 13.0
        if "motorcycle" in pair:
            return 11.5
        if "bicycle" in pair:
            return 7.0
        return 4.0
    if "bicycle" in pair:
        if pair & HEAVY_VEHICLE_CLASSES:
            return 14.0
        if "car" in pair or "three_wheeler" in pair:
            return 11.0
        if "motorcycle" in pair:
            return 9.5
        return 5.0
    if "motorcycle" in pair:
        if pair & HEAVY_VEHICLE_CLASSES:
            return 13.5
        if "car" in pair or "three_wheeler" in pair:
            return 10.5
        return 7.5
    if pair & HEAVY_VEHICLE_CLASSES:
        return 9.0
    return 6.0


def score_conflict_event(
    class_a: str,
    class_b: str,
    ttc_s: Optional[float],
    pet_s: Optional[float],
    ttcz_s: Optional[float],
    min_distance_m: Optional[float],
    min_distance_norm: Optional[float],
    convergence_angle_deg: float,
    maneuver_flag: bool,
    avg_conf: float,
    min_track_obs: int,
    is_calibrated: bool,
    camera_motion_flagged: bool,
    recurrence_count: int = 1,
) -> Tuple[float, str, float, Dict[str, float]]:
    """Compute transparent 0–100 screening score, level, observation quality, and breakdown."""
    # 1. Temporal separation (0–35 pts)
    direct_vals = [v for v in (ttc_s, pet_s) if v is not None and v >= 0.0]
    if direct_vals:
        t_min = min(direct_vals)
        if t_min <= 0.6:
            s_temp = 35.0
        elif t_min <= 1.2:
            s_temp = 31.0 - (t_min - 0.6) * 8.3
        elif t_min <= 2.5:
            s_temp = 26.0 - (t_min - 1.2) * 8.5
        elif t_min <= 4.0:
            s_temp = 15.0 - (t_min - 2.5) * 6.5
        else:
            s_temp = 3.0
    elif ttcz_s is not None and ttcz_s > 0.0:
        # TTCZ alone is weaker indirect evidence than direct TTC/PET -> capped at 24 pts
        if ttcz_s <= 1.0:
            s_temp = 24.0
        elif ttcz_s <= 2.0:
            s_temp = 20.0 - (ttcz_s - 1.0) * 6.0
        elif ttcz_s <= 3.5:
            s_temp = 14.0 - (ttcz_s - 2.0) * 5.0
        else:
            s_temp = 5.0
    else:
        s_temp = 6.0

    # 2. Trajectory convergence angle (0–15 pts): peak for crossing/T-bone (60–125°) & head-on (150–180°)
    ang = abs(float(convergence_angle_deg))
    if 55.0 <= ang <= 130.0:
        s_conv = 15.0
    elif ang >= 140.0:
        s_conv = 13.0
    elif 25.0 <= ang < 55.0:
        s_conv = 9.0
    elif ang < 25.0:
        s_conv = 4.5  # following / parallel stream
    else:
        s_conv = 10.5

    # 3. Relative proximity (0–15 pts)
    if is_calibrated and min_distance_m is not None:
        if min_distance_m <= 1.5:
            s_prox = 15.0
        elif min_distance_m <= 3.0:
            s_prox = 12.0 - (min_distance_m - 1.5) * 2.5
        elif min_distance_m <= 5.5:
            s_prox = 8.2 - (min_distance_m - 3.0) * 2.2
        else:
            s_prox = 1.5
    elif min_distance_norm is not None:
        if min_distance_norm <= 0.9:
            s_prox = 14.5
        elif min_distance_norm <= 1.5:
            s_prox = 11.5 - (min_distance_norm - 0.9) * 5.0
        elif min_distance_norm <= 2.6:
            s_prox = 8.5 - (min_distance_norm - 1.5) * 5.0
        else:
            s_prox = 1.5
    else:
        s_prox = 3.0

    # 4. VRU & mass asymmetry (0–15 pts)
    s_vru = _vru_asymmetry_score(class_a, class_b)

    # 5. Sudden braking/swerving proxy (0–10 pts)
    s_man = 10.0 if maneuver_flag else 0.0

    # 6. Spatial recurrence bonus (0–10 pts)
    if recurrence_count >= 4:
        s_rec = 10.0
    elif recurrence_count == 3:
        s_rec = 7.0
    elif recurrence_count == 2:
        s_rec = 4.0
    else:
        s_rec = 0.0

    raw_total = s_temp + s_conv + s_prox + s_vru + s_man + s_rec

    # Observation quality factor Q_obs in [0.65, 1.0]
    q = 1.0
    if not is_calibrated:
        q -= 0.08
    if camera_motion_flagged:
        q -= 0.14
    if avg_conf < 0.45:
        q -= 0.08
    if min_track_obs < 4:
        q -= 0.06
    q = max(0.65, min(1.0, q))

    final_score = max(0.0, min(100.0, raw_total * q))

    # Avoid artificially inflating non-VRU distant events to High
    if class_a not in VRU_CLASSES and class_b not in VRU_CLASSES and (s_temp < 18.0):
        final_score = min(final_score, 62.0)

    if final_score >= 65.0:
        level = "high"
    elif final_score >= 40.0:
        level = "medium"
    else:
        level = "low"

    breakdown = {
        "temporal_separation": round(s_temp, 1),
        "trajectory_convergence": round(s_conv, 1),
        "relative_proximity": round(s_prox, 1),
        "vru_mass_asymmetry": round(s_vru, 1),
        "sudden_maneuver": round(s_man, 1),
        "spatial_recurrence": round(s_rec, 1),
        "raw_score": round(raw_total, 1),
        "obs_quality_factor": round(q, 2),
        "final_score": round(final_score, 1),
    }
    return round(final_score, 1), level, round(q, 2), breakdown
