"""Human-readable explanations for every flagged conflict event."""

from __future__ import annotations

from typing import Optional


def build_event_explanation(
    track_a_id: int,
    class_a: str,
    track_b_id: int,
    class_b: str,
    conflict_category: str,
    is_calibrated: bool,
    ttc_s: Optional[float],
    pet_s: Optional[float],
    ttcz_s: Optional[float],
    min_distance_m: Optional[float],
    min_distance_norm: Optional[float],
    convergence_angle_deg: float,
    maneuver_flag: bool,
    speed_a_kmh: Optional[float],
    speed_b_kmh: Optional[float],
    in_roi: bool,
    camera_motion_flagged: bool,
    risk_score: float,
    risk_level: str,
    recurrence_count: int = 1,
    motion_state_a: str = "unknown",
    motion_state_b: str = "unknown",
    duration_s: float = 0.0,
) -> str:
    parts = [
        f"Candidate {conflict_category} between {class_a} (#{track_a_id}, {motion_state_a}) and "
        f"{class_b} (#{track_b_id}, {motion_state_b}) — screened as {risk_level.upper()} ({risk_score:.1f}/100)."
    ]
    cues = []
    if duration_s > 0.0:
        cues.append(f"interaction window {duration_s:.1f} s")
    if ttc_s is not None:
        tag = "calibrated TTC" if is_calibrated else "uncalibrated image-space TTC proxy"
        cues.append(f"{tag} ≈ {ttc_s:.2f} s")
    if pet_s is not None:
        cues.append(f"crossing-zone PET = {pet_s:.2f} s" + (" (simultaneous overlap)" if pet_s == 0 else ""))
    if ttcz_s is not None and ttc_s is None:
        cues.append(f"TTCZ ≈ {ttcz_s:.2f} s")
    if is_calibrated and min_distance_m is not None:
        cues.append(f"road-plane separation ≈ {min_distance_m:.2f} m")
    elif min_distance_norm is not None:
        cues.append(f"relative bbox proximity = {min_distance_norm:.2f}× object scale")
    cues.append(f"path convergence angle {convergence_angle_deg:.0f}°")
    if maneuver_flag:
        cues.append("sudden braking/swerving cue detected")
    if is_calibrated and (speed_a_kmh is not None or speed_b_kmh is not None):
        sp = []
        if speed_a_kmh is not None:
            sp.append(f"{class_a} {speed_a_kmh:.0f} km/h")
        if speed_b_kmh is not None:
            sp.append(f"{class_b} {speed_b_kmh:.0f} km/h")
        cues.append("est. speed: " + ", ".join(sp))
    if in_roi:
        cues.append("inside crossing ROI")
    if recurrence_count >= 2:
        cues.append(f"hotspot recurrence ({recurrence_count} events in cell)")

    parts.append("Evidence: " + "; ".join(cues) + ".")
    if not is_calibrated:
        parts.append("Note: uncalibrated mode — no physical meters or km/h claimed.")
    if camera_motion_flagged:
        parts.append("Caution: camera motion detected; treat static-zone PET/TTC as lower-confidence.")
    return " ".join(parts)
