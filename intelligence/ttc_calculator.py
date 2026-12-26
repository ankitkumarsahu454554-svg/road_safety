"""Time-to-Collision (TTC) and Time-to-Conflict-Zone (TTCZ) calculators.

Mathematical assumptions & failure safeguards documented explicitly:
- Assumes constant velocity linear extrapolation over the horizon `[0, max_ttc_s]`.
- Handles zero relative velocity, diverging trajectories (`t_cpa <= 0`), non-intersecting
  paths (`miss_dist > collision_radius`), and parallel lane-sharing trajectories.
- Never fabricates physical seconds from uncalibrated pixels: callers MUST label
  uncalibrated image-space outputs as `TTC_img (uncalibrated proxy, s)`.
- `compute_ttcz` returns `None` when the user is already inside the zone (`dist_to_zone <= eps`)
  so two unrelated users sharing a wide ROI NEVER receive an artificial `TTCZ = 0.0 s`.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def compute_linear_ttc(
    pos_a: Tuple[float, float],
    vel_a: Tuple[float, float],
    pos_b: Tuple[float, float],
    vel_b: Tuple[float, float],
    collision_radius: float,
    max_ttc_s: float = 8.0,
    min_closing_speed: float = 0.0,
    suppress_parallel_deg: float = 18.0,
) -> Tuple[Optional[float], float]:
    """Compute linear constant-velocity Closest-Point-of-Approach (CPA) TTC.

    Returns (ttc_s or None, miss_distance_at_cpa).
    """
    p = np.array([pos_b[0] - pos_a[0], pos_b[1] - pos_a[1]], dtype=np.float64)
    v = np.array([vel_b[0] - vel_a[0], vel_b[1] - vel_a[1]], dtype=np.float64)

    dist_now = float(np.linalg.norm(p))
    v_sq = float(np.dot(v, v))
    if v_sq < 1e-6 or collision_radius <= 0.0:
        return (None, dist_now)

    # Radial closing speed: positive iff objects are genuinely moving closer together
    radial_closing = (-float(np.dot(p, v)) / dist_now) if dist_now > 1e-6 else float(np.sqrt(v_sq))
    if radial_closing <= max(1e-5, float(min_closing_speed)):
        return (None, dist_now)

    # Check if two moving objects are travelling nearly parallel side-by-side (non-converging lanes)
    va_spd = float(np.hypot(vel_a[0], vel_a[1]))
    vb_spd = float(np.hypot(vel_b[0], vel_b[1]))
    if va_spd > 1e-3 and vb_spd > 1e-3 and suppress_parallel_deg > 0.0:
        cos_ang = float(np.clip((vel_a[0] * vel_b[0] + vel_a[1] * vel_b[1]) / (va_spd * vb_spd), -1.0, 1.0))
        ang_deg = float(np.degrees(np.arccos(cos_ang)))
        if ang_deg < suppress_parallel_deg:
            # Perpendicular lateral offset between velocity direction and separation vector
            u = np.array([vel_a[0] / va_spd, vel_a[1] / va_spd], dtype=np.float64)
            lateral_sep = abs(float(p[0] * (-u[1]) + p[1] * u[0]))
            if lateral_sep > collision_radius * 0.85:
                return (None, lateral_sep)

    # Time to closest approach: t* = -(p · v) / (v · v)
    t_cpa = -float(np.dot(p, v)) / v_sq
    if t_cpa <= 0.0:
        return (None, dist_now)

    miss_vec = p + v * t_cpa
    miss_dist = float(np.linalg.norm(miss_vec))

    if dist_now <= collision_radius:
        # Already within safety envelope AND genuinely closing -> immediate proximity TTC
        return (0.05, dist_now)

    if miss_dist <= collision_radius:
        # Exact entry time into collision disk: ||p + v t|| = R
        a = v_sq
        b = 2.0 * float(np.dot(p, v))
        c = dist_now * dist_now - collision_radius * collision_radius
        disc = b * b - 4.0 * a * c
        if disc >= 0.0:
            t_hit = (-b - float(np.sqrt(disc))) / (2.0 * a)
            if 0.0 <= t_hit <= max_ttc_s:
                return (max(0.05, float(t_hit)), miss_dist)
        if t_cpa <= max_ttc_s:
            return (max(0.05, float(t_cpa)), miss_dist)

    return (None, miss_dist)


def compute_ttcz(
    pos: Tuple[float, float],
    vel: Tuple[float, float],
    zone_center: Tuple[float, float],
    dist_to_zone: float,
    max_ttcz_s: float = 8.0,
    min_closing_speed: float = 12.0,
) -> Optional[float]:
    """Compute Time-to-Conflict-Zone (s) = dist_to_zone / closing_speed toward zone center.

    Returns None if already inside the zone (`dist_to_zone <= 1e-3`) or moving slowly/away,
    preventing artificial `TTCZ = 0.0 s` triggers on unrelated co-occupied ROI frames.
    """
    if dist_to_zone <= 1e-3:
        return None
    to_zone = np.array([zone_center[0] - pos[0], zone_center[1] - pos[1]], dtype=np.float64)
    n = float(np.linalg.norm(to_zone))
    if n < 1e-3:
        return None
    unit = to_zone / n
    closing_speed = float(np.dot(np.array(vel, dtype=np.float64), unit))
    if closing_speed < max(0.5, float(min_closing_speed)):
        return None
    ttcz = float(dist_to_zone / closing_speed)
    return ttcz if 0.0 < ttcz <= max_ttcz_s else None
