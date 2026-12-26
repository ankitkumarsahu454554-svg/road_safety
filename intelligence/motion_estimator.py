"""Velocity, heading, stationary-object classification, and jitter-robust maneuver estimation.

Key refinements over v1:
- Uses camera-motion-compensated image coordinates (`x_comp_px`, `y_comp_px`) when available.
- Classifies each track over a temporal observation window into:
    * 'unknown'             — insufficient history (< 3 obs)
    * 'moving'              — sustained net displacement and straightness
    * 'stationary_object'   — parked vehicle, roadside vendor cart, or static prop
    * 'waiting_pedestrian'  — pedestrian pausing near/in a crossing zone (NOT discarded!)
- Suppresses detector-jitter false "170-deg sudden swerve" flags on stationary objects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from config import DEFAULT_MIN_MOVING_SPEED_M_S, DEFAULT_MIN_MOVING_SPEED_PX_S
from intelligence.trajectory_engine import TrackHistory


@dataclass
class Kinematics:
    vx: float  # px/s (image-space) OR m/s (world-space)
    vy: float
    speed: float
    heading_deg: float
    is_world: bool
    speed_kmh: Optional[float]  # ONLY populated when is_world=True
    sudden_maneuver: bool
    decel_proxy: float  # Normalized speed drop ratio [0..1] or m/s^2 when calibrated
    heading_change_deg: float
    motion_state: str = "unknown"  # 'moving' | 'stationary_object' | 'waiting_pedestrian' | 'unknown'
    net_displacement: float = 0.0
    straightness_ratio: float = 0.0
    window_duration_s: float = 0.0


def _estimate_velocity_ls(ts: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> Tuple[float, float]:
    """Least-squares linear slope velocity to reject 1–2 px jitter."""
    if len(ts) < 2:
        return (0.0, 0.0)
    dt_span = float(ts[-1] - ts[0])
    if dt_span < 1e-3:
        return (0.0, 0.0)
    tc = ts - ts.mean()
    denom = float(np.dot(tc, tc))
    if denom < 1e-6:
        return (0.0, 0.0)
    vx = float(np.dot(tc, xs - xs.mean()) / denom)
    vy = float(np.dot(tc, ys - ys.mean()) / denom)
    return (vx, vy)


def _trajectory_stats(xs: np.ndarray, ys: np.ndarray) -> Tuple[float, float, float]:
    """Return (net_displacement, path_length, straightness_ratio)."""
    if len(xs) < 2:
        return (0.0, 0.0, 0.0)
    net = float(np.hypot(xs[-1] - xs[0], ys[-1] - ys[0]))
    steps = np.hypot(np.diff(xs), np.diff(ys))
    path = float(np.sum(steps))
    straight = float(net / max(path, 1e-6)) if path > 1e-3 else 0.0
    return (net, path, straight)


def classify_motion_state(
    class_name: str,
    speed: float,
    net_disp: float,
    straightness: float,
    obs_count: int,
    window_dur_s: float,
    is_world: bool,
    bbox_scale_px: float = 50.0,
    near_crossing_or_roi: bool = False,
) -> str:
    """Classify track motion state while preserving waiting pedestrians for safety screening."""
    if obs_count < 3 or window_dur_s < 0.2:
        return "unknown"

    if is_world:
        min_disp = 0.65
        min_spd = DEFAULT_MIN_MOVING_SPEED_M_S
        is_low_motion = (net_disp < min_disp) or (speed < min_spd) or (straightness < 0.35 and net_disp < 1.2)
    else:
        min_disp = max(14.0, min(40.0, 0.20 * bbox_scale_px))
        min_spd = DEFAULT_MIN_MOVING_SPEED_PX_S
        is_low_motion = (net_disp < min_disp) or (speed < min_spd) or (straightness < 0.38 and net_disp < min_disp * 1.4)

    if not is_low_motion:
        return "moving"

    if class_name == "pedestrian" and near_crossing_or_roi:
        return "waiting_pedestrian"
    return "stationary_object"


def estimate_kinematics(
    th: TrackHistory,
    use_world: bool = False,
    window: int = 8,
    near_crossing_or_roi: Optional[bool] = None,
) -> Optional[Kinematics]:
    """Estimate smoothed kinematics and motion state for a track.

    Refuses to compute `speed_kmh` unless `use_world=True` and world coordinates exist.
    """
    pts = list(th.points)[-max(window, 10) :]
    if len(pts) < 2:
        return None
    in_roi_flag = th.entered_roi if near_crossing_or_roi is None else bool(near_crossing_or_roi)
    bscale = th.latest_bbox_scale()

    if use_world:
        wpts = [p for p in pts if p.x_m is not None and p.y_m is not None]
        if len(wpts) >= 2:
            sub = wpts[-window:]
            ts = np.array([p.timestamp_s for p in sub], dtype=np.float64)
            xs = np.array([p.x_m for p in sub], dtype=np.float64)
            ys = np.array([p.y_m for p in sub], dtype=np.float64)
            vx, vy = _estimate_velocity_ls(ts, xs, ys)
            speed = float(np.hypot(vx, vy))
            if speed > 44.5:  # guard against homography horizon blow-up (>160 km/h)
                speed = 0.0
                vx = vy = 0.0
            net_d, _, straight = _trajectory_stats(xs, ys)
            w_dur = float(ts[-1] - ts[0])
            m_state = classify_motion_state(
                th.class_name, speed, net_d, straight, len(wpts), w_dur,
                is_world=True, bbox_scale_px=bscale, near_crossing_or_roi=in_roi_flag,
            )
            heading = float(np.degrees(np.arctan2(vy, vx)))
            sudden, decel, hchg = (
                _check_maneuver(wpts, is_world=True) if m_state == "moving" else (False, 0.0, 0.0)
            )
            return Kinematics(
                vx=vx, vy=vy, speed=speed, heading_deg=heading, is_world=True,
                speed_kmh=speed * 3.6, sudden_maneuver=sudden, decel_proxy=decel,
                heading_change_deg=hchg, motion_state=m_state,
                net_displacement=net_d, straightness_ratio=straight, window_duration_s=w_dur,
            )

    # Uncalibrated image-space mode (NO km/h!) using camera-motion-compensated coords
    sub = pts[-window:]
    ts = np.array([p.timestamp_s for p in sub], dtype=np.float64)
    has_comp = any(p.x_comp_px != 0.0 or p.y_comp_px != 0.0 for p in sub)
    xs = np.array([p.x_comp_px if has_comp else p.x_px for p in sub], dtype=np.float64)
    ys = np.array([p.y_comp_px if has_comp else p.y_px for p in sub], dtype=np.float64)
    vx, vy = _estimate_velocity_ls(ts, xs, ys)
    speed = float(np.hypot(vx, vy))
    net_d, _, straight = _trajectory_stats(xs, ys)
    w_dur = float(ts[-1] - ts[0])
    m_state = classify_motion_state(
        th.class_name, speed, net_d, straight, len(pts), w_dur,
        is_world=False, bbox_scale_px=bscale, near_crossing_or_roi=in_roi_flag,
    )
    heading = float(np.degrees(np.arctan2(vy, vx)))
    sudden, decel, hchg = (
        _check_maneuver(pts, is_world=False) if m_state == "moving" else (False, 0.0, 0.0)
    )
    return Kinematics(
        vx=vx, vy=vy, speed=speed, heading_deg=heading, is_world=False,
        speed_kmh=None, sudden_maneuver=sudden, decel_proxy=decel,
        heading_change_deg=hchg, motion_state=m_state,
        net_displacement=net_d, straightness_ratio=straight, window_duration_s=w_dur,
    )


def _check_maneuver(pts: list, is_world: bool) -> Tuple[bool, float, float]:
    """Detect sustained braking or swerving while rejecting bbox detection jitter."""
    if len(pts) < 6:
        return (False, 0.0, 0.0)
    total_dur = float(pts[-1].timestamp_s - pts[0].timestamp_s)
    if total_dur < 0.6:
        return (False, 0.0, 0.0)

    mid = len(pts) // 2
    p1, p2 = pts[: mid + 1], pts[mid:]
    has_comp = not is_world and any(p.x_comp_px != 0.0 or p.y_comp_px != 0.0 for p in pts)

    def _chunk_kin(chunk):
        t = np.array([p.timestamp_s for p in chunk], dtype=np.float64)
        x = np.array([(p.x_m if is_world else (p.x_comp_px if has_comp else p.x_px)) for p in chunk], dtype=np.float64)
        y = np.array([(p.y_m if is_world else (p.y_comp_px if has_comp else p.y_px)) for p in chunk], dtype=np.float64)
        vx, vy = _estimate_velocity_ls(t, x, y)
        net, _, straight = _trajectory_stats(x, y)
        return vx, vy, net, straight

    v1x, v1y, net1, str1 = _chunk_kin(p1)
    v2x, v2y, net2, str2 = _chunk_kin(p2)
    s1 = float(np.hypot(v1x, v1y))
    s2 = float(np.hypot(v2x, v2y))
    min_speed = 1.6 if is_world else 28.0
    min_half_disp = 0.5 if is_world else 10.0

    # Require genuine initial movement (not jitter) before claiming braking/swerving
    if s1 < min_speed or net1 < min_half_disp or str1 < 0.55:
        return (False, 0.0, 0.0)

    dt = max(0.25, total_dur * 0.5)
    drop_ratio = max(0.0, (s1 - s2) / max(s1, 1e-6))
    decel_val = ((s1 - s2) / dt) if is_world else drop_ratio
    decel_val = max(0.0, float(decel_val))

    braking = drop_ratio >= 0.40 and (s1 - s2) > (1.2 if is_world else 16.0)
    hchg = 0.0
    swerving = False
    if s2 >= min_speed * 0.5 and net2 >= min_half_disp and str2 >= 0.55:
        h1 = np.arctan2(v1y, v1x)
        h2 = np.arctan2(v2y, v2x)
        hchg = abs(float(np.degrees(np.arctan2(np.sin(h2 - h1), np.cos(h2 - h1)))))
        swerving = hchg >= 30.0

    return (bool(braking or swerving), decel_val, hchg)


def convergence_angle_deg(ka: Kinematics, kb: Kinematics) -> float:
    """Acute/obtuse angle between two velocity vectors in [0, 180]."""
    if ka.speed < 1e-3 or kb.speed < 1e-3:
        return 0.0
    cos_a = float(np.clip((ka.vx * kb.vx + ka.vy * kb.vy) / (ka.speed * kb.speed), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_a)))
