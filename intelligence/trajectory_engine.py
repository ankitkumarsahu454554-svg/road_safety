"""Per-track trajectory history management with jitter smoothing."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from database.models import TrackState


@dataclass
class TrackPoint:
    frame_index: int
    timestamp_s: float
    x_px: float
    y_px: float
    bbox_h: float
    bbox_w: float
    confidence: float
    x_m: Optional[float] = None
    y_m: Optional[float] = None
    # Cumulative camera-background offset subtracted to produce camera-compensated coords
    x_comp_px: float = 0.0
    y_comp_px: float = 0.0


@dataclass
class TrackHistory:
    track_id: int
    class_name: str
    points: Deque[TrackPoint] = field(default_factory=lambda: deque(maxlen=90))
    all_conf: List[float] = field(default_factory=list)
    class_votes: Dict[str, int] = field(default_factory=dict)
    entered_roi: bool = False
    first_time_s: float = 0.0
    last_time_s: float = 0.0
    obs_count: int = 0
    # Downsampled path for storage/visualization
    stored_path: List[List[float]] = field(default_factory=list)

    def add(self, ts: TrackState, in_roi: bool = False, cum_cam_offset_px: Tuple[float, float] = (0.0, 0.0)) -> None:
        x1, y1, x2, y2 = ts.bbox
        gx, gy = ts.ground_point
        xm, ym = (ts.world_point[0], ts.world_point[1]) if ts.world_point else (None, None)
        tp = TrackPoint(
            frame_index=ts.frame_index,
            timestamp_s=ts.timestamp_s,
            x_px=gx,
            y_px=gy,
            bbox_h=max(1.0, float(y2 - y1)),
            bbox_w=max(1.0, float(x2 - x1)),
            confidence=ts.confidence,
            x_m=xm,
            y_m=ym,
            x_comp_px=gx - cum_cam_offset_px[0],
            y_comp_px=gy - cum_cam_offset_px[1],
        )
        if self.obs_count == 0:
            self.first_time_s = ts.timestamp_s
        self.last_time_s = ts.timestamp_s
        self.obs_count += 1
        self.points.append(tp)
        self.all_conf.append(ts.confidence)
        self.class_votes[ts.class_name] = self.class_votes.get(ts.class_name, 0) + 1
        self.class_name = max(self.class_votes, key=self.class_votes.get)
        if in_roi:
            self.entered_roi = True
        if len(self.stored_path) < 120:
            self.stored_path.append([round(gx, 1), round(gy, 1), round(ts.timestamp_s, 2)])

    @property
    def duration_s(self) -> float:
        return max(0.0, float(self.last_time_s - self.first_time_s))

    @property
    def avg_confidence(self) -> float:
        return float(np.mean(self.all_conf)) if self.all_conf else 0.0

    def recent_trail_px(self, n: int = 22) -> List[Tuple[float, float]]:
        pts = list(self.points)[-n:]
        return [(p.x_px, p.y_px) for p in pts]

    def smoothed_position(self, world: bool = False, window: int = 3) -> Optional[Tuple[float, float]]:
        pts = list(self.points)[-window:]
        if not pts:
            return None
        if world:
            wpts = [(p.x_m, p.y_m) for p in pts if p.x_m is not None and p.y_m is not None]
            if not wpts:
                return None
            return (float(np.mean([p[0] for p in wpts])), float(np.mean([p[1] for p in wpts])))
        return (float(np.mean([p.x_px for p in pts])), float(np.mean([p.y_px for p in pts])))

    def latest_bbox_scale(self) -> float:
        if not self.points:
            return 40.0
        p = self.points[-1]
        return float(max(12.0, np.hypot(p.bbox_w, p.bbox_h)))


class TrajectoryEngine:
    """Maintains all active and historical track trajectories for an analysis run."""

    def __init__(self, max_points_per_track: int = 90) -> None:
        self.max_points = max_points_per_track
        self.tracks: Dict[int, TrackHistory] = {}
        self.cum_cam_dx = 0.0
        self.cum_cam_dy = 0.0

    def reset(self) -> None:
        self.tracks.clear()
        self.cum_cam_dx = 0.0
        self.cum_cam_dy = 0.0

    def update(
        self,
        active_states: List[TrackState],
        roi_flags: Dict[int, bool],
        cam_delta_px: Tuple[float, float] = (0.0, 0.0),
    ) -> None:
        self.cum_cam_dx += float(cam_delta_px[0])
        self.cum_cam_dy += float(cam_delta_px[1])
        offset = (self.cum_cam_dx, self.cum_cam_dy)
        for st in active_states:
            th = self.tracks.get(st.track_id)
            if th is None:
                th = TrackHistory(
                    track_id=st.track_id,
                    class_name=st.class_name,
                    points=deque(maxlen=self.max_points),
                )
                self.tracks[st.track_id] = th
            th.add(st, in_roi=roi_flags.get(st.track_id, False), cum_cam_offset_px=offset)

    def get_trail_map(self, n: int = 22) -> Dict[int, List[Tuple[float, float]]]:
        return {tid: th.recent_trail_px(n) for tid, th in self.tracks.items()}

    def export_summaries(
        self,
        min_obs: int = 2,
        speeds_kmh: Optional[Dict[int, float]] = None,
        motion_states: Optional[Dict[int, str]] = None,
    ) -> List[dict]:
        out = []
        for tid, th in self.tracks.items():
            if th.obs_count < min_obs:
                continue
            out.append(
                {
                    "track_id": tid,
                    "class_name": th.class_name,
                    "first_time_s": round(th.first_time_s, 3),
                    "last_time_s": round(th.last_time_s, 3),
                    "obs_count": th.obs_count,
                    "avg_conf": round(th.avg_confidence, 3),
                    "entered_roi": th.entered_roi,
                    "motion_state": (motion_states or {}).get(tid, "unknown"),
                    "mean_speed_kmh": round(speeds_kmh[tid], 2) if (speeds_kmh and tid in speeds_kmh) else None,
                    "path": th.stored_path,
                }
            )
        return out
