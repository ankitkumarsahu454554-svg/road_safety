"""Clean-room MIT-compatible multi-object trackers: ByteTrack and OC-SORT.

Both trackers operate on bounding boxes and confidence scores using a lightweight
constant-velocity Kalman filter and Hungarian linear assignment (SciPy).
No AGPL-3.0 code is used.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from config import DEFAULT_TRACK_BUFFER
from database.models import Detection, TrackState


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two (N, 4) and (M, 4) xyxy arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    xa1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    ya1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    xa2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    ya2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, xa2 - xa1) * np.maximum(0.0, ya2 - ya1)
    area_a = np.maximum(1.0, (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1]))
    area_b = np.maximum(1.0, (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1]))
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0).astype(np.float32)


def _xyxy_to_cxcywh(bbox: Tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    return np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5, max(1.0, x2 - x1), max(1.0, y2 - y1)], dtype=np.float64)


def _cxcywh_to_xyxy(state: np.ndarray) -> Tuple[float, float, float, float]:
    cx, cy, w, h = float(state[0]), float(state[1]), max(4.0, float(state[2])), max(4.0, float(state[3]))
    return (cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5)


class _Tracklet:
    """Internal track state with 8D constant-velocity Kalman filter + observation history."""

    def __init__(
        self,
        track_id: int,
        det: Detection,
        frame_index: int,
        timestamp_s: float,
    ) -> None:
        self.track_id = track_id
        self.class_counts: Dict[str, int] = {det.class_name: 1}
        self.class_name = det.class_name
        self.confidence = det.confidence
        self.last_frame = frame_index
        self.last_time_s = timestamp_s
        self.age = 1
        self.hits = 1
        self.time_since_update = 0
        self.last_obs_bbox = tuple(float(v) for v in det.bbox)
        self.obs_history: Deque[Tuple[float, float, float]] = deque(maxlen=15)  # (cx, cy, t)
        cx, cy, w, h = _xyxy_to_cxcywh(det.bbox)
        self.obs_history.append((cx, cy, timestamp_s))

        # State: [cx, cy, w, h, vx, vy, vw, vh]
        self.x = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([10.0, 10.0, 10.0, 10.0, 50.0, 50.0, 20.0, 20.0])
        self.Q = np.diag([1.0, 1.0, 1.0, 1.0, 4.0, 4.0, 1.0, 1.0])
        self.R = np.diag([6.0, 6.0, 10.0, 10.0])
        self.H = np.hstack([np.eye(4), np.zeros((4, 4))])

    def predict(self, dt_steps: float = 1.0) -> Tuple[float, float, float, float]:
        # Dampen velocity slightly when unmatched so disappeared tracks don't shoot across lanes
        if self.time_since_update > 2:
            self.x[4:8] *= 0.65
        F = np.eye(8)
        for i in range(4):
            F[i, i + 4] = dt_steps
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q
        self.age += 1
        self.time_since_update += 1
        return _cxcywh_to_xyxy(self.x[:4])

    def update(self, det: Detection, frame_index: int, timestamp_s: float, use_oc_reupdate: bool = False) -> None:
        z = _xyxy_to_cxcywh(det.bbox)
        if use_oc_reupdate and self.time_since_update > 1 and self.obs_history:
            # Observation-Centric re-update (OC-SORT): blend velocity directly from observed endpoints
            px, py, pt = self.obs_history[-1]
            dt = max(1e-3, timestamp_s - pt)
            self.x[4] = 0.5 * self.x[4] + 0.5 * ((z[0] - px) / dt) * 0.16
            self.x[5] = 0.5 * self.x[5] + 0.5 * ((z[1] - py) / dt) * 0.16

        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ self.H) @ self.P

        self.class_counts[det.class_name] = self.class_counts.get(det.class_name, 0) + 1
        self.class_name = max(self.class_counts, key=self.class_counts.get)
        self.confidence = det.confidence
        self.last_obs_bbox = tuple(float(v) for v in det.bbox)
        self.obs_history.append((float(z[0]), float(z[1]), timestamp_s))
        self.last_frame = frame_index
        self.last_time_s = timestamp_s
        self.hits += 1
        self.time_since_update = 0

    def observed_direction(self) -> Optional[np.ndarray]:
        if len(self.obs_history) < 2:
            return None
        ref = self.obs_history[max(0, len(self.obs_history) - 4)]
        cur = self.obs_history[-1]
        v = np.array([cur[0] - ref[0], cur[1] - ref[1]], dtype=np.float64)
        n = float(np.linalg.norm(v))
        if n < 2.0:
            return None
        return v / n

    def to_state(self) -> TrackState:
        x1, y1, x2, y2 = self.last_obs_bbox
        return TrackState(
            track_id=self.track_id,
            class_name=self.class_name,
            bbox=self.last_obs_bbox,
            confidence=self.confidence,
            frame_index=self.last_frame,
            timestamp_s=self.last_time_s,
            ground_point=((x1 + x2) * 0.5, float(y2)),
            age=self.age,
            hits=self.hits,
        )


def _class_mismatch_penalty(tracks: List[_Tracklet], dets: List[Detection]) -> Optional[np.ndarray]:
    """Softly discourage swapping IDs between incompatible road-user classes (e.g. motorcycle ↔ car/pedestrian)."""
    if not tracks or not dets:
        return None
    def _group(c: str) -> str:
        if c == "pedestrian":
            return "ped"
        if c in ("motorcycle", "bicycle"):
            return "2w"
        if c in ("car", "three_wheeler"):
            return "light"
        return "heavy"
    mat = np.zeros((len(tracks), len(dets)), dtype=np.float32)
    for ti, tr in enumerate(tracks):
        gt = _group(tr.class_name)
        for di, d in enumerate(dets):
            if tr.class_name == d.class_name:
                continue
            gd = _group(d.class_name)
            if gt == gd:
                mat[ti, di] = 0.08
            elif (gt == "light" and gd == "heavy") or (gt == "heavy" and gd == "light"):
                mat[ti, di] = 0.16  # allow mild COCO car<->truck flicker
            else:
                mat[ti, di] = 0.55  # strongly prevent ped<->veh or 2w<->car ID hijack
    return mat


def _match(
    track_boxes: np.ndarray,
    det_boxes: np.ndarray,
    iou_thresh: float,
    cost_bonus: Optional[np.ndarray] = None,
    max_class_penalty: float = 0.40,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    if len(track_boxes) == 0 or len(det_boxes) == 0:
        return [], list(range(len(track_boxes))), list(range(len(det_boxes)))
    ious = iou_matrix(track_boxes, det_boxes)
    cost = 1.0 - ious
    if cost_bonus is not None:
        cost = cost + cost_bonus
    row_ind, col_ind = linear_sum_assignment(cost)
    matched, u_tr, u_det = [], [], []
    matched_r, matched_c = set(), set()
    for r, c in zip(row_ind, col_ind):
        if ious[r, c] >= iou_thresh and (cost_bonus is None or cost_bonus[r, c] <= max_class_penalty):
            matched.append((int(r), int(c)))
            matched_r.add(int(r))
            matched_c.add(int(c))
    u_tr = [i for i in range(len(track_boxes)) if i not in matched_r]
    u_det = [j for j in range(len(det_boxes)) if j not in matched_c]
    return matched, u_tr, u_det


class ByteTrackTracker:
    """Two-stage ByteTrack-style tracker (MIT-compatible clean-room implementation)."""

    def __init__(
        self,
        high_thresh: float = 0.42,
        low_thresh: float = 0.12,
        match_iou_high: float = 0.22,
        match_iou_low: float = 0.15,
        track_buffer: int = DEFAULT_TRACK_BUFFER,
        min_hits: int = 1,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_iou_high = match_iou_high
        self.match_iou_low = match_iou_low
        self.track_buffer = track_buffer
        self.min_hits = min_hits
        self._tracks: List[_Tracklet] = []
        self._next_id = 1
        self.tracker_name = "bytetrack"

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def update(self, detections: List[Detection], frame_index: int, timestamp_s: float) -> List[TrackState]:
        pred_boxes = np.array([t.predict() for t in self._tracks], dtype=np.float32) if self._tracks else np.zeros((0, 4), dtype=np.float32)

        high_dets = [d for d in detections if d.confidence >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.confidence < self.high_thresh]

        # Stage 1: match existing tracks with high-confidence detections (class-compatibility gated)
        high_boxes = np.array([d.bbox for d in high_dets], dtype=np.float32) if high_dets else np.zeros((0, 4), dtype=np.float32)
        cls_pen_h = _class_mismatch_penalty(self._tracks, high_dets)
        matched_h, u_tr_idx, u_h_idx = _match(pred_boxes, high_boxes, self.match_iou_high, cost_bonus=cls_pen_h)
        for ti, di in matched_h:
            self._tracks[ti].update(high_dets[di], frame_index, timestamp_s)

        # Stage 2: recover unmatched tracks using low-confidence detections (occluded VRUs)
        if u_tr_idx and low_dets:
            rem_boxes = pred_boxes[u_tr_idx]
            low_boxes = np.array([d.bbox for d in low_dets], dtype=np.float32)
            cls_pen_l = _class_mismatch_penalty([self._tracks[i] for i in u_tr_idx], low_dets)
            matched_l, u_tr_rem, _ = _match(rem_boxes, low_boxes, self.match_iou_low, cost_bonus=cls_pen_l)
            for li, di in matched_l:
                real_ti = u_tr_idx[li]
                self._tracks[real_ti].update(low_dets[di], frame_index, timestamp_s)
            still_unmatched_tr = {u_tr_idx[i] for i in u_tr_rem}
        else:
            still_unmatched_tr = set(u_tr_idx)

        # Spawn new tracks for unmatched high-confidence detections, suppressing duplicate overlaps of compatible class
        for di in u_h_idx:
            cand = high_dets[di]
            if _overlaps_existing_track(cand.bbox, cand.class_name, self._tracks, iou_thresh=0.45):
                continue
            tr = _Tracklet(self._next_id, cand, frame_index, timestamp_s)
            self._next_id += 1
            self._tracks.append(tr)

        # Do NOT aggressively spawn noise tracks from low-confidence detections;
        # ByteTrack reserves low-confidence boxes strictly to recover existing occluded tracks.

        # Remove stale tracks
        self._tracks = [t for t in self._tracks if t.time_since_update <= self.track_buffer]

        active = [
            t.to_state()
            for t in self._tracks
            if t.time_since_update == 0 and t.hits >= self.min_hits
        ]
        return active


class OCSORTTracker(ByteTrackTracker):
    """OC-SORT-style tracker adding observation-centric momentum & occlusion re-update."""

    def __init__(
        self,
        high_thresh: float = 0.40,
        low_thresh: float = 0.14,
        match_iou_high: float = 0.18,
        match_iou_low: float = 0.12,
        track_buffer: int = 24,
        momentum_weight: float = 0.18,
        min_hits: int = 1,
    ) -> None:
        super().__init__(
            high_thresh=high_thresh,
            low_thresh=low_thresh,
            match_iou_high=match_iou_high,
            match_iou_low=match_iou_low,
            track_buffer=track_buffer,
            min_hits=min_hits,
        )
        self.momentum_weight = momentum_weight
        self.tracker_name = "ocsort"

    def update(self, detections: List[Detection], frame_index: int, timestamp_s: float) -> List[TrackState]:
        pred_boxes = np.array([t.predict() for t in self._tracks], dtype=np.float32) if self._tracks else np.zeros((0, 4), dtype=np.float32)

        high_dets = [d for d in detections if d.confidence >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.confidence < self.high_thresh]

        # Build Observation-Centric Momentum (OCM) + class-compatibility penalty matrix
        bonus = _class_mismatch_penalty(self._tracks, high_dets)
        if self._tracks and high_dets:
            if bonus is None:
                bonus = np.zeros((len(self._tracks), len(high_dets)), dtype=np.float32)
            for ti, tr in enumerate(self._tracks):
                obs_dir = tr.observed_direction()
                if obs_dir is None or not tr.obs_history:
                    continue
                px, py, _ = tr.obs_history[-1]
                for di, det in enumerate(high_dets):
                    cx, cy = det.center
                    dv = np.array([cx - px, cy - py], dtype=np.float64)
                    dn = float(np.linalg.norm(dv))
                    if dn < 2.0:
                        continue
                    cos_sim = float(np.clip(np.dot(obs_dir, dv / dn), -1.0, 1.0))
                    # Penalize sudden 180-deg jumps during association
                    bonus[ti, di] += self.momentum_weight * (1.0 - cos_sim) * 0.5

        high_boxes = np.array([d.bbox for d in high_dets], dtype=np.float32) if high_dets else np.zeros((0, 4), dtype=np.float32)
        matched_h, u_tr_idx, u_h_idx = _match(pred_boxes, high_boxes, self.match_iou_high, cost_bonus=bonus, max_class_penalty=0.45)
        for ti, di in matched_h:
            self._tracks[ti].update(high_dets[di], frame_index, timestamp_s, use_oc_reupdate=True)

        # Second stage: try matching remaining tracks against last OBSERVED box (not drifted KF box)
        if u_tr_idx and u_h_idx:
            obs_boxes = np.array([self._tracks[i].last_obs_bbox for i in u_tr_idx], dtype=np.float32)
            rem_h_boxes = np.array([high_dets[j].bbox for j in u_h_idx], dtype=np.float32)
            cls_pen_obs = _class_mismatch_penalty([self._tracks[i] for i in u_tr_idx], [high_dets[j] for j in u_h_idx])
            matched_obs, u_tr_idx2, u_h_idx2 = _match(obs_boxes, rem_h_boxes, 0.14, cost_bonus=cls_pen_obs)
            for li, dj in matched_obs:
                self._tracks[u_tr_idx[li]].update(high_dets[u_h_idx[dj]], frame_index, timestamp_s, use_oc_reupdate=True)
            u_tr_idx = [u_tr_idx[i] for i in u_tr_idx2]
            u_h_idx = [u_h_idx[j] for j in u_h_idx2]

        # BYTE recovery stage for low-confidence occluded detections
        if u_tr_idx and low_dets:
            rem_boxes = pred_boxes[u_tr_idx]
            low_boxes = np.array([d.bbox for d in low_dets], dtype=np.float32)
            cls_pen_l = _class_mismatch_penalty([self._tracks[i] for i in u_tr_idx], low_dets)
            matched_l, _, _ = _match(rem_boxes, low_boxes, self.match_iou_low, cost_bonus=cls_pen_l)
            for li, di in matched_l:
                self._tracks[u_tr_idx[li]].update(low_dets[di], frame_index, timestamp_s, use_oc_reupdate=True)

        for di in u_h_idx:
            cand = high_dets[di]
            if _overlaps_existing_track(cand.bbox, cand.class_name, self._tracks, iou_thresh=0.45):
                continue
            self._tracks.append(_Tracklet(self._next_id, cand, frame_index, timestamp_s))
            self._next_id += 1

        self._tracks = [t for t in self._tracks if t.time_since_update <= self.track_buffer]
        return [t.to_state() for t in self._tracks if t.time_since_update == 0 and t.hits >= self.min_hits]


def _overlaps_existing_track(
    bbox: Tuple[float, float, float, float],
    class_name: str,
    tracks: List[_Tracklet],
    iou_thresh: float = 0.45,
) -> bool:
    """Prevent spawning duplicate track IDs atop active compatible-class tracks (allows car replacing vanished bike)."""
    recent = [
        t.last_obs_bbox
        for t in tracks
        if t.time_since_update == 0 and (
            t.class_name == class_name
            or (t.class_name in ("car", "truck", "bus") and class_name in ("car", "truck", "bus"))
        )
    ]
    if not recent:
        return False
    ious = iou_matrix(np.array(recent, dtype=np.float32), np.array([bbox], dtype=np.float32))
    return float(np.max(ious)) >= iou_thresh


def create_tracker(tracker_type: str = "bytetrack", **kwargs):
    if tracker_type.lower() == "ocsort":
        return OCSORTTracker(**kwargs)
    return ByteTrackTracker(**kwargs)
