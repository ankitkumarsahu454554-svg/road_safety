"""Frame processing, camera-motion screening, privacy blurring, and annotation overlays."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import CLASS_COLORS_BGR, RISK_COLORS_BGR
from database.models import TrackState


def estimate_camera_motion(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
) -> Tuple[float, float, float]:
    """Estimate robust median background optical-flow vector (mag, dx, dy) in px/step.

    Uses textured non-saturated regions outside top timestamp blackout borders so
    blown-out skies or blackout strips do not hide true ego-camera motion.
    """
    if prev_gray is None or curr_gray is None or prev_gray.shape != curr_gray.shape:
        return (0.0, 0.0, 0.0)
    h, w = prev_gray.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[int(h * 0.14) : int(h * 0.52), :] = 255
    mask[int(h * 0.14) :, : int(w * 0.14)] = 255
    mask[int(h * 0.14) :, int(w * 0.86) :] = 255
    # Exclude clipped white sky and pure black blackout bars
    valid_luma = ((prev_gray > 12) & (prev_gray < 245)).astype(np.uint8) * 255
    mask = cv2.bitwise_and(mask, valid_luma)

    pts = cv2.goodFeaturesToTrack(
        prev_gray, maxCorners=100, qualityLevel=0.02, minDistance=10, mask=mask
    )
    if pts is None or len(pts) < 6:
        return (0.0, 0.0, 0.0)
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, curr_gray, pts, None, winSize=(15, 15), maxLevel=2
    )
    if nxt is None or status is None:
        return (0.0, 0.0, 0.0)
    good = status.reshape(-1) == 1
    if int(np.sum(good)) < 4:
        return (0.0, 0.0, 0.0)
    disp = (nxt[good] - pts[good]).reshape(-1, 2)
    dx = float(np.median(disp[:, 0]))
    dy = float(np.median(disp[:, 1]))
    mags = np.linalg.norm(disp, axis=1)
    return (float(np.median(mags)), dx, dy)


def estimate_camera_motion_px(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
) -> float:
    """Backward-compatible wrapper returning median background flow magnitude (px/step)."""
    return estimate_camera_motion(prev_gray, curr_gray)[0]


def pixelate_region(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int, blocks: int = 8) -> None:
    """In-place irreversible pixelation for privacy redaction (head/plate regions)."""
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return
    roi = frame[y1:y2, x1:x2]
    small = cv2.resize(roi, (max(2, blocks), max(2, blocks)), interpolation=cv2.INTER_LINEAR)
    frame[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)


def draw_annotated_frame(
    frame_bgr: np.ndarray,
    tracks: List[TrackState],
    trail_map: Dict[int, List[Tuple[float, float]]],
    roi_polygon: Optional[List[Tuple[float, float]]] = None,
    active_conflicts: Optional[List[dict]] = None,
    timestamp_s: float = 0.0,
    is_calibrated: bool = False,
    camera_motion_flagged: bool = False,
    privacy_blur_heads: bool = False,
    calibration_points: Optional[List[Tuple[float, float]]] = None,
    show_boxes: bool = True,
    show_ids: bool = True,
    show_trails: bool = True,
    show_conflicts: bool = True,
    show_conf: bool = False,
) -> np.ndarray:
    """Render clean, product-grade traffic safety overlay onto a frame copy."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    # 1. Crossing ROI polygon overlay (translucent cyan)
    if roi_polygon and len(roi_polygon) >= 3:
        pts = np.array(roi_polygon, dtype=np.int32).reshape((-1, 1, 2))
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [pts], (200, 165, 25))
        cv2.addWeighted(overlay, 0.14, canvas, 0.86, 0, canvas)
        cv2.polylines(canvas, [pts], True, (220, 190, 20), 2, cv2.LINE_AA)
        lx, ly = int(pts[:, 0, 0].min()), max(18, int(pts[:, 0, 1].min()) - 6)
        cv2.putText(
            canvas, "CROSSING ROI", (lx, ly),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 235, 130), 1, cv2.LINE_AA,
        )

    # 2. Optional calibration reference quad
    if calibration_points and len(calibration_points) == 4:
        cpts = np.array(calibration_points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [cpts], True, (80, 230, 130), 1, cv2.LINE_AA)

    # Build quick map of tracks involved in current conflicts (cap to top 2 highest-risk to avoid clutter)
    top_conflicts = (
        sorted(active_conflicts or [], key=lambda e: float(e.get("risk_score", 0.0)), reverse=True)[:2]
        if show_conflicts
        else []
    )
    conflict_track_risk: Dict[int, str] = {}
    rank = {"low": 1, "medium": 2, "high": 3}
    for ev in top_conflicts:
        rl = str(ev.get("risk_level", "low"))
        for tid in (ev.get("track_a_id"), ev.get("track_b_id")):
            if tid is not None:
                prev = conflict_track_risk.get(tid)
                if prev is None or rank.get(rl, 0) > rank.get(prev, 0):
                    conflict_track_risk[tid] = rl

    # 3. Trajectory ribbons
    if show_trails:
        for tr in tracks:
            pts = trail_map.get(tr.track_id, [])
            if len(pts) < 2:
                continue
            base_color = CLASS_COLORS_BGR.get(tr.class_name, (200, 200, 200))
            if tr.track_id in conflict_track_risk:
                base_color = RISK_COLORS_BGR.get(conflict_track_risk[tr.track_id], base_color)
            for i in range(1, len(pts)):
                thickness = 1 if i < len(pts) - 5 else 2
                p1 = (int(pts[i - 1][0]), int(pts[i - 1][1]))
                p2 = (int(pts[i][0]), int(pts[i][1]))
                cv2.line(canvas, p1, p2, base_color, thickness, cv2.LINE_AA)

    # 4. Track bounding boxes & optional head pixelation
    bar_h = 30
    track_lookup: Dict[int, TrackState] = {}
    for tr in tracks:
        track_lookup[tr.track_id] = tr
        x1, y1, x2, y2 = [int(round(v)) for v in tr.bbox]
        if privacy_blur_heads and tr.class_name in ("pedestrian", "motorcycle", "bicycle"):
            head_y2 = y1 + max(6, int((y2 - y1) * 0.30))
            pixelate_region(canvas, x1, y1, x2, head_y2, blocks=6)

        if not show_boxes:
            continue
        rl = conflict_track_risk.get(tr.track_id)
        color = RISK_COLORS_BGR[rl] if rl else CLASS_COLORS_BGR.get(tr.class_name, (220, 220, 220))
        thick = 3 if rl == "high" else 2
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)

        # Ground contact marker
        gx, gy = int(round(tr.ground_point[0])), int(round(tr.ground_point[1]))
        cv2.circle(canvas, (gx, gy), 3, color, -1, cv2.LINE_AA)

        if show_ids:
            label = f"#{tr.track_id} {tr.class_name}"
            if show_conf:
                label += f" {tr.confidence:.2f}"
            if rl:
                label += f" [{rl.upper()}]"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            lx1 = max(0, min(w - tw - 8, x1))
            ty1 = max(bar_h + 2, y1 - th - 6)
            cv2.rectangle(canvas, (lx1, ty1), (min(w - 1, lx1 + tw + 6), ty1 + th + 6), color, -1)
            text_color = (15, 25, 35) if color[1] > 180 and color[2] > 180 else (255, 255, 255)
            cv2.putText(
                canvas, label, (lx1 + 3, ty1 + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, text_color, 1, cv2.LINE_AA,
            )

    # 5. Active conflict connector lines & pill badges (top 2 only for visual clarity)
    for idx_c, ev in enumerate(top_conflicts):
        ta = track_lookup.get(ev.get("track_a_id"))
        tb = track_lookup.get(ev.get("track_b_id"))
        if ta and tb:
            pa = (int(ta.ground_point[0]), int(ta.ground_point[1]))
            pb = (int(tb.ground_point[0]), int(tb.ground_point[1]))
            rc = RISK_COLORS_BGR.get(str(ev.get("risk_level", "medium")), (0, 165, 255))
            cv2.line(canvas, pa, pb, rc, 2, cv2.LINE_AA)
            mx = (pa[0] + pb[0]) // 2
            my = max(48 + idx_c * 24, min(h - 14, (pa[1] + pb[1]) // 2 - idx_c * 22))
            metric_txt = f"{ev.get('risk_level', '').upper()} {ev.get('risk_score', 0):.0f}"
            if ev.get("ttc_s") is not None:
                metric_txt += f" | TTC~{ev['ttc_s']:.1f}s"
            elif ev.get("pet_s") is not None:
                metric_txt += f" | PET {ev['pet_s']:.1f}s"
            (tw, th), _ = cv2.getTextSize(metric_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.39, 1)
            bx1 = max(4, min(w - tw - 12, mx - tw // 2 - 4))
            cv2.rectangle(canvas, (bx1, my - th - 6), (bx1 + tw + 8, my + 2), rc, -1)
            cv2.putText(
                canvas, metric_txt, (bx1 + 4, my - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 255, 255), 1, cv2.LINE_AA,
            )

    # 6. Top status header bar (sleek deep blue translucent strip)
    bar_h = 30
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (66, 41, 15), -1)  # #0F2942 in BGR
    cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0, canvas)
    mode_txt = "CALIBRATED (m, km/h)" if is_calibrated else "IMAGE-SPACE (uncalibrated)"
    header = f"CrossingRisk AI  |  t={timestamp_s:05.1f}s  |  Tracks: {len(tracks)}  |  {mode_txt}"
    cv2.putText(
        canvas, header, (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 248, 255), 1, cv2.LINE_AA,
    )
    if camera_motion_flagged:
        warn = "MOVING CAMERA FLAGGED"
        (ww, _), _ = cv2.getTextSize(warn, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        if w > ww + 340:
            cv2.putText(
                canvas, warn, (w - ww - 12, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 220, 255), 1, cv2.LINE_AA,
            )

    return canvas
