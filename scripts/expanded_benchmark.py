"""Expanded Synthetic Ground-Truth Benchmark Suite (Track A — Controlled Validation).

Covers 6 POSITIVE scenarios + 8 NEGATIVE scenarios + 4 STRESS scenarios (occlusion,
camera motion, varied frame rates, multi-user crossing).

SCIENTIFIC NOTICE:
Synthetic results evaluate algorithm mathematics, motion filtering, tracking stability,
and event merging against KNOWN deterministic trajectories. They do NOT establish
real-world detector accuracy or real-world village-crossing precision/recall.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from database.models import Detection
from intelligence.conflict_detector import ConflictDetector
from intelligence.trajectory_engine import TrajectoryEngine
from vision.calibration import build_homography_calibration
from vision.road_segmentation import point_in_polygon
from vision.tracker import create_tracker

W, H = 640, 360
ROI_DEFAULT = [(240.0, 145.0), (400.0, 145.0), (400.0, 305.0), (240.0, 305.0)]
CAL_QUAD = [(240.0, 145.0), (400.0, 145.0), (400.0, 305.0), (240.0, 305.0)]
CAL_W_M, CAL_L_M = 5.0, 8.0


def _bbox_from_ground(gx: float, gy: float, bw: float, bh: float) -> Tuple[float, float, float, float]:
    return (gx - bw * 0.5, gy - bh, gx + bw * 0.5, gy)


def _add_jitter(val: float, amp: float, rng: np.random.Generator) -> float:
    return float(val + rng.uniform(-amp, amp)) if amp > 0 else float(val)


@dataclass
class ScenarioSpec:
    name: str
    category: str  # "positive" | "negative" | "stress_positive" | "stress_negative"
    fps: float
    duration_s: float
    expected_events: List[dict] = field(default_factory=list)  # [{classes: [a,b], approx_time_s, tol_s}]
    is_calibrated: bool = True
    camera_motion_flagged: bool = False
    cam_delta_px: Tuple[float, float] = (0.0, 0.0)
    description: str = ""
    frames: List[Tuple[float, List[Detection]]] = field(default_factory=list)


def build_all_scenarios(seed: int = 42) -> List[ScenarioSpec]:
    rng = np.random.default_rng(seed)
    scenarios: List[ScenarioSpec] = []

    def _gen(name, cat, fps, dur, fn, expected=None, calibrated=True, cam_flag=False, cam_delta=(0.0, 0.0), desc=""):
        n_frames = int(round(fps * dur))
        frames = []
        for fi in range(n_frames):
            t = fi / fps
            dets = fn(t, fi)
            frames.append((t, dets))
        scenarios.append(
            ScenarioSpec(
                name=name, category=cat, fps=fps, duration_s=dur,
                expected_events=expected or [], is_calibrated=calibrated,
                camera_motion_flagged=cam_flag, cam_delta_px=cam_delta,
                description=desc, frames=frames,
            )
        )

    # ---------------- POSITIVE SCENARIOS (6) ----------------
    # P1: Pedestrian crossing in front of motorcycle
    def p1(t, _fi):
        dets = []
        if 0.3 <= t <= 5.5:
            dets.append(Detection(_bbox_from_ground(320, 300 - (t - 0.3) * 28, 22, 42), 0.90, 0, "pedestrian"))
        if 0.8 <= t <= 5.0:
            dets.append(Detection(_bbox_from_ground(60 + (t - 0.8) * 120, 232, 44, 32), 0.88, 3, "motorcycle"))
        return dets
    _gen("P1_ped_crossing_motorcycle", "positive", 8.0, 6.0, p1,
         [{"classes": ["pedestrian", "motorcycle"], "approx_time_s": 2.9, "tol_s": 1.6}],
         desc="Pedestrian crosses northbound while motorcycle approaches eastbound into crossing envelope.")

    # P2: Pedestrian crossing in front of car
    def p2(t, _fi):
        dets = []
        if 0.4 <= t <= 5.8:
            dets.append(Detection(_bbox_from_ground(330, 150 + (t - 0.4) * 30, 22, 42), 0.91, 0, "pedestrian"))
        if 0.5 <= t <= 5.5:
            dets.append(Detection(_bbox_from_ground(590 - (t - 0.5) * 110, 234, 72, 36), 0.90, 2, "car"))
        return dets
    _gen("P2_ped_crossing_car", "positive", 8.0, 6.0, p2,
         [{"classes": ["car", "pedestrian"], "approx_time_s": 2.9, "tol_s": 1.6}],
         desc="Pedestrian crosses southbound directly into approaching car lane.")

    # P3: Pedestrian crossing in front of bus
    def p3(t, _fi):
        dets = []
        if 0.2 <= t <= 5.8:
            dets.append(Detection(_bbox_from_ground(310, 298 - (t - 0.2) * 26, 22, 42), 0.92, 0, "pedestrian"))
        if 0.4 <= t <= 5.6:
            dets.append(Detection(_bbox_from_ground(50 + (t - 0.4) * 100, 228, 120, 56), 0.91, 5, "bus"))
        return dets
    _gen("P3_ped_crossing_bus", "positive", 8.0, 6.0, p3,
         [{"classes": ["bus", "pedestrian"], "approx_time_s": 2.9, "tol_s": 1.6}],
         desc="Heavy bus approaches northbound pedestrian crossing midblock.")

    # P4: Two-wheeler approaching a waiting pedestrian standing directly inside the lane
    def p4(t, _fi):
        dets = []
        # Waiting pedestrian standing inside crossing ROI directly in motorcycle path y=230
        if 0.0 <= t <= 5.5:
            dets.append(Detection(_bbox_from_ground(340, 232, 22, 42), 0.89, 0, "pedestrian"))
        if 0.5 <= t <= 4.8:
            dets.append(Detection(_bbox_from_ground(70 + (t - 0.5) * 115, 232, 44, 32), 0.88, 3, "motorcycle"))
        return dets
    _gen("P4_m2w_approaching_waiting_ped", "positive", 8.0, 5.5, p4,
         [{"classes": ["motorcycle", "pedestrian"], "approx_time_s": 2.3, "tol_s": 1.8}],
         desc="Pedestrian waits stationary directly inside active motorcycle trajectory.")

    # P5: Car braking/evasive deceleration near crossing pedestrian
    def p5(t, _fi):
        dets = []
        if 0.2 <= t <= 6.0:
            dets.append(Detection(_bbox_from_ground(320, 295 - (t - 0.2) * 28, 22, 42), 0.90, 0, "pedestrian"))
        # Car moves fast at 140 px/s then brakes hard to 25 px/s around t=1.8s
        if t < 1.8:
            x = 70 + t * 130.0
        else:
            x = 70 + 1.8 * 130.0 + (t - 1.8) * 28.0
        dets.append(Detection(_bbox_from_ground(x, 232, 70, 36), 0.90, 2, "car"))
        return dets
    _gen("P5_vehicle_braking_near_ped", "positive", 8.0, 6.0, p5,
         [{"classes": ["car", "pedestrian"], "approx_time_s": 2.1, "tol_s": 1.8}],
         desc="Car brakes sharply approaching crossing pedestrian.")

    # P6: Intersecting trajectories with short temporal separation (PET ~ 1.0s)
    def p6(t, _fi):
        dets = []
        # Pedestrian crosses (320, 220) around t=2.0s, exiting north by t=2.6s
        if 0.0 <= t <= 4.5:
            dets.append(Detection(_bbox_from_ground(320, 290 - t * 34, 22, 42), 0.90, 0, "pedestrian"))
        # Motorcycle reaches (320, 222) at t=3.1s (short gap ~1.0s behind pedestrian)
        if 1.0 <= t <= 5.5:
            dets.append(Detection(_bbox_from_ground(50 + (t - 1.0) * 128, 222, 44, 32), 0.89, 3, "motorcycle"))
        return dets
    _gen("P6_short_pet_crossing", "positive", 8.0, 5.5, p6,
         [{"classes": ["motorcycle", "pedestrian"], "approx_time_s": 2.6, "tol_s": 1.9}],
         desc="Motorcycle sweeps through crossing point shortly after pedestrian clears it (short PET).")

    # ---------------- NEGATIVE SCENARIOS (8) ----------------
    # N1: Pedestrian standing safely beside road far outside moving vehicle trajectory
    def n1(t, _fi):
        dets = [Detection(_bbox_from_ground(320, 140, 22, 42), 0.90, 0, "pedestrian")]
        dets.append(Detection(_bbox_from_ground(40 + t * 115, 255, 70, 36), 0.90, 2, "car"))
        return dets
    _gen("N1_ped_safe_beside_road", "negative", 8.0, 5.5, n1, [],
         desc="Pedestrian stands safely off carriageway on upper shoulder as car passes far lane.")

    # N2: Stationary roadside vendor near passing motorcycles (with ±2.5 px bbox jitter!)
    def n2(t, _fi):
        dets = [
            Detection(_bbox_from_ground(_add_jitter(180, 2.2, rng), _add_jitter(185, 2.0, rng), 24, 44), 0.80, 0, "pedestrian"),
            Detection(_bbox_from_ground(_add_jitter(155, 2.5, rng), _add_jitter(195, 2.0, rng), 96, 52), 0.78, 7, "truck"),
        ]
        # Motorcycles pass steadily along live lane well below y=275
        x1 = (40 + t * 125) % 620
        dets.append(Detection(_bbox_from_ground(x1, 280, 44, 32), 0.86, 3, "motorcycle"))
        return dets
    _gen("N2_stationary_vendor_passing_m2w", "negative", 8.0, 6.0, n2, [],
         desc="Stationary vendor + cart (labeled truck) with jitter beside passing lane motorcycles.")

    # N3: Parked truck near moving car in adjacent lane
    def n3(t, _fi):
        dets = [
            Detection(_bbox_from_ground(_add_jitter(260, 1.5, rng), _add_jitter(188, 1.2, rng), 118, 56), 0.90, 7, "truck"),
            Detection(_bbox_from_ground(50 + t * 110, 275, 70, 36), 0.90, 2, "car"),
        ]
        return dets
    _gen("N3_parked_truck_passing_car", "negative", 8.0, 5.5, n3, [],
         desc="Parked truck on upper shoulder while car moves cleanly in lower lane.")

    # N4: Two vehicles traveling in parallel same direction
    def n4(t, _fi):
        return [
            Detection(_bbox_from_ground(60 + t * 100, 195, 68, 34), 0.90, 2, "car"),
            Detection(_bbox_from_ground(65 + t * 100, 270, 72, 36), 0.90, 2, "car"),
        ]
    _gen("N4_parallel_vehicles_same_dir", "negative", 8.0, 5.5, n4, [],
         desc="Two cars driving parallel eastbound in separated lanes.")

    # N5: Two vehicles passing opposite directions without crossing trajectories
    def n5(t, _fi):
        return [
            Detection(_bbox_from_ground(50 + t * 105, 190, 68, 34), 0.90, 2, "car"),
            Detection(_bbox_from_ground(590 - t * 105, 278, 86, 44), 0.90, 5, "bus"),
        ]
    _gen("N5_opposite_noncrossing_pass", "negative", 8.0, 5.5, n5, [],
         desc="Car and bus pass opposite directions cleanly in distinct lanes.")

    # N6: Pedestrian walking safely along upper footpath parallel to traffic
    def n6(t, _fi):
        return [
            Detection(_bbox_from_ground(140 + t * 28, 134, 22, 42), 0.88, 0, "pedestrian"),
            Detection(_bbox_from_ground(40 + t * 110, 268, 70, 36), 0.90, 2, "car"),
        ]
    _gen("N6_ped_walking_on_footpath", "negative", 8.0, 5.5, n6, [],
         desc="Pedestrian walks longitudinally along shoulder/footpath while car drives in main lane.")

    # N7: Objects appearing close in uncalibrated image Y-band? Here test separated on calibrated road plane!
    def n7(t, _fi):
        # Upper edge of quad vs lower lane (separated >4.8 m in world-plane calibration!)
        return [
            Detection(_bbox_from_ground(320, 146, 22, 42), 0.90, 0, "pedestrian"),
            Detection(_bbox_from_ground(60 + t * 110, 298, 70, 36), 0.90, 2, "car"),
        ]
    _gen("N7_separated_on_road_plane_cal", "negative", 8.0, 5.5, n7, [], calibrated=True,
         desc="Pedestrian at north edge & car at south edge (>7m world separation despite similar x-crossing).")

    # N8: Temporary detection loss & jitter fragmentation around parked cart
    def n8(t, fi):
        dets = []
        # Vendor cart flickers out for 2 frames periodically (simulating fragmentation)
        if fi % 7 not in (3, 4):
            dets.append(Detection(_bbox_from_ground(_add_jitter(200, 2.0, rng), _add_jitter(192, 1.5, rng), 90, 48), 0.80, 7, "truck"))
        if fi % 5 != 2:
            dets.append(Detection(_bbox_from_ground(_add_jitter(235, 2.5, rng), _add_jitter(190, 2.0, rng), 22, 42), 0.78, 0, "pedestrian"))
        return dets
    _gen("N8_fragmented_stationary_vendor", "negative", 8.0, 6.0, n8, [],
         desc="Flickering stationary vendor and cart simulating temporary detection loss/re-ID.")

    # ---------------- STRESS SCENARIOS (4) ----------------
    # S1: Partial occlusion during genuine crossing (2 dropped frames mid-approach)
    def s1(t, fi):
        dets = []
        if 0.3 <= t <= 5.5 and fi not in (14, 15):
            dets.append(Detection(_bbox_from_ground(320, 300 - (t - 0.3) * 28, 22, 42), 0.25 if fi == 16 else 0.90, 0, "pedestrian"))
        if 0.8 <= t <= 5.0:
            dets.append(Detection(_bbox_from_ground(60 + (t - 0.8) * 120, 232, 44, 32), 0.88, 3, "motorcycle"))
        return dets
    _gen("S1_occluded_ped_crossing_m2w", "stress_positive", 8.0, 6.0, s1,
         [{"classes": ["motorcycle", "pedestrian"], "approx_time_s": 2.9, "tol_s": 1.8}],
         desc="Genuine crossing with 2-frame pedestrian occlusion and low-conf recovery.")

    # S2: Camera panning/drift (global +4 px/step) over stationary parked vendor & passing lane
    def s2(t, fi):
        drift = fi * 3.5
        dets = [
            Detection(_bbox_from_ground(220 + drift, 185, 92, 48), 0.82, 7, "truck"),
            Detection(_bbox_from_ground(255 + drift, 182, 22, 42), 0.80, 0, "pedestrian"),
        ]
        dets.append(Detection(_bbox_from_ground(50 + drift + t * 105, 285, 70, 36), 0.88, 2, "car"))
        return dets
    _gen("S2_moving_camera_pan_stationary", "stress_negative", 8.0, 5.5, s2, [],
         calibrated=False, cam_flag=True, cam_delta=(3.5, 0.0),
         desc="Moving/panning camera (+3.5 px/frame) over stationary roadside cart and safe lane car.")

    # S3: Lower frame rate (5 FPS) genuine crossing conflict
    def s3(t, _fi):
        dets = []
        if 0.2 <= t <= 5.6:
            dets.append(Detection(_bbox_from_ground(320, 298 - (t - 0.2) * 29, 22, 42), 0.90, 0, "pedestrian"))
        if 0.6 <= t <= 5.4:
            dets.append(Detection(_bbox_from_ground(580 - (t - 0.6) * 112, 232, 72, 36), 0.90, 2, "car"))
        return dets
    _gen("S3_low_fps_5hz_ped_car", "stress_positive", 5.0, 6.0, s3,
         [{"classes": ["car", "pedestrian"], "approx_time_s": 2.9, "tol_s": 1.8}],
         desc="Low frame rate (5 FPS) pedestrian vs car crossing.")

    # S4: High-density multi-user scene (2 real VRU conflicts + 1 safe parked vendor)
    def s4(t, _fi):
        dets = [
            # Parked truck + vendor safely on far north edge
            Detection(_bbox_from_ground(_add_jitter(150, 1.5, rng), _add_jitter(155, 1.2, rng), 90, 44), 0.82, 7, "truck"),
        ]
        # Conflict 1 ~t=2.8s: Ped1 vs Motorcycle
        if 0.3 <= t <= 5.2:
            dets.append(Detection(_bbox_from_ground(305, 302 - (t - 0.3) * 30, 22, 42), 0.90, 0, "pedestrian"))
        if 0.8 <= t <= 4.8:
            dets.append(Detection(_bbox_from_ground(50 + (t - 0.8) * 126, 228, 44, 32), 0.88, 3, "motorcycle"))
        # Conflict 2 ~t=7.3s: Ped2 vs Car (different window)
        if 4.8 <= t <= 9.6:
            dets.append(Detection(_bbox_from_ground(355, 152 + (t - 4.8) * 31, 22, 42), 0.90, 0, "pedestrian"))
        if 5.0 <= t <= 9.4:
            dets.append(Detection(_bbox_from_ground(600 - (t - 5.0) * 114, 240, 72, 36), 0.90, 2, "car"))
        return dets
    _gen("S4_multi_user_mixed_crossing", "stress_positive", 8.0, 10.0, s4,
         [
             {"classes": ["motorcycle", "pedestrian"], "approx_time_s": 2.8, "tol_s": 1.8},
             {"classes": ["car", "pedestrian"], "approx_time_s": 7.3, "tol_s": 1.8},
         ],
         desc="Multi-user crossing with 2 genuine VRU conflicts + 1 parked roadside truck.")

    return scenarios


def _run_scenario(spec: ScenarioSpec, tracker_type: str = "bytetrack") -> dict:
    t0 = time.perf_counter()
    tracker = create_tracker(tracker_type, min_hits=2)
    traj = TrajectoryEngine()
    cal = build_homography_calibration(CAL_QUAD, CAL_W_M, CAL_L_M) if spec.is_calibrated else None
    det = ConflictDetector(
        analysis_id=f"syn_{spec.name}",
        frame_width=W,
        frame_height=H,
        roi_polygon=ROI_DEFAULT,
        is_calibrated=bool(cal and cal.is_calibrated),
    )

    for fi, (t, dets) in enumerate(spec.frames):
        tracks = tracker.update(dets, fi, t)
        roi_flags = {}
        for tr in tracks:
            roi_flags[tr.track_id] = point_in_polygon(tr.ground_point, ROI_DEFAULT)
            if cal and cal.is_calibrated:
                tr.world_point = cal.image_to_world_m(tr.ground_point)
        cam_d = spec.cam_delta_px if fi > 0 else (0.0, 0.0)
        traj.update(tracks, roi_flags, cam_delta_px=cam_d)
        det.step(tracks, traj, fi, t, camera_motion_flagged=spec.camera_motion_flagged)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Hungarian-style greedy matching between detected events and ground-truth expected events
    matched_pred = set()
    matched_gt = set()
    for gi, gt in enumerate(spec.expected_events):
        gt_cls = sorted(gt["classes"])
        best_pi = None
        best_dt = 999.0
        for pi, ev in enumerate(det.events):
            if pi in matched_pred:
                continue
            ev_cls = sorted([ev["track_a_class"], ev["track_b_class"]])
            if ev_cls != gt_cls:
                continue
            # Match if GT approx_time falls within event window ± tol_s
            s_t = float(ev.get("start_time_s", ev["timestamp_s"]))
            e_t = float(ev.get("end_time_s", ev["timestamp_s"]))
            t_gt = float(gt["approx_time_s"])
            if (s_t - gt["tol_s"]) <= t_gt <= (e_t + gt["tol_s"]):
                dt = abs(float(ev["timestamp_s"]) - t_gt)
                if dt < best_dt:
                    best_dt = dt
                    best_pi = pi
        if best_pi is not None:
            matched_gt.add(gi)
            matched_pred.add(best_pi)

    tp = len(matched_gt)
    fp = len(det.events) - len(matched_pred)
    fn = len(spec.expected_events) - tp
    return {
        "scenario": spec.name,
        "category": spec.category,
        "fps": spec.fps,
        "expected": len(spec.expected_events),
        "detected": len(det.events),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "suppressed_stationary": det.suppressed_stationary,
        "interactions": det.total_interactions,
        "runtime_ms": round(elapsed_ms, 2),
        "events_summary": [
            {
                "window": f"{e['start_time_s']:.1f}-{e['end_time_s']:.1f}s",
                "pair": f"{e['track_a_class']}-{e['track_b_class']}",
                "score": e["risk_score"],
                "level": e["risk_level"],
                "ttc": e["ttc_s"],
                "pet": e["pet_s"],
            }
            for e in det.events
        ],
    }


def run_expanded_benchmark(tracker_type: str = "bytetrack") -> dict:
    scenarios = build_all_scenarios()
    t0 = time.perf_counter()
    results = [_run_scenario(s, tracker_type=tracker_type) for s in scenarios]
    total_ms = (time.perf_counter() - t0) * 1000.0
    tp = sum(r["tp"] for r in results)
    fp = sum(r["fp"] for r in results)
    fn = sum(r["fn"] for r in results)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "track": "Track A — Controlled Synthetic Ground-Truth Benchmark (NOT real-world accuracy)",
        "tracker": tracker_type,
        "scenario_count": len(results),
        "matching_tolerance_s": "1.6–1.9 s around event [start, end] window",
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 3),
        "recall": round(rec, 3),
        "f1": round(f1, 3),
        "total_runtime_ms": round(total_ms, 1),
        "per_scenario": results,
    }


if __name__ == "__main__":
    for trk in ("bytetrack", "ocsort"):
        out = run_expanded_benchmark(tracker_type=trk)
        print(f"=== TRACKER: {trk.upper()} ===")
        print(f"Scenarios: {out['scenario_count']} | TP={out['tp']} FP={out['fp']} FN={out['fn']} | P={out['precision']:.3f} R={out['recall']:.3f} F1={out['f1']:.3f} | {out['total_runtime_ms']} ms")
        for r in out["per_scenario"]:
            status = "OK" if (r["fp"] == 0 and r["fn"] == 0) else "CHECK"
            print(f"  [{status:5s}] {r['scenario']:34s} exp={r['expected']} det={r['detected']} tp={r['tp']} fp={r['fp']} fn={r['fn']} supp={r['suppressed_stationary']} ev={r['events_summary']}")
