"""Comprehensive unit & regression tests for CrossingRisk AI v2 refinements."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import numpy as np

from database.db import init_db
from database.models import Detection, TrackState
from database.repositories import CrossingRiskRepository
from intelligence.conflict_detector import ConflictDetector
from intelligence.motion_estimator import estimate_kinematics
from intelligence.pet_calculator import CrossingPETCalculator
from intelligence.trajectory_engine import TrajectoryEngine
from intelligence.ttc_calculator import compute_linear_ttc, compute_ttcz
from reporting.csv_exporter import HUMAN_REVIEW_COLUMNS, export_human_review_csv
from vision.tracker import ByteTrackTracker


def test_ttc_zero_relative_velocity_and_parallel_and_diverging():
    # Zero relative velocity
    assert compute_linear_ttc((0, 0), (5, 0), (10, 0), (5, 0), collision_radius=2.0)[0] is None
    # Parallel separated by > collision_radius * 0.85
    assert compute_linear_ttc((0, 0), (10, 0), (5, 4.0), (10.5, 0), collision_radius=2.0)[0] is None
    # Diverging
    assert compute_linear_ttc((0, 0), (-5, 0), (5, 0), (5, 0), collision_radius=2.0)[0] is None
    # Already within radius, moving apart -> NOT 0.05s
    assert compute_linear_ttc((0, 0), (-3, 0), (1.0, 0), (3, 0), collision_radius=2.0)[0] is None


def test_ttcz_returns_none_when_already_inside_zone():
    # Previously returned 0.0 and caused massive wide-ROI false positives!
    assert compute_ttcz((300, 200), (40, 0), (320, 220), dist_to_zone=0.0) is None
    # Outside zone and moving toward center -> valid positive seconds
    t = compute_ttcz((100, 220), (40, 0), (320, 220), dist_to_zone=120.0)
    assert t is not None and abs(t - 3.0) < 0.05


def test_pet_ignores_long_dwell_parked_vehicle():
    pet = CrossingPETCalculator(pet_threshold_s=3.5, max_stationary_dwell_s=4.5)
    # Parked truck sits in same cell from t=0.0 to t=8.0
    for k in range(17):
        pet.update(1, "truck", k * 0.5, True, 0.35, 0.55)
    # Car drives through that cell at t=5.0
    pet.update(2, "car", 5.0, True, 0.35, 0.55)
    assert pet.get_pair_pet_s(1, 2, 5.0, ignore_long_dwell=True) is None


def test_stationary_vendor_jitter_does_not_trigger_swerve_or_conflict():
    rng = np.random.default_rng(7)
    traj = TrajectoryEngine()
    det = ConflictDetector("an_stat", 640, 360, roi_polygon=[(100, 100), (500, 100), (500, 320), (100, 320)])
    for k in range(30):
        t = k * 0.125
        ped = TrackState(1, "pedestrian", (190 + rng.uniform(-2, 2), 160, 212, 204), 0.85, k, t, (201 + rng.uniform(-2, 2), 204 + rng.uniform(-2, 2)))
        cart = TrackState(2, "truck", (140 + rng.uniform(-2, 2), 165, 220, 212), 0.82, k, t, (180 + rng.uniform(-2, 2), 212 + rng.uniform(-2, 2)))
        traj.update([ped, cart], {1: True, 2: True})
        det.step([ped, cart], traj, k, t)
    assert len(det.events) == 0
    assert det.suppressed_stationary > 0
    kp = estimate_kinematics(traj.tracks[1], use_world=False, near_crossing_or_roi=True)
    kc = estimate_kinematics(traj.tracks[2], use_world=False, near_crossing_or_roi=True)
    assert kp is not None and kp.motion_state == "waiting_pedestrian" and kp.sudden_maneuver is False
    assert kc is not None and kc.motion_state == "stationary_object" and kc.sudden_maneuver is False


def test_waiting_pedestrian_still_triggers_when_vehicle_aims_directly():
    traj = TrajectoryEngine()
    det = ConflictDetector("an_wait", 640, 360, roi_polygon=[(240, 145), (400, 145), (400, 305), (240, 305)])
    for k in range(30):
        t = k * 0.125
        ped = TrackState(1, "pedestrian", (330, 190, 352, 232), 0.90, k, t, (341, 232))
        m2w = TrackState(2, "motorcycle", (70 + t * 120, 200, 114 + t * 120, 232), 0.88, k, t, (92 + t * 120, 232))
        traj.update([ped, m2w], {1: True, 2: True})
        det.step([ped, m2w], traj, k, t)
    assert len(det.events) == 1
    assert det.events[0]["motion_state_a"] == "waiting_pedestrian"


def test_event_merging_across_track_id_switch():
    traj = TrajectoryEngine()
    det = ConflictDetector(
        "an_merge", 640, 360,
        roi_polygon=[(240, 145), (400, 145), (400, 305), (240, 305)],
        merge_window_s=3.0,
    )
    for k in range(35):
        t = k * 0.125
        ped = TrackState(1, "pedestrian", (310, 295 - t * 28, 332, 337 - t * 28), 0.9, k, t, (321, 337 - t * 28))
        # Simulate motorcycle track ID switching from #2 -> #99 mid-interaction!
        m_id = 2 if k < 18 else 99
        m2w = TrackState(m_id, "motorcycle", (70 + t * 115, 205, 114 + t * 115, 237), 0.9, k, t, (92 + t * 115, 237))
        traj.update([ped, m2w], {1: True, m_id: True})
        det.step([ped, m2w], traj, k, t)
    assert len(det.events) == 1, f"Expected spatial-temporal merge into 1 event, got {len(det.events)}"
    assert det.events[0]["end_time_s"] >= det.events[0]["start_time_s"]


def test_tracker_prevents_motorcycle_car_id_hijack():
    tr = ByteTrackTracker(min_hits=1)
    # Motorcycle moves across center then vanishes
    for k in range(10):
        d = Detection((200 + k * 10, 200, 244 + k * 10, 232), 0.90, 3, "motorcycle")
        st = tr.update([d], k, k * 0.125)
    m_id = st[0].track_id
    # Car appears right where motorcycle disappeared
    car_det = Detection((270, 195, 342, 235), 0.90, 2, "car")
    st2 = tr.update([car_det], 11, 11 * 0.125)
    assert len(st2) == 1
    assert st2[0].track_id != m_id, "Car should NOT inherit vanished motorcycle ID"
    assert st2[0].class_name == "car"


def test_camera_motion_compensation_prevents_stationary_drift():
    traj = TrajectoryEngine()
    det = ConflictDetector("an_cam", 640, 360, roi_polygon=[(100, 100), (600, 100), (600, 340), (100, 340)])
    for k in range(25):
        t = k * 0.125
        drift = k * 4.0
        cart = TrackState(1, "truck", (180 + drift, 160, 260 + drift, 205), 0.85, k, t, (220 + drift, 205))
        ped = TrackState(2, "pedestrian", (265 + drift, 162, 287 + drift, 204), 0.85, k, t, (276 + drift, 204))
        traj.update([cart, ped], {1: True, 2: True}, cam_delta_px=(4.0, 0.0) if k > 0 else (0.0, 0.0))
        det.step([cart, ped], traj, k, t, camera_motion_flagged=True)
    assert len(det.events) == 0


def test_human_review_insufficient_evidence_and_csv_schema(tmp_path: Path):
    repo = CrossingRiskRepository(db_path=tmp_path / "rev.db")
    repo.create_analysis({"analysis_id": "an_r1", "video_name": "test.mp4"})
    repo.insert_events([{
        "event_id": "evt_1", "analysis_id": "an_r1", "timestamp_s": 2.0, "start_time_s": 1.5,
        "end_time_s": 2.5, "duration_s": 1.0, "frame_index": 15, "track_a_id": 1,
        "track_a_class": "pedestrian", "track_b_id": 2, "track_b_class": "motorcycle",
        "interaction_type": "Two-Wheeler / Cycle ↔ Pedestrian", "conflict_category": "Crossing Path Conflict",
        "risk_score": 72.0, "risk_level": "high", "explanation_text": "Test explanation",
    }])
    repo.update_event_review("evt_1", "insufficient_evidence", "Heavy occlusion at curb")
    evs = repo.list_events("an_r1", review_status="insufficient_evidence")
    assert len(evs) == 1 and evs[0]["event_stage"] == "insufficient_evidence"

    # Export human-review CSV and verify exact columns
    out_csv = export_human_review_csv(evs, tmp_path / "review.csv")
    with open(out_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == HUMAN_REVIEW_COLUMNS
        row = next(reader)
        assert row["human_review_label"] == "Insufficient video evidence"


def test_sqlite_v1_to_v2_migration_preserves_existing_rows(tmp_path: Path):
    db_path = tmp_path / "legacy_v1.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE analyses (analysis_id TEXT PRIMARY KEY, video_name TEXT NOT NULL);")
    conn.execute("INSERT INTO analyses VALUES ('an_old', 'old.mp4');")
    conn.execute("CREATE TABLE conflict_events (event_id TEXT PRIMARY KEY, analysis_id TEXT NOT NULL, timestamp_s REAL NOT NULL, frame_index INTEGER NOT NULL, risk_score REAL NOT NULL, risk_level TEXT NOT NULL);")
    conn.execute("INSERT INTO conflict_events VALUES ('evt_old', 'an_old', 1.2, 10, 55.0, 'medium');")
    conn.execute("CREATE TABLE track_summaries (id INTEGER PRIMARY KEY AUTOINCREMENT, analysis_id TEXT NOT NULL, track_id INTEGER NOT NULL);")
    conn.commit()
    conn.close()

    init_db(db_path)
    conn2 = sqlite3.connect(str(db_path))
    cols_ev = {r[1] for r in conn2.execute("PRAGMA table_info(conflict_events)").fetchall()}
    assert {"start_time_s", "end_time_s", "event_stage", "motion_state_a", "snapshot_path"}.issubset(cols_ev)
    assert conn2.execute("SELECT COUNT(*) FROM conflict_events WHERE event_id='evt_old'").fetchone()[0] == 1
    conn2.close()
