"""Unit tests for TTC, PET, TTCZ, explainable risk scoring, and conflict detection."""

from __future__ import annotations

from database.models import TrackState
from intelligence.conflict_detector import ConflictDetector
from intelligence.event_classifier import train_optional_review_classifier
from intelligence.pet_calculator import CrossingPETCalculator
from intelligence.risk_scorer import score_conflict_event
from intelligence.trajectory_engine import TrajectoryEngine
from intelligence.ttc_calculator import compute_linear_ttc, compute_ttcz


def test_compute_linear_ttc_head_on_and_diverging():
    # Closing at 10 m/s over 20 m -> disk hit at radius 2 m -> (20 - 2)/10 = 1.8 s
    ttc, miss = compute_linear_ttc((0.0, 0.0), (5.0, 0.0), (20.0, 0.0), (-5.0, 0.0), collision_radius=2.0)
    assert ttc is not None and abs(ttc - 1.8) < 0.05
    assert miss < 0.05

    # Diverging -> None
    ttc_div, _ = compute_linear_ttc((0.0, 0.0), (-5.0, 0.0), (20.0, 0.0), (5.0, 0.0), collision_radius=2.0)
    assert ttc_div is None


def test_compute_ttcz_returns_seconds():
    ttcz = compute_ttcz((0.0, 0.0), (20.0, 0.0), (100.0, 0.0), dist_to_zone=60.0)
    assert ttcz is not None and abs(ttcz - 3.0) < 0.05


def test_pet_calculator_exact_gap_and_overlap():
    pet = CrossingPETCalculator(pet_threshold_s=4.0)
    # Track 1 continuously occupies cell (0.5, 0.5) from t=1.0 through departure at t=2.1
    pet.update(1, "pedestrian", 1.0, True, 0.5, 0.5)
    pet.update(1, "pedestrian", 1.5, True, 0.5, 0.5)
    pet.update(1, "pedestrian", 2.0, True, 0.5, 0.5)
    pet.update(1, "pedestrian", 2.1, False, 0.5, 0.2)
    # Track 2 enters the same crossing cell at t=3.2 -> exact departure PET = 1.1s
    pet.update(2, "motorcycle", 3.2, True, 0.5, 0.5)
    val = pet.get_pair_pet_s(1, 2, 3.2)
    assert val is not None and abs(val - 1.1) < 1e-4

    # Track 3 overlaps Track 1 inside the same cell at t=1.5 -> PET = 0.0s
    pet.update(3, "car", 1.5, True, 0.5, 0.5)
    assert pet.get_pair_pet_s(1, 3, 2.0) == 0.0


def test_risk_scorer_tiers_and_explanations():
    high_score, high_lvl, q_h, _ = score_conflict_event(
        "pedestrian", "bus", ttc_s=0.8, pet_s=0.4, ttcz_s=None,
        min_distance_m=1.2, min_distance_norm=0.6, convergence_angle_deg=90.0,
        maneuver_flag=True, avg_conf=0.85, min_track_obs=8,
        is_calibrated=True, camera_motion_flagged=False, recurrence_count=2,
    )
    assert high_lvl == "high" and high_score >= 65.0 and q_h == 1.0

    low_score, low_lvl, q_l, _ = score_conflict_event(
        "car", "car", ttc_s=None, pet_s=3.9, ttcz_s=None,
        min_distance_m=None, min_distance_norm=2.5, convergence_angle_deg=12.0,
        maneuver_flag=False, avg_conf=0.35, min_track_obs=2,
        is_calibrated=False, camera_motion_flagged=True, recurrence_count=1,
    )
    assert low_lvl == "low" and q_l < 0.8


def test_conflict_detector_flags_crossing_near_miss_and_deduplicates():
    traj = TrajectoryEngine()
    det = ConflictDetector("an_test", 640, 360, roi_polygon=[(250, 150), (390, 150), (390, 300), (250, 300)], cooldown_s=3.0)
    for k in range(25):
        t = k * 0.2
        ped = TrackState(1, "pedestrian", (308, 280 - t * 22, 330, 320 - t * 22), 0.9, k, t, (319, 320 - t * 22))
        m2w = TrackState(2, "motorcycle", (160 + t * 80, 220, 200 + t * 80, 250), 0.9, k, t, (180 + t * 80, 250))
        traj.update([ped, m2w], {1: True, 2: 250 <= m2w.ground_point[0] <= 390})
        det.step([ped, m2w], traj, k, t)
    assert len(det.events) >= 1
    assert len(det.events) <= 2, f"Expected cooldown dedup to merge continuous conflict, got {len(det.events)}"
    assert "pedestrian" in det.events[0]["explanation_text"].lower()


def test_ml_refiner_gates_on_minimum_labels():
    res = train_optional_review_classifier([{"review_status": "genuine_conflict"}], min_samples=20)
    assert res["trained"] is False
