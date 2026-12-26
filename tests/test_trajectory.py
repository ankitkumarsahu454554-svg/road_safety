"""Unit tests for calibration homography, trajectory smoothing, and kinematics."""

from __future__ import annotations

import pytest

from database.models import TrackState
from intelligence.motion_estimator import convergence_angle_deg, estimate_kinematics
from intelligence.trajectory_engine import TrajectoryEngine
from vision.calibration import CameraCalibration, build_homography_calibration


def test_uncalibrated_refuses_metric_outputs():
    cal = CameraCalibration()
    assert cal.is_calibrated is False
    assert cal.image_to_world_m((100.0, 200.0)) is None
    assert cal.distance_m((0.0, 0.0), (100.0, 100.0)) is None

    traj = TrajectoryEngine()
    for k in range(5):
        ts = TrackState(1, "car", (50 + k * 20, 100, 90 + k * 20, 140), 0.9, k, k * 0.2, (70 + k * 20, 140))
        traj.update([ts], {1: True})
    kin = estimate_kinematics(traj.tracks[1], use_world=False)
    assert kin is not None
    assert kin.is_world is False
    assert kin.speed_kmh is None


def test_homography_calibration_roundtrip_accuracy():
    quad = [(200.0, 150.0), (440.0, 150.0), (520.0, 320.0), (120.0, 320.0)]
    cal = build_homography_calibration(quad, real_width_m=6.0, real_length_m=10.0)
    assert cal.is_calibrated is True
    assert abs(cal.distance_m(quad[0], quad[1]) - 6.0) < 0.05
    assert abs(cal.distance_m(quad[1], quad[2]) - 10.0) < 0.05


def test_invalid_calibration_raises():
    with pytest.raises(ValueError):
        build_homography_calibration([(0, 0), (10, 0), (20, 0), (30, 0)], 5.0, 5.0)
    with pytest.raises(ValueError):
        build_homography_calibration([(0, 0), (100, 0), (100, 100), (0, 100)], 0.0, 5.0)


def test_perpendicular_convergence_angle():
    t = TrajectoryEngine()
    for k in range(5):
        a = TrackState(1, "pedestrian", (300, 250 - k * 10, 320, 290 - k * 10), 0.9, k, k * 0.2, (310, 290 - k * 10))
        b = TrackState(2, "motorcycle", (200 + k * 20, 240, 240 + k * 20, 270), 0.9, k, k * 0.2, (220 + k * 20, 270))
        t.update([a, b], {1: True, 2: True})
    ka = estimate_kinematics(t.tracks[1], use_world=False)
    kb = estimate_kinematics(t.tracks[2], use_world=False)
    ang = convergence_angle_deg(ka, kb)
    assert 80.0 <= ang <= 100.0
