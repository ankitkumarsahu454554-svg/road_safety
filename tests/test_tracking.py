"""Unit tests for ByteTrack and OC-SORT multi-object trackers."""

from __future__ import annotations

from database.models import Detection
from vision.tracker import ByteTrackTracker, OCSORTTracker, iou_matrix
import numpy as np


def test_iou_matrix_exact_and_disjoint():
    a = np.array([[0, 0, 10, 10], [50, 50, 60, 60]], dtype=np.float32)
    b = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
    ious = iou_matrix(a, b)
    assert abs(float(ious[0, 0]) - 1.0) < 1e-5
    assert float(ious[0, 1]) == 0.0
    assert float(ious[1, 0]) == 0.0


def test_bytetrack_keeps_consistent_id_and_recovers_low_conf():
    tr = ByteTrackTracker()
    ids = []
    for k in range(6):
        conf = 0.20 if k == 3 else 0.78  # Simulate partial occlusion confidence drop
        d = Detection(bbox=(100 + k * 8, 120, 140 + k * 8, 190), confidence=conf, class_id=0, class_name="pedestrian")
        states = tr.update([d], k, k * 0.2)
        assert len(states) == 1
        ids.append(states[0].track_id)
    assert len(set(ids)) == 1, f"Expected persistent single ID across occlusion, got {ids}"


def test_ocsort_tracks_two_crossing_objects_without_swap():
    tr = OCSORTTracker()
    for k in range(10):
        # Object A moves right, Object B moves left across center
        da = Detection(bbox=(80 + k * 14, 150, 120 + k * 14, 200), confidence=0.82, class_id=3, class_name="motorcycle")
        db = Detection(bbox=(240 - k * 14, 152, 280 - k * 14, 202), confidence=0.80, class_id=2, class_name="car")
        st = tr.update([da, db], k, k * 0.2)
        assert len(st) == 2
    final_map = {s.class_name: s.track_id for s in st}
    assert len(final_map) == 2
    assert final_map["motorcycle"] != final_map["car"]
