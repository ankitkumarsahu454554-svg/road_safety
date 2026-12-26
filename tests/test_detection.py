"""Unit tests for object detection preprocessing, decoding, and fallback loading."""

from __future__ import annotations

import numpy as np

from config import MODELS_DIR
from database.models import Detection
from vision.detector import YOLOXOnnxDetector, filter_riders_and_passengers, letterbox_pad, load_detector


def test_letterbox_preserves_aspect_ratio():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    padded, ratio = letterbox_pad(img, (416, 416))
    assert padded.shape == (416, 416, 3)
    assert abs(ratio - (416 / 640)) < 1e-4


def test_yolox_tiny_loads_and_runs_blank_frame():
    wpath = MODELS_DIR / "yolox_tiny.onnx"
    assert wpath.exists(), "yolox_tiny.onnx should be present in assets/models/"
    det = YOLOXOnnxDetector(wpath, input_size=(416, 416), conf_threshold=0.35)
    blank = np.full((360, 640, 3), 120, dtype=np.uint8)
    preds = det.detect(blank)
    assert isinstance(preds, list)
    assert len(preds) == 0


def test_yolox_nano_loads_via_registry():
    det = load_detector("yolox_nano", conf_threshold=0.30, allow_download=False)
    assert "yolox_nano" in det.backend_name.lower()
    assert det.license == "Apache-2.0"


def test_empty_frame_handled_gracefully():
    det = load_detector("yolox_nano", conf_threshold=0.30, allow_download=False)
    assert det.detect(np.zeros((0, 0, 3), dtype=np.uint8)) == []


def test_rider_and_truck_passenger_suppression():
    rider = Detection(bbox=(110, 100, 145, 165), confidence=0.65, class_id=0, class_name="pedestrian")
    bike = Detection(bbox=(100, 115, 160, 175), confidence=0.80, class_id=3, class_name="motorcycle")
    bystander = Detection(bbox=(300, 100, 330, 180), confidence=0.75, class_id=0, class_name="pedestrian")
    kept = filter_riders_and_passengers([rider, bike, bystander])
    names = [d.class_name for d in kept]
    assert names.count("motorcycle") == 1
    assert names.count("pedestrian") == 1
    assert kept[-1].bbox == bystander.bbox
