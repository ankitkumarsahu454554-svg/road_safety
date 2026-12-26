"""Permissively licensed object detectors (YOLOX ONNX via OpenCV DNN + Torchvision fallback).

No Ultralytics AGPL-3.0 runtime dependency is used.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import (
    COCO_ROAD_CLASS_MAP,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_NMS_THRESHOLD,
    MODEL_REGISTRY,
    MODELS_DIR,
    TORCHVISION_COCO_MAP,
)
from database.models import Detection

logger = logging.getLogger(__name__)

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
]


def _make_yolox_grids_strides(input_size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute anchor-free grid offsets and strides for Megvii YOLOX ONNX outputs."""
    h, w = input_size
    strides = [8, 16, 32]
    grids = []
    expanded_strides = []
    for s in strides:
        hs, ws = h // s, w // s
        yv, xv = np.meshgrid(np.arange(hs), np.arange(ws), indexing="ij")
        grid = np.stack((xv, yv), axis=2).reshape(1, -1, 2)
        grids.append(grid)
        expanded_strides.append(np.full((*grid.shape[:2], 1), s, dtype=np.float32))
    return np.concatenate(grids, axis=1).astype(np.float32), np.concatenate(
        expanded_strides, axis=1
    ).astype(np.float32)


def letterbox_pad(
    img: np.ndarray,
    target_size: Tuple[int, int] = (416, 416),
    pad_value: int = 114,
) -> Tuple[np.ndarray, float]:
    """Resize preserving aspect ratio with bottom-right padding (Megvii YOLOX convention)."""
    th, tw = target_size
    h, w = img.shape[:2]
    ratio = min(th / h, tw / w)
    new_w = max(1, int(w * ratio))
    new_h = max(1, int(h * ratio))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((th, tw, 3), pad_value, dtype=np.uint8)
    canvas[:new_h, :new_w] = resized
    return canvas, ratio


class YOLOXOnnxDetector:
    """Apache-2.0 Megvii YOLOX ONNX detector executed via OpenCV DNN."""

    def __init__(
        self,
        model_path: Path,
        input_size: Tuple[int, int] = (416, 416),
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        nms_threshold: float = DEFAULT_NMS_THRESHOLD,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model weights not found: {self.model_path}")
        self.input_size = input_size
        self.conf_threshold = float(conf_threshold)
        self.nms_threshold = float(nms_threshold)
        self.net = cv2.dnn.readNetFromONNX(str(self.model_path))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.grids, self.strides = _make_yolox_grids_strides(input_size)
        self.license = "Apache-2.0"
        self.backend_name = f"YOLOX-ONNX ({self.model_path.name})"

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        orig_h, orig_w = frame_bgr.shape[:2]
        padded, ratio = letterbox_pad(frame_bgr, self.input_size, pad_value=114)
        # Megvii official YOLOX ONNX expects BGR float32 in [0, 255] NCHW layout
        blob = padded.transpose(2, 0, 1)[None, ...].astype(np.float32)
        self.net.setInput(blob)
        outputs = self.net.forward()
        preds = outputs[0].copy()  # (N_anchors, 85)

        if preds.shape[0] != self.grids.shape[1]:
            # Gracefully adapt if ONNX was exported at a different resolution
            raise RuntimeError(
                f"Unexpected YOLOX output shape {outputs.shape} for input {self.input_size}"
            )

        preds[:, :2] = (preds[:, :2] + self.grids[0]) * self.strides[0]
        preds[:, 2:4] = np.exp(np.clip(preds[:, 2:4], -10.0, 10.0)) * self.strides[0]

        obj_conf = preds[:, 4:5]
        cls_probs = preds[:, 5:]
        scores = obj_conf * cls_probs

        class_ids = np.argmax(scores, axis=1)
        class_scores = scores[np.arange(scores.shape[0]), class_ids]

        # Filter to road-relevant COCO classes + confidence threshold
        road_ids = np.array(list(COCO_ROAD_CLASS_MAP.keys()), dtype=np.int64)
        is_road = np.isin(class_ids, road_ids)
        keep_mask = is_road & (class_scores >= self.conf_threshold)
        if not np.any(keep_mask):
            return []

        boxes_cxcywh = preds[keep_mask, :4]
        kept_scores = class_scores[keep_mask]
        kept_cls = class_ids[keep_mask]

        # Convert center-xywh in padded input coords -> original image x1y1x2y2
        x1 = (boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] * 0.5) / ratio
        y1 = (boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] * 0.5) / ratio
        x2 = (boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] * 0.5) / ratio
        y2 = (boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] * 0.5) / ratio

        x1 = np.clip(x1, 0, orig_w - 1)
        y1 = np.clip(y1, 0, orig_h - 1)
        x2 = np.clip(x2, 0, orig_w - 1)
        y2 = np.clip(y2, 0, orig_h - 1)

        # Class-agnostic NMS across vehicle classes prevents duplicate car+truck boxes on the same object;
        # keep pedestrians separate from vehicles during NMS, then filter riders/passengers cleanly below.
        w_box = np.maximum(1.0, x2 - x1)
        h_box = np.maximum(1.0, y2 - y1)
        is_ped = (kept_cls == 0).astype(np.float32)
        offset = is_ped * (max(orig_w, orig_h) + 100.0)
        nms_boxes = np.stack([x1 + offset, y1 + offset, w_box, h_box], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(
            nms_boxes, kept_scores.tolist(), self.conf_threshold, self.nms_threshold
        )
        if len(indices) == 0:
            return []

        flat_idx = np.array(indices).reshape(-1)
        raw_dets: List[Detection] = []
        for i in flat_idx:
            cid = int(kept_cls[i])
            cname = COCO_ROAD_CLASS_MAP.get(cid)
            if not cname:
                continue
            bw = float(x2[i] - x1[i])
            bh = float(y2[i] - y1[i])
            if bw < 8 or bh < 12:
                continue
            raw_name = COCO_NAMES[cid] if cid < len(COCO_NAMES) else cname
            raw_dets.append(
                Detection(
                    bbox=(float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])),
                    confidence=float(kept_scores[i]),
                    class_id=cid,
                    class_name=cname,
                    raw_class_name=raw_name,
                )
            )
        return filter_riders_and_passengers(raw_dets)


class TorchvisionSSDLiteDetector:
    """BSD-3-Clause fallback detector when ONNX weights are absent."""

    def __init__(self, conf_threshold: float = DEFAULT_CONF_THRESHOLD) -> None:
        import torch
        from torchvision.models.detection import (
            SSDLite320_MobileNet_V3_Large_Weights,
            ssdlite320_mobilenet_v3_large,
        )

        self.torch = torch
        weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        self.model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
        self.conf_threshold = float(conf_threshold)
        self.license = "BSD-3-Clause"
        self.backend_name = "Torchvision SSDLite320-MobileNetV3"

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        with self.torch.no_grad():
            pred = self.model([tensor])[0]
        boxes = pred["boxes"].cpu().numpy()
        labels = pred["labels"].cpu().numpy()
        scores = pred["scores"].cpu().numpy()
        out: List[Detection] = []
        for box, lab, sc in zip(boxes, labels, scores):
            if sc < self.conf_threshold:
                continue
            cname = TORCHVISION_COCO_MAP.get(int(lab))
            if not cname:
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            if (x2 - x1) < 6 or (y2 - y1) < 8:
                continue
            out.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    confidence=float(sc),
                    class_id=int(lab),
                    class_name=cname,
                    raw_class_name=cname,
                )
            )
        return out


def filter_riders_and_passengers(dets: List[Detection]) -> List[Detection]:
    """Suppress person boxes that are seated ON a motorcycle/bicycle or INSIDE a truck/bus bed.

    In Indian mixed traffic, COCO detectors separately box motorcycle riders and flatbed
    truck passengers as 'person', which otherwise triggers bogus rider-vs-own-bike TTC alerts.
    """
    vehicles = [d for d in dets if d.class_name != "pedestrian"]
    kept: List[Detection] = []
    for d in dets:
        if d.class_name != "pedestrian":
            kept.append(d)
            continue
        px1, py1, px2, py2 = d.bbox
        p_area = max(1.0, (px2 - px1) * (py2 - py1))
        is_embedded = False
        for v in vehicles:
            vx1, vy1, vx2, vy2 = v.bbox
            ix1, iy1 = max(px1, vx1), max(py1, vy1)
            ix2, iy2 = min(px2, vx2), min(py2, vy2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            overlap_ratio = inter / p_area
            vh = max(1.0, vy2 - vy1)
            # Rider above ground line of motorcycle/bicycle, OR passenger well inside truck/bus/car hull
            if v.class_name in ("motorcycle", "bicycle") and overlap_ratio >= 0.45 and py2 <= vy2 + vh * 0.12:
                is_embedded = True
                break
            if v.class_name in ("truck", "bus", "car") and overlap_ratio >= 0.55 and py2 <= vy2 - vh * 0.18:
                is_embedded = True
                break
        if not is_embedded:
            kept.append(d)
    return kept


class CallableDetector:
    """Adapter for deterministic unit/integration tests."""

    def __init__(self, fn: Callable[[np.ndarray], List[Detection]], name: str = "MockDetector") -> None:
        self._fn = fn
        self.backend_name = name
        self.license = "test"

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        return self._fn(frame_bgr)


def download_model_weights(model_key: str) -> Optional[Path]:
    """Download an Apache-2.0 YOLOX ONNX model cleanly if missing."""
    info = MODEL_REGISTRY.get(model_key)
    if not info or not info.get("url") or not info.get("filename"):
        return None
    target = MODELS_DIR / info["filename"]
    if target.exists() and target.stat().st_size > 100_000:
        return target
    try:
        import requests

        resp = requests.get(info["url"], stream=True, timeout=60)
        resp.raise_for_status()
        tmp = target.with_suffix(".part")
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(65536):
                if chunk:
                    f.write(chunk)
        tmp.replace(target)
        return target
    except Exception as exc:
        logger.warning("Failed downloading %s: %s", model_key, exc)
        return None


def load_detector(
    model_key: str = "yolox_tiny",
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    nms_threshold: float = DEFAULT_NMS_THRESHOLD,
    allow_download: bool = False,
):
    """Load requested detector with graceful fallback across available weights."""
    candidates = [model_key]
    for fallback in ("yolox_tiny", "yolox_nano"):
        if fallback not in candidates:
            candidates.append(fallback)

    errors: Dict[str, str] = {}
    for key in candidates:
        if key == "torchvision_ssdlite":
            try:
                return TorchvisionSSDLiteDetector(conf_threshold=conf_threshold)
            except Exception as exc:
                errors[key] = str(exc)
                continue
        info = MODEL_REGISTRY.get(key)
        if not info or not info.get("filename"):
            continue
        weight_path = MODELS_DIR / info["filename"]
        if not weight_path.exists() and allow_download:
            downloaded = download_model_weights(key)
            if downloaded:
                weight_path = downloaded
        if weight_path.exists() and weight_path.stat().st_size > 100_000:
            try:
                return YOLOXOnnxDetector(
                    model_path=weight_path,
                    input_size=info["input_size"],
                    conf_threshold=conf_threshold,
                    nms_threshold=nms_threshold,
                )
            except Exception as exc:
                errors[key] = str(exc)
        else:
            errors[key] = f"Weights missing at {weight_path}"

    # Final fallback: Torchvision SSDLite (BSD-3-Clause)
    try:
        return TorchvisionSSDLiteDetector(conf_threshold=conf_threshold)
    except Exception as exc:
        errors["torchvision_ssdlite"] = str(exc)
        raise RuntimeError(f"No detector could be initialized: {errors}")
