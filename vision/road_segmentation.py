"""Crossing region-of-interest (ROI) polygons and spatial conflict-zone utilities."""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np


def default_crossing_roi(width: int, height: int) -> List[Tuple[float, float]]:
    """Return a sensible village-crossing band ROI polygon covering the mid-lower road."""
    return [
        (width * 0.14, height * 0.48),
        (width * 0.86, height * 0.48),
        (width * 0.94, height * 0.88),
        (width * 0.06, height * 0.88),
    ]


def point_in_polygon(
    point: Tuple[float, float],
    polygon: List[Tuple[float, float]],
) -> bool:
    if not polygon or len(polygon) < 3:
        return True  # Full frame treated as active zone if user clears ROI
    contour = np.array(polygon, dtype=np.float32).reshape((-1, 1, 2))
    res = cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False)
    return res >= 0


def distance_to_polygon_px(
    point: Tuple[float, float],
    polygon: List[Tuple[float, float]],
) -> float:
    """Unsigned distance (px) to ROI polygon; 0.0 if inside."""
    if not polygon or len(polygon) < 3:
        return 0.0
    contour = np.array(polygon, dtype=np.float32).reshape((-1, 1, 2))
    signed = cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), True)
    return 0.0 if signed >= 0 else float(-signed)


def polygon_centroid(polygon: List[Tuple[float, float]]) -> Tuple[float, float]:
    if not polygon:
        return (0.0, 0.0)
    arr = np.array(polygon, dtype=np.float64)
    return (float(arr[:, 0].mean()), float(arr[:, 1].mean()))


def roi_from_normalized(
    norm_points: List[Tuple[float, float]],
    width: int,
    height: int,
) -> List[Tuple[float, float]]:
    return [(float(x * width), float(y * height)) for x, y in norm_points]


def normalize_polygon(
    polygon: List[Tuple[float, float]],
    width: int,
    height: int,
) -> List[List[float]]:
    w = max(1.0, float(width))
    h = max(1.0, float(height))
    return [[round(float(x / w), 4), round(float(y / h), 4)] for x, y in polygon]


def build_crossing_mask(
    width: int,
    height: int,
    polygon: Optional[List[Tuple[float, float]]],
) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    if polygon and len(polygon) >= 3:
        pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [pts], 255)
    else:
        mask[:, :] = 255
    return mask
