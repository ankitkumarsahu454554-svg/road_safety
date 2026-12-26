"""Optional 4-point planar homography camera calibration.

SCIENTIFIC GUARDRAIL:
When no valid calibration is supplied, `is_calibrated` is False and metric
conversions (meters, m/s, km/h) refuse to return fabricated real-world numbers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class CameraCalibration:
    is_calibrated: bool = False
    image_points: List[Tuple[float, float]] = field(default_factory=list)
    real_width_m: float = 0.0
    real_length_m: float = 0.0
    homography: Optional[List[List[float]]] = None
    notes: str = "Uncalibrated image-space mode (no physical meters or km/h reported)."

    def _H(self) -> Optional[np.ndarray]:
        if not self.is_calibrated or not self.homography:
            return None
        return np.array(self.homography, dtype=np.float64)

    def image_to_world_m(self, point_px: Tuple[float, float]) -> Optional[Tuple[float, float]]:
        """Project a ground-plane pixel point (x, y) into metric road-plane coordinates (X_m, Y_m)."""
        H = self._H()
        if H is None:
            return None
        src = np.array([[[float(point_px[0]), float(point_px[1])]]], dtype=np.float64)
        dst = cv2.perspectiveTransform(src, H)[0, 0]
        if not np.all(np.isfinite(dst)):
            return None
        # Reject absurd extrapolations far outside the road plane (numerical horizon blow-up)
        if abs(dst[0]) > 250.0 or abs(dst[1]) > 250.0:
            return None
        return (float(dst[0]), float(dst[1]))

    def distance_m(
        self,
        pt_a_px: Tuple[float, float],
        pt_b_px: Tuple[float, float],
    ) -> Optional[float]:
        wa = self.image_to_world_m(pt_a_px)
        wb = self.image_to_world_m(pt_b_px)
        if wa is None or wb is None:
            return None
        return float(np.hypot(wa[0] - wb[0], wa[1] - wb[1]))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_calibrated": self.is_calibrated,
            "image_points": [list(p) for p in self.image_points],
            "real_width_m": self.real_width_m,
            "real_length_m": self.real_length_m,
            "homography": self.homography,
            "notes": self.notes,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "CameraCalibration":
        if not data or not data.get("is_calibrated") or not data.get("homography"):
            return cls()
        return cls(
            is_calibrated=True,
            image_points=[tuple(p) for p in data.get("image_points", [])],
            real_width_m=float(data.get("real_width_m", 0.0)),
            real_length_m=float(data.get("real_length_m", 0.0)),
            homography=data.get("homography"),
            notes=str(data.get("notes", "4-point planar homography calibration")),
        )


def build_homography_calibration(
    image_points: List[Tuple[float, float]],
    real_width_m: float,
    real_length_m: float,
    notes: str = "",
) -> CameraCalibration:
    """Construct and validate a 4-point planar homography from image quadrilateral to meters.

    Point ordering expected: top-left, top-right, bottom-right, bottom-left on road plane.
    """
    if len(image_points) != 4:
        raise ValueError("Exactly 4 road-plane reference points are required.")
    if real_width_m <= 0.2 or real_length_m <= 0.2:
        raise ValueError("Real-world width and length must each exceed 0.2 meters.")

    src = np.array(image_points, dtype=np.float32)
    area = float(cv2.contourArea(src))
    if area < 400.0:
        raise ValueError("Reference quadrilateral is too small or nearly collinear.")

    # Verify convexity (non-self-intersecting quad)
    if not cv2.isContourConvex(src.astype(np.int32)):
        raise ValueError(
            "Reference points must form a convex quadrilateral ordered clockwise "
            "(top-left → top-right → bottom-right → bottom-left)."
        )

    dst = np.array(
        [
            [0.0, 0.0],
            [real_width_m, 0.0],
            [real_width_m, real_length_m],
            [0.0, real_length_m],
        ],
        dtype=np.float32,
    )
    H = cv2.getPerspectiveTransform(src, dst)
    if H is None or not np.all(np.isfinite(H)) or abs(np.linalg.det(H)) < 1e-12:
        raise ValueError("Degenerate homography matrix; check reference points.")

    # Reprojection sanity check
    reproj = cv2.perspectiveTransform(src.reshape(1, -1, 2), H)[0]
    err = float(np.max(np.linalg.norm(reproj - dst, axis=1)))
    if err > 0.05:
        raise ValueError(f"Homography reprojection error too high ({err:.3f} m).")

    return CameraCalibration(
        is_calibrated=True,
        image_points=[(float(x), float(y)) for x, y in image_points],
        real_width_m=float(real_width_m),
        real_length_m=float(real_length_m),
        homography=H.tolist(),
        notes=notes or f"4-pt homography ({real_width_m:.1f}m × {real_length_m:.1f}m, err={err:.4f}m)",
    )
