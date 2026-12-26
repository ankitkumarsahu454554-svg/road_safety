"""Typed dataclasses shared across backend, vision, intelligence, and reporting."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Detection:
    bbox: tuple  # (x1, y1, x2, y2) pixel coordinates
    confidence: float
    class_id: int
    class_name: str
    raw_class_name: str = ""

    @property
    def ground_point(self) -> tuple:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, float(y2))

    @property
    def center(self) -> tuple:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    @property
    def height(self) -> float:
        return max(1.0, float(self.bbox[3] - self.bbox[1]))

    @property
    def width(self) -> float:
        return max(1.0, float(self.bbox[2] - self.bbox[0]))


@dataclass
class TrackState:
    track_id: int
    class_name: str
    bbox: tuple
    confidence: float
    frame_index: int
    timestamp_s: float
    ground_point: tuple
    age: int = 1
    hits: int = 1
    world_point: Optional[tuple] = None  # (x_m, y_m) when calibrated


@dataclass
class ConflictEventRecord:
    event_id: str
    analysis_id: str
    timestamp_s: float
    frame_index: int
    track_a_id: int
    track_a_class: str
    track_b_id: int
    track_b_class: str
    interaction_type: str
    conflict_category: str
    is_calibrated: bool
    ttc_s: Optional[float]
    ttc_label: str
    pet_s: Optional[float]
    ttcz_s: Optional[float]
    min_distance_m: Optional[float]
    min_distance_norm: Optional[float]
    convergence_angle_deg: float
    maneuver_flag: bool
    max_decel_proxy: float
    speed_a_kmh: Optional[float]
    speed_b_kmh: Optional[float]
    center_x_norm: float
    center_y_norm: float
    in_roi: bool
    risk_score: float
    risk_level: str
    obs_quality: float
    recurrence_count: int = 1
    explanation_text: str = ""
    score_breakdown: Dict[str, Any] = field(default_factory=dict)
    review_status: str = "unreviewed"
    review_notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SiteAssessmentRecord:
    site_id: str
    site_name: str
    village_or_town: str = ""
    district: str = ""
    state: str = ""
    road_name: str = ""
    road_class: str = "Rural / Village Road"
    crossing_type: str = "Uncontrolled Midblock"
    context_tags: str = ""
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    lanes: int = 2
    carriageway_width_m: Optional[float] = None
    median_refuge: str = "Absent"
    footpath_status: str = "Absent"
    crossing_markings: str = "Absent"
    guard_rails: str = "Absent"
    signage_status: str = "Missing"
    traffic_calming: str = "Absent"
    lighting_status: str = "None"
    obstructions: str = ""
    visibility_notes: str = ""
    peak_window: str = ""
    weather_surface: str = "Clear / Dry"
    manual_ped_count_15m: Optional[int] = None
    manual_veh_count_15m: Optional[int] = None
    camera_height_m: Optional[float] = None
    notes: str = ""
    created_at: str = ""
