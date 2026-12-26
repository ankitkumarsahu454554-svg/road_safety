"""Conflict event categorization and optional human-label-gated ML refiner.

ML classifier (RandomForest) is strictly disabled until ≥20 human-verified
events ('genuine_conflict' / 'false_positive') exist in SQLite.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import HEAVY_VEHICLE_CLASSES


def classify_interaction_type(class_a: str, class_b: str) -> str:
    """Canonical road-user pair interaction type prioritized for Theme 02."""
    pair = sorted([class_a, class_b])
    s = set(pair)
    if "pedestrian" in s:
        other = next((c for c in pair if c != "pedestrian"), "pedestrian")
        if other in ("motorcycle", "bicycle"):
            return "Two-Wheeler / Cycle ↔ Pedestrian"
        if other in HEAVY_VEHICLE_CLASSES:
            return "Heavy Vehicle ↔ Pedestrian"
        if other == "pedestrian":
            return "Pedestrian ↔ Pedestrian"
        return "Car / Light Vehicle ↔ Pedestrian"
    if "motorcycle" in s:
        other = next((c for c in pair if c != "motorcycle"), "motorcycle")
        if other in HEAVY_VEHICLE_CLASSES:
            return "Heavy Vehicle ↔ Two-Wheeler"
        if other == "bicycle":
            return "Two-Wheeler ↔ Bicycle"
        if other == "motorcycle":
            return "Two-Wheeler ↔ Two-Wheeler"
        return "Car / Light Vehicle ↔ Two-Wheeler"
    if "bicycle" in s:
        other = next((c for c in pair if c != "bicycle"), "bicycle")
        return f"{other.replace('_', ' ').title()} ↔ Bicycle"
    return f"{pair[0].replace('_', ' ').title()} ↔ {pair[1].replace('_', ' ').title()}"


def classify_conflict_category(
    convergence_angle_deg: float,
    pet_s: Optional[float],
    in_roi: bool,
) -> str:
    ang = abs(float(convergence_angle_deg))
    if 50.0 <= ang <= 135.0:
        return "Crossing Path Conflict"
    if ang > 135.0:
        return "Head-On / Wrong-Way Conflict"
    if pet_s is not None and in_roi:
        return "Zone Encroachment Conflict"
    if ang < 25.0:
        return "Rear-End / Close Following"
    return "Oblique Merging / Weaving"


def train_optional_review_classifier(
    labeled_events: List[Dict[str, Any]],
    min_samples: int = 20,
) -> Dict[str, Any]:
    """Train a lightweight RandomForest only when enough genuine human labels exist."""
    usable = [
        e for e in labeled_events
        if e.get("review_status") in ("genuine_conflict", "false_positive")
    ]
    y = np.array([1 if e["review_status"] == "genuine_conflict" else 0 for e in usable])
    if len(usable) < min_samples or len(np.unique(y)) < 2:
        return {
            "trained": False,
            "reason": (
                f"Requires at least {min_samples} human-verified events covering both "
                f"'genuine_conflict' and 'false_positive' classes (currently {len(usable)})."
            ),
            "sample_count": len(usable),
        }

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_validate

    X = np.array(
        [
            [
                float(e.get("ttc_s") if e.get("ttc_s") is not None else 9.9),
                float(e.get("pet_s") if e.get("pet_s") is not None else 9.9),
                float(e.get("min_distance_norm") if e.get("min_distance_norm") is not None else 5.0),
                float(e.get("convergence_angle_deg") or 0.0),
                1.0 if e.get("maneuver_flag") else 0.0,
                float(e.get("risk_score") or 0.0),
                float(e.get("obs_quality") or 0.8),
            ]
            for e in usable
        ],
        dtype=np.float64,
    )
    min_class = int(min(np.sum(y == 0), np.sum(y == 1)))
    n_splits = max(2, min(5, min_class))
    clf = RandomForestClassifier(n_estimators=60, max_depth=4, random_state=42)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    res = cross_validate(clf, X, y, cv=cv, scoring=["precision", "recall", "f1"])
    clf.fit(X, y)
    return {
        "trained": True,
        "sample_count": len(usable),
        "cv_folds": n_splits,
        "precision": round(float(np.mean(res["test_precision"])), 3),
        "recall": round(float(np.mean(res["test_recall"])), 3),
        "f1": round(float(np.mean(res["test_f1"])), 3),
        "model": clf,
        "feature_names": [
            "ttc_s", "pet_s", "min_distance_norm", "convergence_angle_deg",
            "maneuver_flag", "risk_score", "obs_quality",
        ],
    }
