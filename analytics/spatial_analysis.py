"""Spatial conflict grid density and recurring hotspot identification."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


def compute_conflict_heatmap(
    events: List[dict],
    cols: int = 12,
    rows: int = 8,
    weighted_by_risk: bool = True,
) -> np.ndarray:
    """Return a (rows, cols) grid of conflict intensity in normalized image coordinates."""
    grid = np.zeros((rows, cols), dtype=np.float64)
    for ev in events:
        xn = float(np.clip(ev.get("center_x_norm", 0.5), 0.0, 0.9999))
        yn = float(np.clip(ev.get("center_y_norm", 0.5), 0.0, 0.9999))
        c = int(xn * cols)
        r = int(yn * rows)
        w = (float(ev.get("risk_score", 50.0)) / 50.0) if weighted_by_risk else 1.0
        grid[r, c] += w
    return grid


def identify_recurring_hotspots(
    events: List[dict],
    cols: int = 8,
    rows: int = 6,
    min_count: int = 2,
) -> List[dict]:
    buckets = {}
    for ev in events:
        xn = float(np.clip(ev.get("center_x_norm", 0.5), 0.0, 0.9999))
        yn = float(np.clip(ev.get("center_y_norm", 0.5), 0.0, 0.9999))
        key = (int(xn * cols), int(yn * rows))
        buckets.setdefault(key, []).append(ev)

    hotspots = []
    for (c, r), grp in buckets.items():
        if len(grp) < min_count:
            continue
        hotspots.append(
            {
                "cell": f"R{r + 1}-C{c + 1}",
                "x_norm_center": round((c + 0.5) / cols, 3),
                "y_norm_center": round((r + 0.5) / rows, 3),
                "event_count": len(grp),
                "high_risk_count": sum(1 for g in grp if g.get("risk_level") == "high"),
                "mean_risk_score": round(float(np.mean([g.get("risk_score", 0.0) for g in grp])), 1),
                "dominant_interaction": max(
                    set(g.get("interaction_type", "") for g in grp),
                    key=lambda x: sum(1 for g in grp if g.get("interaction_type") == x),
                ),
            }
        )
    hotspots.sort(key=lambda d: (d["high_risk_count"], d["event_count"], d["mean_risk_score"]), reverse=True)
    return hotspots


def compute_crossing_zone_share(events: List[dict]) -> Tuple[int, int]:
    in_roi = sum(1 for e in events if e.get("in_roi"))
    return in_roi, len(events) - in_roi
