"""Traffic exposure normalization for defensible safety comparison."""

from __future__ import annotations

from typing import Dict, Optional


def compute_exposure_metrics(
    total_conflicts: int,
    high_risk_count: int,
    total_pedestrians: int,
    total_vehicles: int,
    duration_s: float,
) -> Dict[str, Optional[float]]:
    """Compute conflicts normalized per minute, per 100 pedestrians, and per 100 vehicles.

    Returns None when the denominator is zero (never fabricates division results).
    """
    minutes = max(0.0, float(duration_s)) / 60.0
    total_users = int(total_pedestrians) + int(total_vehicles)
    return {
        "conflicts_per_min": round(total_conflicts / minutes, 2) if minutes > 0.05 else None,
        "high_risk_per_min": round(high_risk_count / minutes, 2) if minutes > 0.05 else None,
        "conflicts_per_100_peds": round((total_conflicts / total_pedestrians) * 100.0, 2)
        if total_pedestrians > 0
        else None,
        "conflicts_per_100_vehicles": round((total_conflicts / total_vehicles) * 100.0, 2)
        if total_vehicles > 0
        else None,
        "conflicts_per_100_users": round((total_conflicts / total_users) * 100.0, 2)
        if total_users > 0
        else None,
        "ped_to_vehicle_ratio": round(total_pedestrians / total_vehicles, 3)
        if total_vehicles > 0
        else None,
    }
