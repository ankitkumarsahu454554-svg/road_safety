"""Before-and-after site comparison with explicit non-causality safeguards."""

from __future__ import annotations

from typing import Any, Dict, List

from analytics.exposure_analysis import compute_exposure_metrics


def compare_analyses(
    before_analysis: Dict[str, Any],
    before_events: List[dict],
    after_analysis: Dict[str, Any],
    after_events: List[dict],
) -> Dict[str, Any]:
    """Compare conflict counts, risk profile, and exposure-normalized rates across two clips."""
    b_exp = compute_exposure_metrics(
        len(before_events),
        int(before_analysis.get("high_risk_count", 0)),
        int(before_analysis.get("total_unique_pedestrians", 0)),
        int(before_analysis.get("total_unique_vehicles", 0)),
        float(before_analysis.get("video_duration_s", 0.0)),
    )
    a_exp = compute_exposure_metrics(
        len(after_events),
        int(after_analysis.get("high_risk_count", 0)),
        int(after_analysis.get("total_unique_pedestrians", 0)),
        int(after_analysis.get("total_unique_vehicles", 0)),
        float(after_analysis.get("video_duration_s", 0.0)),
    )

    def _pct_change(b, a):
        if b is None or a is None or b == 0:
            return None
        return round(((a - b) / b) * 100.0, 1)

    same_site = bool(
        before_analysis.get("site_id")
        and after_analysis.get("site_id")
        and before_analysis.get("site_id") == after_analysis.get("site_id")
    )
    same_calibration = bool(before_analysis.get("is_calibrated")) == bool(after_analysis.get("is_calibrated"))
    same_detector = before_analysis.get("detector_key") == after_analysis.get("detector_key")

    warnings = []
    if not same_site:
        warnings.append("Selected recordings are not linked to the same Site ID.")
    if not same_calibration:
        warnings.append("Calibration mode differs between baseline and follow-up clips.")
    if not same_detector:
        warnings.append("Different detector models were used; detection recall may vary.")
    if before_analysis.get("camera_motion_flagged") or after_analysis.get("camera_motion_flagged"):
        warnings.append("At least one clip triggered the moving-camera warning.")
    warnings.append(
        "Causality caveat: Observed changes in conflict rates do NOT prove an intervention caused the "
        "change unless time-of-day, traffic volume/exposure, weather, season, and regression-to-the-mean are controlled."
    )

    # Category deltas
    all_cats = sorted(
        set(e.get("conflict_category", "") for e in before_events)
        | set(e.get("conflict_category", "") for e in after_events)
    )
    cat_rows = [
        {
            "category": c,
            "before": sum(1 for e in before_events if e.get("conflict_category") == c),
            "after": sum(1 for e in after_events if e.get("conflict_category") == c),
        }
        for c in all_cats
        if c
    ]

    return {
        "before_label": before_analysis.get("video_name", "Before"),
        "after_label": after_analysis.get("video_name", "After"),
        "before_counts": {
            "total_conflicts": len(before_events),
            "high": int(before_analysis.get("high_risk_count", 0)),
            "medium": int(before_analysis.get("medium_risk_count", 0)),
            "low": int(before_analysis.get("low_risk_count", 0)),
            "pedestrians": int(before_analysis.get("total_unique_pedestrians", 0)),
            "vehicles": int(before_analysis.get("total_unique_vehicles", 0)),
            "duration_s": float(before_analysis.get("video_duration_s", 0.0)),
        },
        "after_counts": {
            "total_conflicts": len(after_events),
            "high": int(after_analysis.get("high_risk_count", 0)),
            "medium": int(after_analysis.get("medium_risk_count", 0)),
            "low": int(after_analysis.get("low_risk_count", 0)),
            "pedestrians": int(after_analysis.get("total_unique_pedestrians", 0)),
            "vehicles": int(after_analysis.get("total_unique_vehicles", 0)),
            "duration_s": float(after_analysis.get("video_duration_s", 0.0)),
        },
        "before_exposure": b_exp,
        "after_exposure": a_exp,
        "deltas_pct": {
            "total_conflicts": _pct_change(len(before_events), len(after_events)),
            "conflicts_per_min": _pct_change(b_exp["conflicts_per_min"], a_exp["conflicts_per_min"]),
            "conflicts_per_100_users": _pct_change(b_exp["conflicts_per_100_users"], a_exp["conflicts_per_100_users"]),
        },
        "category_comparison": cat_rows,
        "warnings": warnings,
    }
