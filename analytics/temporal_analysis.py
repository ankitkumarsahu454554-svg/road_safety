"""Temporal conflict aggregation and timeline binning."""

from __future__ import annotations

from typing import List

import pandas as pd


def events_to_dataframe(events: List[dict]) -> pd.DataFrame:
    if not events:
        return pd.DataFrame(
            columns=[
                "event_id", "timestamp_s", "risk_score", "risk_level",
                "interaction_type", "conflict_category", "ttc_s", "pet_s",
                "ttcz_s", "min_distance_m", "min_distance_norm",
                "center_x_norm", "center_y_norm", "review_status",
            ]
        )
    return pd.DataFrame(events)


def compute_time_bins(events: List[dict], duration_s: float, bin_seconds: float = 5.0) -> pd.DataFrame:
    """Count conflicts per time bin and risk band across the analyzed video."""
    bin_s = max(1.0, float(bin_seconds))
    dur = max(bin_s, float(duration_s))
    n_bins = int(dur // bin_s) + (1 if dur % bin_s > 0.01 else 0)
    rows = []
    for i in range(n_bins):
        t0 = i * bin_s
        t1 = min(dur, (i + 1) * bin_s)
        sub = [e for e in events if t0 <= float(e.get("timestamp_s", 0.0)) < (t1 + 1e-6 if i == n_bins - 1 else t1)]
        rows.append(
            {
                "window": f"{t0:.0f}–{t1:.0f}s",
                "start_s": t0,
                "total": len(sub),
                "high": sum(1 for e in sub if e.get("risk_level") == "high"),
                "medium": sum(1 for e in sub if e.get("risk_level") == "medium"),
                "low": sum(1 for e in sub if e.get("risk_level") == "low"),
            }
        )
    return pd.DataFrame(rows)


def compute_peak_window(events: List[dict], duration_s: float, bin_seconds: float = 10.0) -> dict:
    df = compute_time_bins(events, duration_s, bin_seconds)
    if df.empty or df["total"].sum() == 0:
        return {"window": "N/A", "count": 0}
    idx = int(df["total"].idxmax())
    return {"window": str(df.loc[idx, "window"]), "count": int(df.loc[idx, "total"])}
