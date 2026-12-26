"""RFC-4180 CSV exporters for conflict event ledgers and human-review sheets."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List

CSV_COLUMNS = [
    "event_id",
    "analysis_id",
    "event_stage",
    "timestamp_s",
    "start_time_s",
    "end_time_s",
    "duration_s",
    "obs_frames",
    "merged_count",
    "frame_index",
    "track_a_id",
    "track_a_class",
    "motion_state_a",
    "track_b_id",
    "track_b_class",
    "motion_state_b",
    "interaction_type",
    "conflict_category",
    "is_calibrated",
    "ttc_s",
    "ttc_label",
    "pet_s",
    "ttcz_s",
    "min_distance_m",
    "min_distance_norm",
    "convergence_angle_deg",
    "maneuver_flag",
    "speed_a_kmh",
    "speed_b_kmh",
    "in_roi",
    "risk_score",
    "risk_level",
    "obs_quality",
    "recurrence_count",
    "snapshot_path",
    "review_status",
    "review_notes",
    "explanation_text",
]

HUMAN_REVIEW_COLUMNS = [
    "event_id",
    "timestamp_s",
    "start_time_s",
    "end_time_s",
    "road_user_ids",
    "road_user_classes",
    "event_screenshot_reference",
    "risk_level",
    "risk_score",
    "suggested_explanation",
    "human_review_label",
    "reviewer_comments",
]


def export_events_csv(events: List[dict], output_path: Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for ev in events:
            writer.writerow(ev)
    return output_path


def export_human_review_csv(events: List[dict], output_path: Path) -> Path:
    """Export blank/current human-review worksheet (never invents human labels).

    Allowed values for `human_review_label`:
      Genuine conflict | False positive | Uncertain | Insufficient video evidence
    """
    label_map = {
        "genuine_conflict": "Genuine conflict",
        "false_positive": "False positive",
        "uncertain": "Uncertain",
        "insufficient_evidence": "Insufficient video evidence",
        "unreviewed": "",
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HUMAN_REVIEW_COLUMNS)
        writer.writeheader()
        for ev in events:
            status = str(ev.get("review_status", "unreviewed"))
            writer.writerow(
                {
                    "event_id": ev.get("event_id", ""),
                    "timestamp_s": ev.get("timestamp_s", ""),
                    "start_time_s": ev.get("start_time_s", ev.get("timestamp_s", "")),
                    "end_time_s": ev.get("end_time_s", ev.get("timestamp_s", "")),
                    "road_user_ids": f"{ev.get('track_a_id', '')} | {ev.get('track_b_id', '')}",
                    "road_user_classes": f"{ev.get('track_a_class', '')} ({ev.get('motion_state_a', 'unknown')}) | {ev.get('track_b_class', '')} ({ev.get('motion_state_b', 'unknown')})",
                    "event_screenshot_reference": ev.get("snapshot_path", ""),
                    "risk_level": str(ev.get("risk_level", "")).upper(),
                    "risk_score": ev.get("risk_score", ""),
                    "suggested_explanation": ev.get("explanation_text", ""),
                    "human_review_label": label_map.get(status, ""),
                    "reviewer_comments": ev.get("review_notes", ""),
                }
            )
    return output_path
