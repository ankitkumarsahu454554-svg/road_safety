"""SQLite repository helpers for CrossingRisk AI."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from database.db import get_connection, init_db


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class CrossingRiskRepository:
    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path
        init_db(db_path)

    # ------------------------------------------------------------------
    # Sites
    # ------------------------------------------------------------------
    def upsert_site(self, site: Dict[str, Any]) -> str:
        conn = get_connection(self.db_path)
        try:
            created = site.get("created_at") or _now_iso()
            cols = [
                "site_id", "site_name", "village_or_town", "district", "state",
                "road_name", "road_class", "crossing_type", "context_tags",
                "latitude", "longitude", "lanes", "carriageway_width_m",
                "median_refuge", "footpath_status", "crossing_markings",
                "guard_rails", "signage_status", "traffic_calming",
                "lighting_status", "obstructions", "visibility_notes",
                "peak_window", "weather_surface", "manual_ped_count_15m",
                "manual_veh_count_15m", "camera_height_m", "notes", "created_at",
            ]
            values = [site.get(c) if c != "created_at" else created for c in cols]
            placeholders = ",".join("?" * len(cols))
            updates = ",".join(f"{c}=excluded.{c}" for c in cols[1:])
            conn.execute(
                f"INSERT INTO sites ({','.join(cols)}) VALUES ({placeholders}) "
                f"ON CONFLICT(site_id) DO UPDATE SET {updates}",
                values,
            )
            conn.commit()
            return str(site["site_id"])
        finally:
            conn.close()

    def list_sites(self) -> List[Dict[str, Any]]:
        conn = get_connection(self.db_path)
        try:
            rows = conn.execute("SELECT * FROM sites ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_site(self, site_id: str) -> Optional[Dict[str, Any]]:
        conn = get_connection(self.db_path)
        try:
            row = conn.execute("SELECT * FROM sites WHERE site_id=?", (site_id,)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def delete_site(self, site_id: str) -> None:
        conn = get_connection(self.db_path)
        try:
            conn.execute("DELETE FROM sites WHERE site_id=?", (site_id,))
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Analyses
    # ------------------------------------------------------------------
    def create_analysis(self, record: Dict[str, Any]) -> str:
        conn = get_connection(self.db_path)
        try:
            payload = dict(record)
            payload.setdefault("created_at", _now_iso())
            for jk in ("calibration_json", "roi_polygon_json", "class_counts_json", "config_json"):
                if isinstance(payload.get(jk), (dict, list)):
                    payload[jk] = json.dumps(payload[jk])
                elif jk not in payload or payload[jk] is None:
                    payload[jk] = "{}" if jk != "roi_polygon_json" else "[]"
            cols = [
                "analysis_id", "video_name", "original_video_path", "annotated_video_path",
                "site_id", "site_label", "data_source", "intervention_stage",
                "detector_key", "tracker_type", "is_calibrated", "calibration_json",
                "roi_polygon_json", "camera_motion_flagged", "camera_motion_median_px",
                "video_width", "video_height", "video_fps", "video_duration_s",
                "sampled_frames", "sample_fps", "processing_time_s", "effective_fps",
                "total_unique_pedestrians", "total_unique_vehicles", "class_counts_json",
                "total_interactions", "raw_candidate_triggers", "suppressed_stationary",
                "total_conflicts", "high_risk_count", "medium_risk_count", "low_risk_count",
                "status", "error_message", "config_json", "created_at",
            ]
            vals = [payload.get(c) for c in cols]
            placeholders = ",".join("?" * len(cols))
            conn.execute(
                f"INSERT OR REPLACE INTO analyses ({','.join(cols)}) VALUES ({placeholders})",
                vals,
            )
            conn.commit()
            return str(payload["analysis_id"])
        finally:
            conn.close()

    def update_analysis(self, analysis_id: str, updates: Dict[str, Any]) -> None:
        if not updates:
            return
        conn = get_connection(self.db_path)
        try:
            clean = {}
            for k, v in updates.items():
                if k.endswith("_json") and isinstance(v, (dict, list)):
                    clean[k] = json.dumps(v)
                else:
                    clean[k] = v
            set_clause = ",".join(f"{k}=?" for k in clean)
            conn.execute(
                f"UPDATE analyses SET {set_clause} WHERE analysis_id=?",
                list(clean.values()) + [analysis_id],
            )
            conn.commit()
        finally:
            conn.close()

    def list_analyses(self, limit: int = 100) -> List[Dict[str, Any]]:
        conn = get_connection(self.db_path)
        try:
            rows = conn.execute(
                "SELECT * FROM analyses ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._hydrate_analysis(dict(r)) for r in rows]
        finally:
            conn.close()

    def get_analysis(self, analysis_id: str) -> Optional[Dict[str, Any]]:
        conn = get_connection(self.db_path)
        try:
            row = conn.execute(
                "SELECT * FROM analyses WHERE analysis_id=?", (analysis_id,)
            ).fetchone()
            return self._hydrate_analysis(dict(row)) if row else None
        finally:
            conn.close()

    def delete_analysis(self, analysis_id: str) -> None:
        conn = get_connection(self.db_path)
        try:
            conn.execute("DELETE FROM analyses WHERE analysis_id=?", (analysis_id,))
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _hydrate_analysis(row: Dict[str, Any]) -> Dict[str, Any]:
        for jk, default in (
            ("calibration_json", {}),
            ("roi_polygon_json", []),
            ("class_counts_json", {}),
            ("config_json", {}),
        ):
            raw = row.get(jk)
            key = jk.replace("_json", "")
            try:
                row[key] = json.loads(raw) if isinstance(raw, str) and raw else default
            except json.JSONDecodeError:
                row[key] = default
        row["is_calibrated"] = bool(row.get("is_calibrated"))
        row["camera_motion_flagged"] = bool(row.get("camera_motion_flagged"))
        return row

    # ------------------------------------------------------------------
    # Conflict events & human verification
    # ------------------------------------------------------------------
    def insert_events(self, events: List[Dict[str, Any]]) -> None:
        if not events:
            return
        conn = get_connection(self.db_path)
        try:
            cols = [
                "event_id", "analysis_id", "timestamp_s", "start_time_s", "end_time_s",
                "duration_s", "obs_frames", "merged_count", "event_stage", "frame_index",
                "track_a_id", "track_a_class", "track_b_id", "track_b_class",
                "motion_state_a", "motion_state_b",
                "interaction_type", "conflict_category", "is_calibrated",
                "ttc_s", "ttc_label", "pet_s", "ttcz_s", "min_distance_m",
                "min_distance_norm", "convergence_angle_deg", "maneuver_flag",
                "max_decel_proxy", "speed_a_kmh", "speed_b_kmh",
                "center_x_norm", "center_y_norm", "in_roi",
                "risk_score", "risk_level", "obs_quality", "recurrence_count",
                "explanation_text", "score_breakdown_json", "snapshot_path",
                "review_status", "review_notes", "reviewed_at",
            ]
            placeholders = ",".join("?" * len(cols))
            rows = []
            for ev in events:
                bd = ev.get("score_breakdown_json", ev.get("score_breakdown", {}))
                if isinstance(bd, dict):
                    bd = json.dumps(bd)
                ts_val = float(ev.get("timestamp_s", 0.0))
                rows.append([
                    ev.get("event_id"),
                    ev.get("analysis_id"),
                    ts_val,
                    float(ev.get("start_time_s", ts_val)),
                    float(ev.get("end_time_s", ts_val)),
                    float(ev.get("duration_s", 0.0)),
                    int(ev.get("obs_frames", 1)),
                    int(ev.get("merged_count", 1)),
                    str(ev.get("event_stage", "candidate_conflict")),
                    int(ev.get("frame_index", 0)),
                    int(ev.get("track_a_id", 0)),
                    str(ev.get("track_a_class", "")),
                    int(ev.get("track_b_id", 0)),
                    str(ev.get("track_b_class", "")),
                    str(ev.get("motion_state_a", "unknown")),
                    str(ev.get("motion_state_b", "unknown")),
                    str(ev.get("interaction_type", "")),
                    str(ev.get("conflict_category", "")),
                    1 if ev.get("is_calibrated") else 0,
                    ev.get("ttc_s"),
                    str(ev.get("ttc_label", "")),
                    ev.get("pet_s"),
                    ev.get("ttcz_s"),
                    ev.get("min_distance_m"),
                    ev.get("min_distance_norm"),
                    float(ev.get("convergence_angle_deg", 0.0)),
                    1 if ev.get("maneuver_flag") else 0,
                    float(ev.get("max_decel_proxy", 0.0)),
                    ev.get("speed_a_kmh"),
                    ev.get("speed_b_kmh"),
                    float(ev.get("center_x_norm", 0.5)),
                    float(ev.get("center_y_norm", 0.5)),
                    1 if ev.get("in_roi") else 0,
                    float(ev.get("risk_score", 0.0)),
                    str(ev.get("risk_level", "low")),
                    float(ev.get("obs_quality", 1.0)),
                    int(ev.get("recurrence_count", 1)),
                    str(ev.get("explanation_text", "")),
                    bd or "{}",
                    str(ev.get("snapshot_path", "")),
                    str(ev.get("review_status", "unreviewed")),
                    str(ev.get("review_notes", "")),
                    ev.get("reviewed_at"),
                ])
            conn.executemany(
                f"INSERT OR REPLACE INTO conflict_events ({','.join(cols)}) VALUES ({placeholders})",
                rows,
            )
            conn.commit()
        finally:
            conn.close()

    def list_events(
        self,
        analysis_id: Optional[str] = None,
        risk_levels: Optional[List[str]] = None,
        review_status: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        conn = get_connection(self.db_path)
        try:
            clauses = []
            params: List[Any] = []
            if analysis_id:
                clauses.append("analysis_id=?")
                params.append(analysis_id)
            if risk_levels:
                clauses.append(f"risk_level IN ({','.join('?' * len(risk_levels))})")
                params.extend(risk_levels)
            if review_status:
                clauses.append("review_status=?")
                params.append(review_status)
            where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
            rows = conn.execute(
                f"SELECT * FROM conflict_events {where} ORDER BY risk_score DESC, timestamp_s ASC",
                params,
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                try:
                    d["score_breakdown"] = json.loads(d.get("score_breakdown_json") or "{}")
                except json.JSONDecodeError:
                    d["score_breakdown"] = {}
                d["is_calibrated"] = bool(d.get("is_calibrated"))
                d["maneuver_flag"] = bool(d.get("maneuver_flag"))
                d["in_roi"] = bool(d.get("in_roi"))
                out.append(d)
            return out
        finally:
            conn.close()

    def update_event_review(self, event_id: str, status: str, notes: str = "") -> None:
        stage_map = {
            "genuine_conflict": "confirmed_conflict",
            "false_positive": "rejected_false_positive",
            "uncertain": "uncertain_review",
            "insufficient_evidence": "insufficient_evidence",
            "unreviewed": "candidate_conflict",
        }
        stage = stage_map.get(status, "candidate_conflict")
        conn = get_connection(self.db_path)
        try:
            conn.execute(
                "UPDATE conflict_events SET review_status=?, event_stage=?, review_notes=?, reviewed_at=? WHERE event_id=?",
                (status, stage, notes, _now_iso(), event_id),
            )
            conn.commit()
        finally:
            conn.close()

    def list_labeled_events_for_ml(self) -> List[Dict[str, Any]]:
        conn = get_connection(self.db_path)
        try:
            rows = conn.execute(
                "SELECT * FROM conflict_events WHERE review_status IN ('genuine_conflict', 'false_positive')"
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Track summaries
    # ------------------------------------------------------------------
    def insert_track_summaries(self, analysis_id: str, tracks: List[Dict[str, Any]]) -> None:
        if not tracks:
            return
        conn = get_connection(self.db_path)
        try:
            conn.execute("DELETE FROM track_summaries WHERE analysis_id=?", (analysis_id,))
            conn.executemany(
                "INSERT INTO track_summaries (analysis_id, track_id, class_name, first_time_s, "
                "last_time_s, obs_count, avg_conf, entered_roi, motion_state, mean_speed_kmh, path_json) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        analysis_id,
                        int(t["track_id"]),
                        str(t["class_name"]),
                        float(t["first_time_s"]),
                        float(t["last_time_s"]),
                        int(t["obs_count"]),
                        float(t["avg_conf"]),
                        1 if t.get("entered_roi") else 0,
                        str(t.get("motion_state", "unknown")),
                        t.get("mean_speed_kmh"),
                        json.dumps(t.get("path", [])),
                    )
                    for t in tracks
                ],
            )
            conn.commit()
        finally:
            conn.close()

    def list_track_summaries(self, analysis_id: str) -> List[Dict[str, Any]]:
        conn = get_connection(self.db_path)
        try:
            rows = conn.execute(
                "SELECT * FROM track_summaries WHERE analysis_id=? ORDER BY track_id ASC",
                (analysis_id,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                try:
                    d["path"] = json.loads(d.get("path_json") or "[]")
                except json.JSONDecodeError:
                    d["path"] = []
                d["entered_roi"] = bool(d.get("entered_roi"))
                out.append(d)
            return out
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Aggregate stats for dashboard
    # ------------------------------------------------------------------
    def get_dashboard_totals(self) -> Dict[str, Any]:
        conn = get_connection(self.db_path)
        try:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_videos,
                    COALESCE(SUM(total_unique_pedestrians), 0) AS total_pedestrians,
                    COALESCE(SUM(total_unique_vehicles), 0) AS total_vehicles,
                    COALESCE(SUM(total_conflicts), 0) AS total_conflicts,
                    COALESCE(SUM(high_risk_count), 0) AS high_risk,
                    COALESCE(SUM(medium_risk_count), 0) AS medium_risk,
                    COALESCE(SUM(low_risk_count), 0) AS low_risk,
                    COALESCE(AVG(NULLIF(effective_fps, 0)), 0.0) AS avg_fps
                FROM analyses
                WHERE status='completed'
                """
            ).fetchone()
            return dict(row) if row else {}
        finally:
            conn.close()
