"""SQLite connection management with WAL mode and schema initialization."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional

from config import DB_PATH

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS sites (
    site_id TEXT PRIMARY KEY,
    site_name TEXT NOT NULL,
    village_or_town TEXT DEFAULT '',
    district TEXT DEFAULT '',
    state TEXT DEFAULT '',
    road_name TEXT DEFAULT '',
    road_class TEXT DEFAULT 'Rural / Village Road',
    crossing_type TEXT DEFAULT 'Uncontrolled Midblock',
    context_tags TEXT DEFAULT '',
    latitude REAL,
    longitude REAL,
    lanes INTEGER DEFAULT 2,
    carriageway_width_m REAL,
    median_refuge TEXT DEFAULT 'Absent',
    footpath_status TEXT DEFAULT 'Absent',
    crossing_markings TEXT DEFAULT 'Absent',
    guard_rails TEXT DEFAULT 'Absent',
    signage_status TEXT DEFAULT 'Missing',
    traffic_calming TEXT DEFAULT 'Absent',
    lighting_status TEXT DEFAULT 'None',
    obstructions TEXT DEFAULT '',
    visibility_notes TEXT DEFAULT '',
    peak_window TEXT DEFAULT '',
    weather_surface TEXT DEFAULT 'Clear / Dry',
    manual_ped_count_15m INTEGER,
    manual_veh_count_15m INTEGER,
    camera_height_m REAL,
    notes TEXT DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS calibration_profiles (
    profile_id TEXT PRIMARY KEY,
    site_id TEXT,
    profile_name TEXT NOT NULL,
    image_points_json TEXT NOT NULL,
    real_width_m REAL NOT NULL,
    real_length_m REAL NOT NULL,
    homography_json TEXT NOT NULL,
    notes TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (site_id) REFERENCES sites(site_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS analyses (
    analysis_id TEXT PRIMARY KEY,
    video_name TEXT NOT NULL,
    original_video_path TEXT,
    annotated_video_path TEXT,
    site_id TEXT,
    site_label TEXT DEFAULT 'Unassigned Site',
    data_source TEXT DEFAULT 'field_fixed_cctv',
    intervention_stage TEXT DEFAULT 'baseline',
    detector_key TEXT DEFAULT 'yolox_tiny',
    tracker_type TEXT DEFAULT 'bytetrack',
    is_calibrated INTEGER DEFAULT 0,
    calibration_json TEXT DEFAULT '{}',
    roi_polygon_json TEXT DEFAULT '[]',
    camera_motion_flagged INTEGER DEFAULT 0,
    camera_motion_median_px REAL DEFAULT 0.0,
    video_width INTEGER DEFAULT 0,
    video_height INTEGER DEFAULT 0,
    video_fps REAL DEFAULT 0.0,
    video_duration_s REAL DEFAULT 0.0,
    sampled_frames INTEGER DEFAULT 0,
    sample_fps REAL DEFAULT 0.0,
    processing_time_s REAL DEFAULT 0.0,
    effective_fps REAL DEFAULT 0.0,
    total_unique_pedestrians INTEGER DEFAULT 0,
    total_unique_vehicles INTEGER DEFAULT 0,
    class_counts_json TEXT DEFAULT '{}',
    total_interactions INTEGER DEFAULT 0,
    raw_candidate_triggers INTEGER DEFAULT 0,
    suppressed_stationary INTEGER DEFAULT 0,
    total_conflicts INTEGER DEFAULT 0,
    high_risk_count INTEGER DEFAULT 0,
    medium_risk_count INTEGER DEFAULT 0,
    low_risk_count INTEGER DEFAULT 0,
    status TEXT DEFAULT 'completed',
    error_message TEXT DEFAULT '',
    config_json TEXT DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (site_id) REFERENCES sites(site_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS conflict_events (
    event_id TEXT PRIMARY KEY,
    analysis_id TEXT NOT NULL,
    timestamp_s REAL NOT NULL,
    start_time_s REAL DEFAULT 0.0,
    end_time_s REAL DEFAULT 0.0,
    duration_s REAL DEFAULT 0.0,
    obs_frames INTEGER DEFAULT 1,
    merged_count INTEGER DEFAULT 1,
    event_stage TEXT DEFAULT 'candidate_conflict',
    frame_index INTEGER NOT NULL,
    track_a_id INTEGER NOT NULL,
    track_a_class TEXT NOT NULL,
    track_b_id INTEGER NOT NULL,
    track_b_class TEXT NOT NULL,
    motion_state_a TEXT DEFAULT 'unknown',
    motion_state_b TEXT DEFAULT 'unknown',
    interaction_type TEXT NOT NULL,
    conflict_category TEXT NOT NULL,
    is_calibrated INTEGER DEFAULT 0,
    ttc_s REAL,
    ttc_label TEXT DEFAULT '',
    pet_s REAL,
    ttcz_s REAL,
    min_distance_m REAL,
    min_distance_norm REAL,
    convergence_angle_deg REAL,
    maneuver_flag INTEGER DEFAULT 0,
    max_decel_proxy REAL DEFAULT 0.0,
    speed_a_kmh REAL,
    speed_b_kmh REAL,
    center_x_norm REAL,
    center_y_norm REAL,
    in_roi INTEGER DEFAULT 0,
    risk_score REAL NOT NULL,
    risk_level TEXT NOT NULL,
    obs_quality REAL DEFAULT 1.0,
    recurrence_count INTEGER DEFAULT 1,
    explanation_text TEXT DEFAULT '',
    score_breakdown_json TEXT DEFAULT '{}',
    snapshot_path TEXT DEFAULT '',
    review_status TEXT DEFAULT 'unreviewed',
    review_notes TEXT DEFAULT '',
    reviewed_at TEXT,
    FOREIGN KEY (analysis_id) REFERENCES analyses(analysis_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS track_summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    class_name TEXT NOT NULL,
    first_time_s REAL NOT NULL,
    last_time_s REAL NOT NULL,
    obs_count INTEGER NOT NULL,
    avg_conf REAL NOT NULL,
    entered_roi INTEGER DEFAULT 0,
    motion_state TEXT DEFAULT 'unknown',
    mean_speed_kmh REAL,
    path_json TEXT DEFAULT '[]',
    FOREIGN KEY (analysis_id) REFERENCES analyses(analysis_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_events_analysis ON conflict_events(analysis_id);
CREATE INDEX IF NOT EXISTS idx_events_risk ON conflict_events(risk_level);
CREATE INDEX IF NOT EXISTS idx_tracks_analysis ON track_summaries(analysis_id);
"""


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path else DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
    except sqlite3.OperationalError:
        pass
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def _ensure_migrations(conn: sqlite3.Connection) -> None:
    """Safely add v2 columns to existing SQLite databases without losing data."""
    migrations = {
        "analyses": [
            ("total_interactions", "INTEGER DEFAULT 0"),
            ("raw_candidate_triggers", "INTEGER DEFAULT 0"),
            ("suppressed_stationary", "INTEGER DEFAULT 0"),
        ],
        "conflict_events": [
            ("start_time_s", "REAL DEFAULT 0.0"),
            ("end_time_s", "REAL DEFAULT 0.0"),
            ("duration_s", "REAL DEFAULT 0.0"),
            ("obs_frames", "INTEGER DEFAULT 1"),
            ("merged_count", "INTEGER DEFAULT 1"),
            ("event_stage", "TEXT DEFAULT 'candidate_conflict'"),
            ("motion_state_a", "TEXT DEFAULT 'unknown'"),
            ("motion_state_b", "TEXT DEFAULT 'unknown'"),
            ("snapshot_path", "TEXT DEFAULT ''"),
        ],
        "track_summaries": [
            ("motion_state", "TEXT DEFAULT 'unknown'"),
        ],
    }
    for table, cols in migrations.items():
        existing = {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        for col_name, col_def in cols:
            if col_name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def};")


def init_db(db_path: Optional[Path] = None) -> None:
    conn = get_connection(db_path)
    try:
        conn.executescript(SCHEMA_SQL)
        _ensure_migrations(conn)
        conn.commit()
    finally:
        conn.close()
