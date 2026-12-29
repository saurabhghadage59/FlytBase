"""SQLite database initialization and transaction management for Sentinel."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger("sentinel.storage.database")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS telemetry (
    telemetry_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    drone_id TEXT,
    latitude REAL CHECK (latitude IS NULL OR (latitude >= -90.0 AND latitude <= 90.0)),
    longitude REAL CHECK (longitude IS NULL OR (longitude >= -180.0 AND longitude <= 180.0)),
    altitude_m REAL CHECK (altitude_m IS NULL OR (altitude_m >= 0.0 AND altitude_m <= 5000.0)),
    heading_deg REAL CHECK (heading_deg IS NULL OR (heading_deg >= 0.0 AND heading_deg < 360.0)),
    speed_mps REAL CHECK (speed_mps IS NULL OR (speed_mps >= 0.0 AND speed_mps <= 150.0)),
    battery_pct REAL CHECK (battery_pct IS NULL OR (battery_pct >= 0.0 AND battery_pct <= 100.0)),
    gimbal_pitch_deg REAL CHECK (gimbal_pitch_deg IS NULL OR (gimbal_pitch_deg >= -90.0 AND gimbal_pitch_deg <= 30.0)),
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS frames (
    frame_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    description TEXT NOT NULL,
    object_category TEXT,
    activity TEXT NOT NULL,
    zone TEXT NOT NULL,
    telemetry_id TEXT,
    source_type TEXT NOT NULL,
    source_ref TEXT,
    camera_id TEXT,
    drone_id TEXT,
    sequence_index INTEGER CHECK (sequence_index IS NULL OR sequence_index >= 0),
    metadata_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY (telemetry_id) REFERENCES telemetry (telemetry_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS observations (
    observation_id TEXT PRIMARY KEY,
    frame_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    zone TEXT NOT NULL,
    object_category TEXT,
    activity TEXT NOT NULL,
    detector_confidence REAL CHECK (detector_confidence IS NULL OR (detector_confidence >= 0.0 AND detector_confidence <= 1.0)),
    telemetry_status TEXT NOT NULL,
    quality TEXT NOT NULL,
    source_ref TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY (frame_id) REFERENCES frames (frame_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    start_timestamp TEXT NOT NULL,
    end_timestamp TEXT,
    zone TEXT NOT NULL,
    object_category TEXT,
    summary TEXT NOT NULL,
    status TEXT NOT NULL,
    source_frame_ids_json TEXT NOT NULL DEFAULT '[]',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    activity_summary TEXT NOT NULL DEFAULT '',
    first_seen TEXT,
    last_seen TEXT,
    observation_count INTEGER NOT NULL DEFAULT 0,
    telemetry_ids_json TEXT NOT NULL DEFAULT '[]',
    correlation_rationale TEXT NOT NULL DEFAULT '',
    created_at TEXT,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS event_observations (
    observation_id TEXT PRIMARY KEY,
    event_id TEXT NOT NULL,
    frame_id TEXT NOT NULL,
    link_type TEXT NOT NULL,
    match_strength REAL CHECK (match_strength IS NULL OR (match_strength >= 0.0 AND match_strength <= 1.0)),
    rationale TEXT NOT NULL,
    linked_at TEXT NOT NULL,
    FOREIGN KEY (observation_id) REFERENCES observations (observation_id) ON DELETE CASCADE,
    FOREIGN KEY (event_id) REFERENCES events (event_id) ON DELETE CASCADE,
    FOREIGN KEY (frame_id) REFERENCES frames (frame_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS event_lifecycle_transitions (
    transition_id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL,
    from_status TEXT,
    to_status TEXT NOT NULL,
    trigger_rule TEXT NOT NULL,
    rationale TEXT NOT NULL,
    supporting_observation_id TEXT,
    transitioned_at TEXT NOT NULL,
    FOREIGN KEY (event_id) REFERENCES events (event_id) ON DELETE CASCADE,
    FOREIGN KEY (supporting_observation_id) REFERENCES observations (observation_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS correlation_decisions (
    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    observation_id TEXT NOT NULL UNIQUE,
    event_id TEXT NOT NULL,
    decision TEXT NOT NULL,
    candidate_event_id TEXT,
    factors_json TEXT NOT NULL DEFAULT '{}',
    rationale TEXT NOT NULL,
    decided_at TEXT NOT NULL,
    FOREIGN KEY (observation_id) REFERENCES observations (observation_id) ON DELETE CASCADE,
    FOREIGN KEY (event_id) REFERENCES events (event_id) ON DELETE CASCADE,
    FOREIGN KEY (candidate_event_id) REFERENCES events (event_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY,
    event_id TEXT,
    created_at TEXT NOT NULL,
    zone TEXT NOT NULL,
    severity TEXT NOT NULL,
    status TEXT NOT NULL,
    title TEXT NOT NULL,
    rationale TEXT NOT NULL,
    evidence_frame_ids_json TEXT NOT NULL DEFAULT '[]',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    rule_id TEXT,
    sps REAL,
    ecs REAL,
    band TEXT,
    recommended_action TEXT,
    bundle_id TEXT,
    updated_at TEXT,
    FOREIGN KEY (event_id) REFERENCES events (event_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS event_scores (
    event_id TEXT PRIMARY KEY,
    sps REAL NOT NULL CHECK (sps >= 0.0 AND sps <= 100.0),
    ecs REAL NOT NULL CHECK (ecs >= 0.0 AND ecs <= 100.0),
    severity_band TEXT NOT NULL,
    sps_persistence REAL NOT NULL,
    sps_zone_sensitivity REAL NOT NULL,
    sps_time_risk REAL NOT NULL,
    sps_repetition REAL NOT NULL,
    sps_movement_anomaly REAL NOT NULL,
    ecs_observation_quality REAL NOT NULL,
    ecs_consistency REAL NOT NULL,
    ecs_timestamp_telemetry REAL NOT NULL,
    ecs_structured_evidence REAL NOT NULL,
    movement_rules_json TEXT NOT NULL DEFAULT '[]',
    breakdown_json TEXT NOT NULL DEFAULT '{}',
    scored_at TEXT NOT NULL,
    FOREIGN KEY (event_id) REFERENCES events (event_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS evidence_bundles (
    bundle_id TEXT PRIMARY KEY,
    event_id TEXT NOT NULL UNIQUE,
    bundle_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (event_id) REFERENCES events (event_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS alert_rule_evaluations (
    evaluation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL,
    rule_id TEXT NOT NULL,
    triggered INTEGER NOT NULL,
    reason TEXT NOT NULL,
    sps REAL NOT NULL,
    ecs REAL NOT NULL,
    evaluated_at TEXT NOT NULL,
    UNIQUE (event_id, rule_id),
    FOREIGN KEY (event_id) REFERENCES events (event_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS videos (
    video_id TEXT PRIMARY KEY,
    original_filename TEXT NOT NULL,
    stored_path TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    duration_seconds REAL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    fps REAL,
    total_frame_count INTEGER,
    video_format TEXT NOT NULL,
    status TEXT NOT NULL,
    uploaded_at TEXT NOT NULL,
    sha256_prefix TEXT NOT NULL,
    limitations_json TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS processing_runs (
    processing_id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    confidence_threshold REAL NOT NULL,
    img_size INTEGER NOT NULL,
    sampling_interval_seconds REAL NOT NULL,
    execution_device TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    total_extracted_frames INTEGER NOT NULL DEFAULT 0,
    total_processed_frames INTEGER NOT NULL DEFAULT 0,
    total_detection_instances INTEGER NOT NULL DEFAULT 0,
    person_detection_count INTEGER NOT NULL DEFAULT 0,
    vehicle_detection_count INTEGER NOT NULL DEFAULT 0,
    other_detection_count INTEGER NOT NULL DEFAULT 0,
    processing_duration_seconds REAL NOT NULL DEFAULT 0.0,
    errors_json TEXT NOT NULL DEFAULT '[]',
    FOREIGN KEY (video_id) REFERENCES videos (video_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS video_frames (
    frame_id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL,
    processing_run_id TEXT NOT NULL,
    original_frame_index INTEGER NOT NULL,
    source_timestamp_ms REAL,
    timestamp_reliable INTEGER NOT NULL DEFAULT 1,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    original_path TEXT NOT NULL,
    annotated_path TEXT,
    extracted_at TEXT NOT NULL,
    FOREIGN KEY (video_id) REFERENCES videos (video_id) ON DELETE CASCADE,
    FOREIGN KEY (processing_run_id) REFERENCES processing_runs (processing_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS detections (
    detection_id TEXT PRIMARY KEY,
    frame_id TEXT NOT NULL,
    processing_run_id TEXT NOT NULL,
    class_id INTEGER NOT NULL,
    class_name TEXT NOT NULL,
    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    x_min REAL NOT NULL,
    y_min REAL NOT NULL,
    x_max REAL NOT NULL,
    y_max REAL NOT NULL,
    image_width INTEGER NOT NULL,
    image_height INTEGER NOT NULL,
    track_id INTEGER,
    FOREIGN KEY (frame_id) REFERENCES video_frames (frame_id) ON DELETE CASCADE,
    FOREIGN KEY (processing_run_id) REFERENCES processing_runs (processing_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS verify_records (
    verify_id TEXT PRIMARY KEY,
    event_id TEXT NOT NULL,
    video_id TEXT,
    before_sps REAL NOT NULL,
    before_ecs REAL NOT NULL,
    before_outcome TEXT NOT NULL,
    extra_frames_sampled INTEGER NOT NULL DEFAULT 0,
    extra_detections_found INTEGER NOT NULL DEFAULT 0,
    after_sps REAL NOT NULL,
    after_ecs REAL NOT NULL,
    final_outcome TEXT NOT NULL,
    rationale TEXT NOT NULL,
    verified_at TEXT NOT NULL,
    FOREIGN KEY (event_id) REFERENCES events (event_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS operator_actions (
    action_id INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_id TEXT NOT NULL,
    action_status TEXT NOT NULL,
    operator_note TEXT NOT NULL DEFAULT '',
    acted_at TEXT NOT NULL,
    FOREIGN KEY (alert_id) REFERENCES alerts (alert_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS ingestion_rejections (
    rejection_id INTEGER PRIMARY KEY AUTOINCREMENT,
    record_type TEXT NOT NULL,
    raw_identifier TEXT,
    reason TEXT NOT NULL,
    raw_payload_json TEXT NOT NULL,
    ingested_at TEXT NOT NULL
);

-- Indexes for temporal, spatial, object-category, and relational lookups
CREATE INDEX IF NOT EXISTS idx_telemetry_timestamp ON telemetry (timestamp);
CREATE INDEX IF NOT EXISTS idx_telemetry_drone_id ON telemetry (drone_id);

CREATE INDEX IF NOT EXISTS idx_frames_timestamp ON frames (timestamp);
CREATE INDEX IF NOT EXISTS idx_frames_object_category ON frames (object_category);
CREATE INDEX IF NOT EXISTS idx_frames_zone ON frames (zone);
CREATE INDEX IF NOT EXISTS idx_frames_telemetry_id ON frames (telemetry_id);

CREATE INDEX IF NOT EXISTS idx_observations_timestamp ON observations (timestamp);
CREATE INDEX IF NOT EXISTS idx_observations_object_category ON observations (object_category);
CREATE INDEX IF NOT EXISTS idx_observations_zone ON observations (zone);
CREATE INDEX IF NOT EXISTS idx_observations_frame_id ON observations (frame_id);
CREATE INDEX IF NOT EXISTS idx_observations_telemetry_status ON observations (telemetry_status);

CREATE INDEX IF NOT EXISTS idx_events_start_timestamp ON events (start_timestamp);
CREATE INDEX IF NOT EXISTS idx_events_zone ON events (zone);
CREATE INDEX IF NOT EXISTS idx_events_object_category ON events (object_category);
CREATE INDEX IF NOT EXISTS idx_events_status ON events (status);

CREATE INDEX IF NOT EXISTS idx_alerts_created_at ON alerts (created_at);
CREATE INDEX IF NOT EXISTS idx_alerts_event_id ON alerts (event_id);
CREATE INDEX IF NOT EXISTS idx_alerts_zone ON alerts (zone);
CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts (severity);
CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts (status);

CREATE INDEX IF NOT EXISTS idx_rejections_ingested_at ON ingestion_rejections (ingested_at);
CREATE INDEX IF NOT EXISTS idx_rejections_record_type ON ingestion_rejections (record_type);

CREATE INDEX IF NOT EXISTS idx_event_observations_event_id ON event_observations (event_id);
CREATE INDEX IF NOT EXISTS idx_event_observations_frame_id ON event_observations (frame_id);

CREATE INDEX IF NOT EXISTS idx_event_transitions_event_id ON event_lifecycle_transitions (event_id);
CREATE INDEX IF NOT EXISTS idx_event_transitions_to_status ON event_lifecycle_transitions (to_status);
CREATE INDEX IF NOT EXISTS idx_event_transitions_at ON event_lifecycle_transitions (transitioned_at);

CREATE INDEX IF NOT EXISTS idx_correlation_decisions_event_id ON correlation_decisions (event_id);
CREATE INDEX IF NOT EXISTS idx_correlation_decisions_decision ON correlation_decisions (decision);

CREATE INDEX IF NOT EXISTS idx_event_scores_band ON event_scores (severity_band);
CREATE INDEX IF NOT EXISTS idx_event_scores_sps ON event_scores (sps);
CREATE INDEX IF NOT EXISTS idx_event_scores_ecs ON event_scores (ecs);
CREATE INDEX IF NOT EXISTS idx_alert_rule_evals_event_id ON alert_rule_evaluations (event_id);
CREATE INDEX IF NOT EXISTS idx_alert_rule_evals_triggered ON alert_rule_evaluations (triggered);
CREATE INDEX IF NOT EXISTS idx_alerts_rule_id ON alerts (rule_id);
CREATE INDEX IF NOT EXISTS idx_processing_runs_video_id ON processing_runs (video_id);
CREATE INDEX IF NOT EXISTS idx_video_frames_video_id ON video_frames (video_id);
CREATE INDEX IF NOT EXISTS idx_video_frames_run_id ON video_frames (processing_run_id);
CREATE INDEX IF NOT EXISTS idx_detections_frame_id ON detections (frame_id);
CREATE INDEX IF NOT EXISTS idx_detections_run_id ON detections (processing_run_id);
CREATE INDEX IF NOT EXISTS idx_detections_class_name ON detections (class_name);
CREATE INDEX IF NOT EXISTS idx_detections_track_id ON detections (track_id);
"""

# Backward-compatible Stage 2 column additions for existing Stage 1 databases.
EVENT_STAGE_2_COLUMNS: tuple[tuple[str, str], ...] = (
    ("activity_summary", "TEXT NOT NULL DEFAULT ''"),
    ("first_seen", "TEXT"),
    ("last_seen", "TEXT"),
    ("observation_count", "INTEGER NOT NULL DEFAULT 0"),
    ("telemetry_ids_json", "TEXT NOT NULL DEFAULT '[]'"),
    ("correlation_rationale", "TEXT NOT NULL DEFAULT ''"),
    ("created_at", "TEXT"),
    ("updated_at", "TEXT"),
)

# Backward-compatible Stage 3 column additions for existing Stage 1/2 databases.
ALERT_STAGE_3_COLUMNS: tuple[tuple[str, str], ...] = (
    ("rule_id", "TEXT"),
    ("sps", "REAL"),
    ("ecs", "REAL"),
    ("band", "TEXT"),
    ("recommended_action", "TEXT"),
    ("bundle_id", "TEXT"),
    ("updated_at", "TEXT"),
)


class DatabaseManager:
    """Manages SQLite connections, safe schema initialization, and transactions.

    All connections enforce ``PRAGMA foreign_keys = ON`` and use parameterized
    queries in repository classes to prevent SQL injection.
    """

    def __init__(self, db_path: Path | str) -> None:
        """Initialize the database manager.

        Args:
            db_path: Path to the SQLite database file (created if missing).
        """
        self.db_path = Path(db_path)

    def connect(self) -> sqlite3.Connection:
        """Open a configured SQLite connection with foreign keys enabled.

        Returns:
            Open ``sqlite3.Connection`` with ``Row`` factory enabled.
        """
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self.db_path))
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON;")
        connection.execute("PRAGMA journal_mode = WAL;")
        return connection

    def initialize(self) -> None:
        """Idempotently create tables, apply Stage 2/3 migrations, and create indexes."""
        with self.transaction() as conn:
            conn.executescript(SCHEMA_SQL)
            self._apply_stage_2_migrations(conn)
            self._apply_stage_3_migrations(conn)
        logger.info("Initialized SQLite schema at %s", self.db_path.name)

    @staticmethod
    def _apply_stage_3_migrations(conn: sqlite3.Connection) -> None:
        """Safely add Stage 3 columns to pre-existing Stage 1/2 ``alerts`` tables."""
        existing_cols = {
            str(row["name"])
            for row in conn.execute("PRAGMA table_info(alerts);").fetchall()
        }
        for col_name, col_def in ALERT_STAGE_3_COLUMNS:
            if col_name not in existing_cols:
                conn.execute(
                    f"ALTER TABLE alerts ADD COLUMN {col_name} {col_def};"
                )
                logger.info("Migrated alerts table: added column %s", col_name)

    @staticmethod
    def _apply_stage_2_migrations(conn: sqlite3.Connection) -> None:
        """Safely add Stage 2 columns to pre-existing Stage 1 ``events`` tables.

        Existing rows and data are preserved without destructive alterations.
        """
        existing_cols = {
            str(row["name"])
            for row in conn.execute("PRAGMA table_info(events);").fetchall()
        }
        for col_name, col_def in EVENT_STAGE_2_COLUMNS:
            if col_name not in existing_cols:
                conn.execute(
                    f"ALTER TABLE events ADD COLUMN {col_name} {col_def};"
                )
                logger.info("Migrated events table: added column %s", col_name)

        det_cols = {
            str(row["name"])
            for row in conn.execute("PRAGMA table_info(detections);").fetchall()
        }
        if det_cols and "track_id" not in det_cols:
            conn.execute("ALTER TABLE detections ADD COLUMN track_id INTEGER;")
            logger.info("Migrated detections table: added column track_id")

        obs_sql_row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'observations';"
        ).fetchone()
        if obs_sql_row and "frame_id TEXT NOT NULL UNIQUE" in str(obs_sql_row["sql"]):
            conn.execute("PRAGMA foreign_keys = OFF;")
            conn.execute(
                """
                CREATE TABLE observations_new (
                    observation_id TEXT PRIMARY KEY,
                    frame_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    object_category TEXT,
                    activity TEXT NOT NULL,
                    detector_confidence REAL CHECK (detector_confidence IS NULL OR (detector_confidence >= 0.0 AND detector_confidence <= 1.0)),
                    telemetry_status TEXT NOT NULL,
                    quality TEXT NOT NULL,
                    source_ref TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    FOREIGN KEY (frame_id) REFERENCES frames (frame_id) ON DELETE CASCADE
                );
                """
            )
            conn.execute("INSERT INTO observations_new SELECT * FROM observations;")
            conn.execute("DROP TABLE observations;")
            conn.execute("ALTER TABLE observations_new RENAME TO observations;")
            conn.execute("PRAGMA foreign_keys = ON;")
            logger.info("Migrated observations table: dropped UNIQUE constraint on frame_id")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection wrapped in an atomic transaction.

        Commits on success, rolls back on any exception, and always closes the
        connection.

        Yields:
            Active ``sqlite3.Connection`` bound to the transaction.
        """
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            logger.exception("Database transaction rolled back due to error.")
            raise
        finally:
            conn.close()

    def list_tables(self) -> list[str]:
        """Return sorted user-defined table names in the database.

        Returns:
            Sorted list of table names excluding SQLite internal tables.
        """
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
                "ORDER BY name;"
            ).fetchall()
        return [str(row["name"]) for row in rows]

    def list_indexes(self) -> list[str]:
        """Return sorted user-defined index names in the database.

        Returns:
            Sorted list of index names excluding auto-created SQLite indexes.
        """
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'index' AND name NOT LIKE 'sqlite_%' "
                "ORDER BY name;"
            ).fetchall()
        return [str(row["name"]) for row in rows]

    def count_rows(self, table_name: str) -> int:
        """Return the row count for a known, allow-listed table.

        Args:
            table_name: Name of one of the initialized Sentinel tables.

        Returns:
            Number of rows currently stored in the table.

        Raises:
            ValueError: If ``table_name`` is not in the explicit allow-list.
        """
        allowed_tables = {
            "telemetry",
            "frames",
            "observations",
            "events",
            "event_observations",
            "event_lifecycle_transitions",
            "correlation_decisions",
            "event_scores",
            "evidence_bundles",
            "alert_rule_evaluations",
            "alerts",
            "ingestion_rejections",
            "videos",
            "processing_runs",
            "video_frames",
            "detections",
            "verify_records",
            "operator_actions",
        }
        if table_name not in allowed_tables:
            raise ValueError(f"Unsupported table name: {table_name!r}")

        with self.transaction() as conn:
            row = conn.execute(f"SELECT COUNT(*) AS cnt FROM {table_name};").fetchone()
        return int(row["cnt"])
