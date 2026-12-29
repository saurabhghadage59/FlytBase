"""Tests for SQLite schema initialization, constraints, indexes, and duplicates."""

from __future__ import annotations

import sqlite3

import pytest

from sentinel.app.schemas import (
    Alert,
    AlertSeverity,
    Event,
    Frame,
    Observation,
    Telemetry,
    ZoneId,
)
from sentinel.app.storage import (
    AlertRepository,
    DatabaseManager,
    EventRepository,
    FrameRepository,
    ObservationRepository,
    TelemetryRepository,
)


def test_initialize_is_idempotent_and_creates_expected_tables(
    temp_db: DatabaseManager,
) -> None:
    temp_db.initialize()
    tables = temp_db.list_tables()
    assert tables == [
        "alert_rule_evaluations",
        "alerts",
        "correlation_decisions",
        "detections",
        "event_lifecycle_transitions",
        "event_observations",
        "event_scores",
        "events",
        "evidence_bundles",
        "frames",
        "ingestion_rejections",
        "observations",
        "operator_actions",
        "processing_runs",
        "telemetry",
        "verify_records",
        "video_frames",
        "videos",
    ]
    assert temp_db.count_rows("events") == 0
    assert temp_db.count_rows("alerts") == 0


def test_expected_indexes_exist(temp_db: DatabaseManager) -> None:
    indexes = set(temp_db.list_indexes())
    expected = {
        "idx_telemetry_timestamp",
        "idx_frames_timestamp",
        "idx_frames_object_category",
        "idx_frames_zone",
        "idx_frames_telemetry_id",
        "idx_observations_timestamp",
        "idx_observations_object_category",
        "idx_observations_zone",
        "idx_observations_frame_id",
        "idx_events_start_timestamp",
        "idx_events_zone",
        "idx_alerts_created_at",
        "idx_alerts_event_id",
    }
    assert expected.issubset(indexes)


def test_primary_key_duplicate_policy_skips_cleanly(temp_db: DatabaseManager) -> None:
    tel = Telemetry(telemetry_id="TEL-0001", timestamp="2026-12-15T08:00:00Z")
    frame = Frame(
        frame_id="FRM-0001",
        timestamp="2026-12-15T08:00:00Z",
        description="Initial frame.",
        activity="idle",
        zone=ZoneId.MAIN_GATE,
        telemetry_id="TEL-0001",
    )
    obs = Observation(
        observation_id="OBS-FRM-0001",
        frame_id="FRM-0001",
        timestamp="2026-12-15T08:00:00Z",
        zone=ZoneId.MAIN_GATE,
        activity="idle",
    )

    with temp_db.transaction() as conn:
        assert TelemetryRepository.insert_if_absent(conn, tel) is True
        assert TelemetryRepository.insert_if_absent(conn, tel) is False
        assert FrameRepository.insert_if_absent(conn, frame) is True
        assert FrameRepository.insert_if_absent(conn, frame) is False
        assert ObservationRepository.insert_if_absent(conn, obs) is True
        assert ObservationRepository.insert_if_absent(conn, obs) is False


def test_foreign_key_enforcement_rejects_orphan_frame_telemetry_ref(
    temp_db: DatabaseManager,
) -> None:
    orphan_frame = Frame(
        frame_id="FRM-ORPHAN",
        timestamp="2026-12-15T08:00:00Z",
        description="References nonexistent telemetry.",
        activity="idle",
        zone=ZoneId.PARKING,
        telemetry_id="TEL-NONEXISTENT",
    )
    with pytest.raises(sqlite3.IntegrityError):
        with temp_db.transaction() as conn:
            FrameRepository.insert_if_absent(conn, orphan_frame)


def test_events_and_alerts_tables_accept_future_records(
    temp_db: DatabaseManager,
) -> None:
    event = Event(
        event_id="EVT-0001",
        start_timestamp="2026-12-15T08:00:00Z",
        zone=ZoneId.CONTROL_ROOM_EXTERIOR,
        summary="Test event insert.",
    )
    alert = Alert(
        alert_id="ALT-0001",
        event_id="EVT-0001",
        created_at="2026-12-15T08:01:00Z",
        zone=ZoneId.CONTROL_ROOM_EXTERIOR,
        severity=AlertSeverity.HIGH,
        title="Test alert",
        rationale="Test rationale",
    )
    with temp_db.transaction() as conn:
        assert EventRepository.insert_if_absent(conn, event) is True
        assert AlertRepository.insert_if_absent(conn, alert) is True

    assert temp_db.count_rows("events") == 1
    assert temp_db.count_rows("alerts") == 1


def test_count_rows_rejects_unlisted_table(temp_db: DatabaseManager) -> None:
    with pytest.raises(ValueError, match="Unsupported table name"):
        temp_db.count_rows("frames; DROP TABLE frames;")
