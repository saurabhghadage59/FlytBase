"""Tests for the ingestion pipeline, rejection auditing, and idempotency."""

from __future__ import annotations

from sentinel.app.ingestion import IngestionPipeline
from sentinel.app.storage import DatabaseManager


def test_full_dataset_ingestion_counts_and_tables(
    temp_db: DatabaseManager, settings
) -> None:
    pipeline = IngestionPipeline(temp_db)
    report = pipeline.run(
        frames_path=settings.frames_dataset_path,
        telemetry_path=settings.telemetry_dataset_path,
    )

    assert report.total_input_records == 132
    assert report.valid_records == 132
    assert report.stored_records == 128
    assert report.duplicate_records == 4
    assert report.invalid_records == 0
    assert report.missing_telemetry_records == 10
    assert report.partial_telemetry_records == 4
    assert report.observations_stored == 128

    assert temp_db.count_rows("telemetry") == 118
    assert temp_db.count_rows("frames") == 128
    assert temp_db.count_rows("observations") == 128
    assert temp_db.count_rows("events") == 0
    assert temp_db.count_rows("alerts") == 0
    assert temp_db.count_rows("ingestion_rejections") == 0


def test_repeated_ingestion_is_idempotent(
    temp_db: DatabaseManager, settings
) -> None:
    pipeline = IngestionPipeline(temp_db)
    first = pipeline.run(
        frames_path=settings.frames_dataset_path,
        telemetry_path=settings.telemetry_dataset_path,
    )
    second = pipeline.run(
        frames_path=settings.frames_dataset_path,
        telemetry_path=settings.telemetry_dataset_path,
    )

    assert first.stored_records == 128
    assert second.total_input_records == 132
    assert second.stored_records == 0
    assert second.duplicate_records == 132
    assert second.observations_stored == 0
    assert second.telemetry_stats.stored == 0
    assert second.telemetry_stats.duplicates == 118
    assert temp_db.count_rows("frames") == 128


def test_invalid_records_are_recorded_not_silently_dropped(
    temp_db: DatabaseManager,
) -> None:
    raw_telemetry = [
        {
            "telemetry_id": "TEL-OK",
            "timestamp": "2026-12-15T08:00:00Z",
            "altitude_m": 0.0,
            "speed_mps": 0.0,
        },
        {
            "telemetry_id": "TEL-BAD",
            "timestamp": "2026-12-15T08:00:00Z",
            "battery_pct": 150.0,
        },
    ]
    raw_frames = [
        {
            "frame_id": "FRM-OK-1",
            "timestamp": "2026-12-15T08:00:00Z",
            "description": "Valid frame with zero-valued telemetry.",
            "object_category": "person",
            "activity": "standing",
            "zone": "main_gate",
            "telemetry_id": "TEL-OK",
        },
        {
            "frame_id": "FRM-OK-2",
            "timestamp": "2026-12-15T08:01:00Z",
            "description": "Valid frame with missing telemetry.",
            "activity": "scene_clear",
            "zone": "parking",
            "telemetry_id": None,
        },
        {
            "frame_id": "FRM-BAD-TS",
            "timestamp": "2026-12-15T08:02:00",
            "description": "Naive timestamp should be rejected.",
            "activity": "idle",
            "zone": "warehouse",
        },
        {
            "frame_id": "FRM-BAD-TEL-REF",
            "timestamp": "2026-12-15T08:03:00Z",
            "description": "Dangling telemetry reference should be rejected.",
            "activity": "idle",
            "zone": "warehouse",
            "telemetry_id": "TEL-MISSING-REF",
        },
    ]

    pipeline = IngestionPipeline(temp_db)
    report = pipeline.ingest_records(raw_frames=raw_frames, raw_telemetry=raw_telemetry)

    assert report.telemetry_stats.stored == 1
    assert report.telemetry_stats.invalid == 1
    assert report.total_input_records == 4
    assert report.valid_records == 2
    assert report.stored_records == 2
    assert report.invalid_records == 2
    assert report.missing_telemetry_records == 2
    assert temp_db.count_rows("frames") == 2
    assert temp_db.count_rows("observations") == 2
    assert temp_db.count_rows("ingestion_rejections") == 3
