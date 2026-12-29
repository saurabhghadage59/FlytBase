"""Tests for Pydantic data contracts and validation rules."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from sentinel.app.schemas import (
    Alert,
    AlertSeverity,
    Event,
    Frame,
    ObjectCategory,
    Observation,
    Telemetry,
    TelemetryStatus,
    ZoneId,
)


def test_frame_valid_and_normalizes_timestamp_to_utc() -> None:
    offset_ts = "2026-12-15T13:30:00+05:30"
    frame = Frame(
        frame_id="FRM-1001",
        timestamp=offset_ts,
        description="Person walking near the main gate.",
        object_category=ObjectCategory.PERSON,
        activity="walking",
        zone=ZoneId.MAIN_GATE,
        telemetry_id=None,
    )
    assert frame.timestamp.tzinfo == timezone.utc
    assert frame.timestamp == datetime(2026, 12, 15, 8, 0, 0, tzinfo=timezone.utc)
    assert frame.telemetry_id is None


def test_frame_rejects_naive_timestamp() -> None:
    with pytest.raises(ValidationError, match="timezone-aware"):
        Frame(
            frame_id="FRM-1002",
            timestamp="2026-12-15T08:00:00",
            description="Naive timestamp frame.",
            activity="idle",
            zone=ZoneId.PARKING,
        )


def test_frame_rejects_unknown_extra_fields() -> None:
    with pytest.raises(ValidationError):
        Frame(
            frame_id="FRM-1003",
            timestamp="2026-12-15T08:00:00Z",
            description="Unexpected field frame.",
            activity="idle",
            zone=ZoneId.PARKING,
            ground_truth_label="should_fail",
        )


def test_frame_rejects_unsafe_identifier() -> None:
    with pytest.raises(ValidationError, match="Identifier"):
        Frame(
            frame_id="FRM-1; DROP TABLE frames;",
            timestamp="2026-12-15T08:00:00Z",
            description="Unsafe id test.",
            activity="idle",
            zone=ZoneId.PARKING,
        )


def test_telemetry_distinguishes_zero_from_missing() -> None:
    zero_tel = Telemetry(
        telemetry_id="TEL-ZERO",
        timestamp="2026-12-15T08:00:00Z",
        latitude=18.5204,
        longitude=73.8567,
        altitude_m=0.0,
        heading_deg=0.0,
        speed_mps=0.0,
        battery_pct=0.0,
    )
    missing_tel = Telemetry(
        telemetry_id="TEL-MISS",
        timestamp="2026-12-15T08:00:00Z",
        altitude_m=None,
        speed_mps=None,
        battery_pct=None,
    )
    assert zero_tel.altitude_m == 0.0
    assert zero_tel.speed_mps == 0.0
    assert zero_tel.battery_pct == 0.0
    assert zero_tel.is_partial is False

    assert missing_tel.altitude_m is None
    assert missing_tel.speed_mps is None
    assert missing_tel.is_partial is True


def test_telemetry_rejects_half_coordinate_pair() -> None:
    with pytest.raises(ValidationError, match="latitude and longitude"):
        Telemetry(
            telemetry_id="TEL-BAD-COORD",
            timestamp="2026-12-15T08:00:00Z",
            latitude=18.52,
            longitude=None,
        )


def test_telemetry_numeric_range_validation() -> None:
    with pytest.raises(ValidationError):
        Telemetry(
            telemetry_id="TEL-BAD-BAT",
            timestamp="2026-12-15T08:00:00Z",
            battery_pct=120.0,
        )
    with pytest.raises(ValidationError):
        Telemetry(
            telemetry_id="TEL-BAD-HDG",
            timestamp="2026-12-15T08:00:00Z",
            heading_deg=360.0,
        )
    with pytest.raises(ValidationError):
        Telemetry(
            telemetry_id="TEL-NEG-ALT",
            timestamp="2026-12-15T08:00:00Z",
            altitude_m=-5.0,
        )


def test_observation_event_and_alert_contracts() -> None:
    obs = Observation(
        observation_id="OBS-FRM-0001",
        frame_id="FRM-0001",
        timestamp="2026-12-15T08:00:00Z",
        zone=ZoneId.WAREHOUSE,
        activity="loading",
        telemetry_status=TelemetryStatus.MISSING,
        detector_confidence=0.82,
    )
    assert obs.detector_confidence == 0.82

    start = datetime(2026, 12, 15, 8, 0, tzinfo=timezone.utc)
    event = Event(
        event_id="EVT-0001",
        start_timestamp=start,
        end_timestamp=start + timedelta(minutes=5),
        zone=ZoneId.RESTRICTED_GATE,
        summary="Schema validation test event.",
        source_frame_ids=["FRM-0001"],
    )
    assert event.end_timestamp > event.start_timestamp

    with pytest.raises(ValidationError, match="end_timestamp"):
        Event(
            event_id="EVT-BAD",
            start_timestamp=start,
            end_timestamp=start - timedelta(seconds=1),
            zone=ZoneId.RESTRICTED_GATE,
            summary="Invalid window.",
        )

    alert = Alert(
        alert_id="ALT-0001",
        event_id="EVT-0001",
        created_at=start + timedelta(minutes=6),
        zone=ZoneId.RESTRICTED_GATE,
        severity=AlertSeverity.MEDIUM,
        title="Schema validation test alert",
        rationale="Placeholder alert contract test.",
        evidence_frame_ids=["FRM-0001"],
    )
    assert alert.severity == AlertSeverity.MEDIUM
