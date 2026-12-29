"""Tests for centralized configuration and authoritative zone registry."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from sentinel.app.config import (
    OperatingScheduleConfig,
    PROJECT_ROOT,
    ZONE_REGISTRY,
    ZoneId,
    get_zone_config,
)


def test_zone_registry_contains_all_enum_zones() -> None:
    assert set(ZONE_REGISTRY.keys()) == set(ZoneId)
    for zone_id, cfg in ZONE_REGISTRY.items():
        assert cfg.zone_id == zone_id
        assert 0.0 <= cfg.sensitivity <= 1.0
        assert cfg.display_name


def test_restricted_zones_have_highest_sensitivities() -> None:
    restricted = get_zone_config(ZoneId.CONTROL_ROOM_EXTERIOR)
    restricted_gate = get_zone_config(ZoneId.RESTRICTED_GATE)
    parking = get_zone_config(ZoneId.PARKING)
    assert restricted.is_restricted is True
    assert restricted_gate.is_restricted is True
    assert parking.is_restricted is False
    assert restricted.sensitivity > parking.sensitivity
    assert restricted_gate.sensitivity > parking.sensitivity


def test_operating_schedule_restricted_hours_wrap_around() -> None:
    schedule = OperatingScheduleConfig(restricted_start_hour=20, restricted_end_hour=6)
    assert schedule.is_restricted_hour(datetime(2026, 12, 15, 22, 0, tzinfo=timezone.utc)) is True
    assert schedule.is_restricted_hour(datetime(2026, 12, 15, 2, 30, tzinfo=timezone.utc)) is True
    assert schedule.is_restricted_hour(datetime(2026, 12, 15, 6, 0, tzinfo=timezone.utc)) is False
    assert schedule.is_restricted_hour(datetime(2026, 12, 15, 14, 0, tzinfo=timezone.utc)) is False

    # Offset timezone (+05:30): 01:00+05:30 == 19:30 UTC (not restricted)
    ist = timezone(timedelta(hours=5, minutes=30))
    assert schedule.is_restricted_hour(datetime(2026, 12, 15, 1, 0, tzinfo=ist)) is False


def test_operating_schedule_rejects_naive_datetime() -> None:
    schedule = OperatingScheduleConfig()
    with pytest.raises(ValueError, match="timezone-aware"):
        schedule.is_restricted_hour(datetime(2026, 12, 15, 10, 0))


def test_settings_paths_are_portable_and_resolve(settings) -> None:
    assert settings.frames_dataset_path.is_file()
    assert settings.telemetry_dataset_path.is_file()
    assert settings.ground_truth_path.is_file()
    assert str(settings.frames_dataset_path).startswith(str(PROJECT_ROOT))
