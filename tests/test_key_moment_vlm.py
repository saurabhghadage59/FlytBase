"""Tests for 4-frame key-moment VLM JSON validation, movement confirmation, and alert rules."""

from __future__ import annotations

import pytest

from sentinel.app.perception.key_moment_vlm import (
    KeyMomentObservation,
    compute_track_speed_px_s,
    evaluate_key_moment_alerts,
    parse_key_moment_vlm_json,
)


def test_strict_json_validation_and_log_sentence() -> None:
    obs_list = parse_key_moment_vlm_json(
        '{"observations": [{"time": "00:12", "track_ids": [1], "object": "car", "colour": "white", "activity": "parked", "description": "White car parked near curb."}]}'
    )
    assert len(obs_list) == 1
    assert obs_list[0].to_log_sentence() == "White car parked, 00:12"

    # Reject invalid activity
    with pytest.raises(Exception):
        parse_key_moment_vlm_json(
            '{"observations": [{"time": "00:12", "track_ids": ["1"], "object": "car", "colour": "white", "activity": "loitering_suspiciously", "description": "bad"}]}'
        )
    # Reject missing required field
    with pytest.raises(Exception):
        parse_key_moment_vlm_json('{"observations": [{"time": "00:12", "object": "car"}]}')


def test_movement_disagreement_marks_needs_review() -> None:
    obs = [
        KeyMomentObservation(
            time="23:10",
            track_ids=["1", "2"],
            object="person",
            colour="dark",
            activity="running",
            description="Two people marked running by VLM.",
        )
    ]
    # Track speed is ~2 px/s (standing) -> disagrees with "running"
    stats = {
        "1": {"speed_px_s": 2.0, "dwell_seconds": 6.0, "last_center": (100.0, 100.0)},
        "2": {"speed_px_s": 3.0, "dwell_seconds": 6.0, "last_center": (120.0, 105.0)},
    }
    alerts = evaluate_key_moment_alerts(obs, stats, ["F0001", "F0002", "F0003", "F0004"], is_night=True)
    assert len(alerts) == 1
    assert alerts[0]["rule"] == "running_together"
    assert alerts[0]["severity"] == "high"
    assert alerts[0]["needs_review"] is True
    assert alerts[0]["status"] == "needs review"


def test_alert_rules_and_daytime_negatives() -> None:
    # 1. Passing car by day -> NO alert
    passing_car = [
        KeyMomentObservation(
            time="14:10",
            track_ids=["10"],
            object="car",
            colour="blue",
            activity="moving",
            description="Blue car passing by.",
        )
    ]
    car_stats = {"10": {"speed_px_s": 40.0, "dwell_seconds": 4.0, "last_center": (300.0, 200.0)}}
    assert evaluate_key_moment_alerts(passing_car, car_stats, ["F0001"], is_night=False) == []

    # 2. One person walking by day -> NO alert
    day_walker = [
        KeyMomentObservation(
            time="14:15",
            track_ids=["11"],
            object="person",
            colour="red",
            activity="walking",
            description="One person walking during daytime.",
        )
    ]
    walker_stats = {"11": {"speed_px_s": 28.0, "dwell_seconds": 8.0, "last_center": (200.0, 200.0)}}
    assert evaluate_key_moment_alerts(day_walker, walker_stats, ["F0002"], is_night=False) == []

    # 3. Person standing/walking at night -> medium
    night_alerts = evaluate_key_moment_alerts(day_walker, walker_stats, ["F0002"], is_night=True)
    assert len(night_alerts) == 1
    assert night_alerts[0]["severity"] == "medium"
    assert night_alerts[0]["rule"] == "person_night_activity"

    # 4. Person around parked vehicle > 20s -> medium
    parked_obs = [
        KeyMomentObservation(
            time="14:20",
            track_ids=["20"],
            object="person",
            colour="black",
            activity="standing",
            description="Person standing beside white van.",
        ),
        KeyMomentObservation(
            time="14:20",
            track_ids=["21"],
            object="van",
            colour="white",
            activity="parked",
            description="White van parked.",
        ),
    ]
    parked_stats = {
        "20": {"speed_px_s": 3.0, "dwell_seconds": 24.0, "last_center": (410.0, 300.0)},
        "21": {"speed_px_s": 0.0, "dwell_seconds": 30.0, "last_center": (450.0, 310.0)},
    }
    p_alerts = evaluate_key_moment_alerts(parked_obs, parked_stats, ["F0010", "F0011"], is_night=False)
    assert len(p_alerts) == 1
    assert p_alerts[0]["rule"] == "person_around_parked_vehicle"
    assert p_alerts[0]["severity"] == "medium"
    assert p_alerts[0]["frames"] == ["F0010", "F0011"]
    assert compute_track_speed_px_s([(0.0, 0.0, 0.0), (2.0, 30.0, 40.0)]) == pytest.approx(25.0)
