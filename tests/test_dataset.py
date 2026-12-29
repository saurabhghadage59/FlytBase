"""Tests verifying the curated synthetic dataset and ground-truth separation."""

from __future__ import annotations

import json
from datetime import datetime

from sentinel.app.ingestion import DatasetLoader


REQUIRED_SCENARIOS = {
    "normal_property_activity",
    "person_near_restricted_zone",
    "repeated_vehicle_sightings",
    "restricted_hours_activity",
    "person_or_vehicle_departure",
    "missing_telemetry",
    "duplicate_frames",
    "out_of_order_timestamps",
    "incomplete_or_conflicting_observations",
}


def test_dataset_size_and_file_integrity(settings) -> None:
    frames = DatasetLoader.load_json_array(settings.frames_dataset_path)
    telemetry = DatasetLoader.load_json_array(settings.telemetry_dataset_path)
    gt = json.loads(settings.ground_truth_path.read_text(encoding="utf-8"))

    assert 100 <= len(frames) <= 150
    assert len(frames) == gt["summary_counts"]["total_frame_input_records"]
    assert len(telemetry) == gt["summary_counts"]["telemetry_records"]
    assert REQUIRED_SCENARIOS.issubset(set(gt["scenarios"].keys()))


def test_ground_truth_not_mixed_into_runtime_frames(settings) -> None:
    frames = DatasetLoader.load_json_array(settings.frames_dataset_path)
    forbidden_keys = {"scenario_id", "ground_truth", "expected_alert", "expected_sps", "expected_ecs"}
    for frame in frames:
        assert forbidden_keys.isdisjoint(set(frame.keys()))


def test_dataset_contains_duplicates_missing_zero_and_out_of_order(settings) -> None:
    frames = DatasetLoader.load_json_array(settings.frames_dataset_path)
    telemetry = DatasetLoader.load_json_array(settings.telemetry_dataset_path)

    frame_ids = [f["frame_id"] for f in frames]
    assert len(frame_ids) > len(set(frame_ids))

    missing_tel_frames = [f for f in frames if f["telemetry_id"] is None]
    assert len(missing_tel_frames) >= 1

    zero_alt = [t for t in telemetry if t["altitude_m"] == 0.0]
    zero_speed = [t for t in telemetry if t["speed_mps"] == 0.0]
    partial_tel = [t for t in telemetry if t["altitude_m"] is None]
    assert len(zero_alt) >= 1
    assert len(zero_speed) >= 1
    assert len(partial_tel) >= 1

    timestamps = [
        datetime.fromisoformat(f["timestamp"].replace("Z", "+00:00"))
        for f in frames
    ]
    out_of_order_count = sum(
        1 for prev, curr in zip(timestamps, timestamps[1:]) if curr < prev
    )
    assert out_of_order_count >= 1
