"""Tests for uploaded-video SPS/ECS scoring and Rules A-E (written first)."""

from __future__ import annotations

import pytest

from sentinel.app.perception.upload_alerts import (
    compute_ecs,
    compute_sps,
    evaluate_upload_alerts,
    load_upload_alert_config,
)


def test_case_1_gate_night_30s_confirmed_high() -> None:
    cfg = load_upload_alert_config()
    sps, sps_terms = compute_sps(
        duration_s=30.0,
        location="main gate",
        time_hhmm="23:30",
        visits=1,
        is_running_or_wandering=False,
        cfg=cfg,
    )
    ecs, ecs_terms = compute_ecs(
        mean_conf=0.8,
        majority_class_share=0.9,
        telemetry_share=1.0,
        mean_box_height_px=64.0,
        cfg=cfg,
    )
    assert sps == pytest.approx(0.75, abs=1e-3)
    assert ecs == pytest.approx(0.89, abs=1e-3)

    tracks = [
        {
            "video_id": "VID-1",
            "track_id": "1",
            "type": "person",
            "colour": "dark",
            "activity": "stationary",
            "movement": "stationary",
            "is_wandering": False,
            "speed_px_s": 2.0,
            "first_seen": "00:00.0",
            "last_seen": "00:30.0",
            "duration": 30.0,
            "visits": 1,
            "nearby": [],
            "location": "main gate",
            "altitude": "25",
            "start_time": "23:30",
            "mean_confidence": 0.8,
            "majority_class_share": 0.9,
            "mean_box_height": 64.0,
            "frame_ids": ["F0001", "F0150"],
            "best_frame": "F0050",
            "best_frame_url": "/snap/1",
            "score_history": [
                {"frame_id": "F0001", "time": "00:00.0", "sps": 0.45, "ecs": 0.89},
                {"frame_id": "F0150", "time": "00:30.0", "sps": 0.75, "ecs": 0.89},
            ],
        }
    ]
    res = evaluate_upload_alerts("VID-1", tracks, cfg=cfg)
    alerts = res["alerts"]
    assert len(alerts) >= 1
    top = alerts[0]
    assert top["severity"] == "High"
    assert top["status"] == "confirmed"
    assert top["peak_sps"] == pytest.approx(0.75, abs=1e-3)
    assert top["ecs"] == pytest.approx(0.89, abs=1e-3)
    assert "A" in top["rules_fired"] or "B" in top["rules_fired"]


def test_case_2_person_walks_by_day_other_location_5s_no_alert() -> None:
    cfg = load_upload_alert_config()
    sps, _ = compute_sps(
        duration_s=5.0,
        location="courtyard",
        time_hhmm="14:00",
        visits=1,
        is_running_or_wandering=False,
        cfg=cfg,
    )
    assert sps == pytest.approx(0.14, abs=1e-3)

    tracks = [
        {
            "video_id": "VID-2",
            "track_id": "2",
            "type": "person",
            "colour": "blue",
            "activity": "moving",
            "movement": "moving",
            "is_wandering": False,
            "speed_px_s": 25.0,
            "first_seen": "00:00.0",
            "last_seen": "00:05.0",
            "duration": 5.0,
            "visits": 1,
            "nearby": [],
            "location": "courtyard",
            "altitude": "20",
            "start_time": "14:00",
            "mean_confidence": 0.85,
            "majority_class_share": 1.0,
            "mean_box_height": 64.0,
            "frame_ids": ["F0001", "F0025"],
            "best_frame": "F0010",
            "best_frame_url": "/snap/2",
            "score_history": [{"frame_id": "F0025", "time": "00:05.0", "sps": 0.14, "ecs": 0.94}],
        }
    ]
    res = evaluate_upload_alerts("VID-2", tracks, cfg=cfg)
    assert res["alerts"] == []


def test_case_3_two_run_day_unknown_loc_4s_low_needs_review() -> None:
    cfg = load_upload_alert_config()
    cfg = {**cfg, "rules": {**(cfg.get("rules") or {}), "D_enabled": True}}
    sps, _ = compute_sps(
        duration_s=4.0,
        location="unknown",
        time_hhmm="13:00",
        visits=1,
        is_running_or_wandering=True,
        cfg=cfg,
    )
    ecs, _ = compute_ecs(
        mean_conf=0.5,
        majority_class_share=0.7,
        telemetry_share=0.67,
        mean_box_height_px=32.0,
        cfg=cfg,
    )
    assert sps == pytest.approx(0.18, abs=1e-3)
    assert ecs == pytest.approx(0.594, abs=1e-2)

    tracks = [
        {
            "video_id": "VID-3",
            "track_id": "10",
            "type": "person",
            "colour": "dark",
            "activity": "running (running)",
            "movement": "running",
            "vlm_activity": "running",
            "is_wandering": False,
            "speed_px_s": 70.0,
            "first_seen": "00:00.0",
            "last_seen": "00:04.0",
            "duration": 4.0,
            "visits": 1,
            "nearby": ["person #11"],
            "location": "unknown",
            "altitude": "25",
            "start_time": "13:00",
            "mean_confidence": 0.5,
            "majority_class_share": 0.7,
            "mean_box_height": 32.0,
            "frame_ids": ["F0001", "F0020"],
            "best_frame": "F0010",
            "best_frame_url": "/snap/10",
            "score_history": [{"frame_id": "F0020", "time": "00:04.0", "sps": 0.18, "ecs": 0.594}],
        },
        {
            "video_id": "VID-3",
            "track_id": "11",
            "type": "person",
            "colour": "white",
            "activity": "running (running)",
            "movement": "running",
            "vlm_activity": "running",
            "is_wandering": False,
            "speed_px_s": 68.0,
            "first_seen": "00:00.0",
            "last_seen": "00:04.0",
            "duration": 4.0,
            "visits": 1,
            "nearby": ["person #10"],
            "location": "unknown",
            "altitude": "25",
            "start_time": "13:00",
            "mean_confidence": 0.5,
            "majority_class_share": 0.7,
            "mean_box_height": 32.0,
            "frame_ids": ["F0001", "F0020"],
            "best_frame": "F0012",
            "best_frame_url": "/snap/11",
            "score_history": [{"frame_id": "F0020", "time": "00:04.0", "sps": 0.18, "ecs": 0.594}],
        },
    ]
    res = evaluate_upload_alerts("VID-3", tracks, cfg=cfg)
    assert len(res["alerts"]) == 1
    al = res["alerts"][0]
    assert al["rule"] == "D"
    assert al["severity"] == "Low"
    assert al["status"] == "needs review"
    assert al["needs_review"] is True
    assert al["peak_sps"] == pytest.approx(0.18, abs=1e-3)
    assert al["ecs"] == pytest.approx(0.594, abs=1e-2)
