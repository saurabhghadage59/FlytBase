"""Tests for SQLite FTS5 keyword search and Alert Decision Report."""

from __future__ import annotations

from pathlib import Path

from sentinel.app.perception.frame_search import index_video_frames_fts, search_video_frames_fts
from sentinel.app.perception.upload_alerts import evaluate_upload_alerts


def test_fts5_keyword_search_same_object_synonyms_time_and_nomatch(tmp_path: Path) -> None:
    db = tmp_path / "search.db"
    activity_log = [
        {"track_id": "1", "type": "car", "colour": "white", "activity": "parked", "description": "White car parked"},
        {"track_id": "2", "type": "person", "colour": "dark", "activity": "walking", "description": "Dark person walking"},
        {"track_id": "3", "type": "bike", "colour": "red", "activity": "moving", "description": "Red motorcycle moving"},
        {"track_id": "4", "type": "truck", "colour": "blue", "activity": "moving", "description": "Blue truck"},
    ]
    frame_index = [
        {
            "frame_id": "F0001", "time": "00:05.0", "time_seconds": 5.0, "thumbnail_url": "/t/1.jpg",
            "objects": [
                {"track_id": "1", "type": "car", "colour": "white", "activity": "parked"},
                {"track_id": "2", "type": "person", "colour": "dark", "activity": "walking"},
            ],
        },
        {
            "frame_id": "F0010", "time": "00:15.0", "time_seconds": 15.0, "thumbnail_url": "/t/10.jpg",
            "objects": [
                {"track_id": "3", "type": "bike", "colour": "red", "activity": "moving"},
                {"track_id": "4", "type": "truck", "colour": "blue", "activity": "moving"},
            ],
        },
    ]
    cnt = index_video_frames_fts("VID-S1", "RUN-1", frame_index, activity_log, db_path=db)
    assert cnt == 4

    # Synonym + plural + case-insensitive: "MOTORCYCLES" -> bike
    r_moto = search_video_frames_fts("VID-S1", "MOTORCYCLES", db_path=db)
    assert len(r_moto["matches"]) == 1
    assert r_moto["matches"][0]["frame_id"] == "F0010"

    # Synonym: "man" -> person
    r_man = search_video_frames_fts("VID-S1", "man", db_path=db)
    assert len(r_man["matches"]) == 1
    assert r_man["matches"][0]["frame_id"] == "F0001"

    # Time range + keyword: "truck 00:10-00:30"
    r_truck = search_video_frames_fts("VID-S1", "truck 00:10-00:30", db_path=db)
    assert len(r_truck["matches"]) == 1
    assert r_truck["matches"][0]["frame_id"] == "F0010"

    # All keywords must match SAME object: "white person" must NOT match F0001 (white car + dark person)
    r_cross = search_video_frames_fts("VID-S1", "white person", db_path=db)
    assert r_cross["matches"] == []
    assert "No matching frames" in r_cross["message"]


def test_decision_report_alert_no_alert_and_low_ecs() -> None:
    # 1. Video that raises an alert
    res_alert = evaluate_upload_alerts(
        "VID-AL",
        [
            {
                "video_id": "VID-AL", "track_id": "7", "type": "person", "colour": "dark",
                "activity": "standing", "movement": "stationary", "is_wandering": False,
                "first_seen": "00:00.0", "last_seen": "00:24.0", "duration": 24.0, "visits": 1,
                "nearby": ["car #4"], "location": "parking", "altitude": "25", "start_time": "14:00",
                "mean_confidence": 0.8, "majority_class_share": 1.0, "mean_box_height": 64.0,
                "frame_ids": ["F0001", "F0120"], "best_frame": "F0050", "best_frame_url": "/s/7.jpg",
            }
        ],
    )
    assert len(res_alert["alerts"]) == 1
    rep_al = res_alert["decision_report"]
    assert rep_al["headline"] == "Alert raised"
    assert any("Alert because" in s and "SPS" in s and "ECS" in s for s in rep_al["sentences"])

    # 2. Video that raises NO alert (unknown time/location -> "not checked", never says "safe")
    res_none = evaluate_upload_alerts(
        "VID-NO",
        [
            {
                "video_id": "VID-NO", "track_id": "4", "type": "person", "colour": "blue",
                "activity": "moving", "movement": "moving", "is_wandering": False,
                "first_seen": "00:00.0", "last_seen": "00:08.0", "duration": 8.0, "visits": 1,
                "nearby": ["car #1"], "location": "unknown", "altitude": "unknown", "start_time": "unknown",
                "mean_confidence": 0.8, "majority_class_share": 1.0, "mean_box_height": 64.0,
                "frame_ids": ["F0001"], "best_frame": "F0001",
            }
        ],
    )
    assert res_none["alerts"] == []
    rep_no = res_none["decision_report"]
    assert rep_no["headline"] == "No alert raised"
    joined = " ".join(rep_no["sentences"]).lower()
    assert "not checked" in joined
    assert "8.0 s" in joined
    assert "safe" not in joined

    # 3. Low-ECS (< 0.40) case: rule C qualifies (24s near vehicle), but ECS < 0.40 suppresses alert
    res_low_ecs = evaluate_upload_alerts(
        "VID-LOW",
        [
            {
                "video_id": "VID-LOW", "track_id": "9", "type": "person", "colour": "unclear",
                "activity": "standing", "movement": "stationary", "is_wandering": False,
                "first_seen": "00:00.0", "last_seen": "00:24.0", "duration": 24.0, "visits": 1,
                "nearby": ["car #2"], "location": "unknown", "altitude": "unknown", "start_time": "unknown",
                "mean_confidence": 0.25, "majority_class_share": 0.5, "mean_box_height": 16.0,
                "frame_ids": ["F0001"], "best_frame": "F0001",
            }
        ],
    )
    assert res_low_ecs["alerts"] == []
    assert len(res_low_ecs["weak_evidence_logs"]) == 1
    assert any("weak evidence" in s.lower() for s in res_low_ecs["decision_report"]["sentences"])
