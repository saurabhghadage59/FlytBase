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


def test_rule_d_requires_nearby_and_overlapping_window_and_not_met_status() -> None:
    # Two running people far apart (not nearby) & disjoint time windows -> NO Rule D alert
    res_disjoint = evaluate_upload_alerts(
        "VID-D1",
        [
            {
                "video_id": "VID-D1", "track_id": "1", "type": "person", "colour": "unclear",
                "activity": "running", "movement": "running", "is_wandering": False,
                "first_seen": "00:00.0", "last_seen": "00:04.0",
                "first_seen_seconds": 0.0, "last_seen_seconds": 4.0,
                "duration": 4.0, "visits": 1, "nearby": [], "nearby_track_ids": [],
                "location": "unknown", "altitude": "unknown", "start_time": "unknown",
                "mean_confidence": 0.8, "majority_class_share": 1.0, "mean_box_height": 64.0,
                "frame_ids": ["F0001"], "best_frame": "F0001",
            },
            {
                "video_id": "VID-D1", "track_id": "2", "type": "person", "colour": "unclear",
                "activity": "running", "movement": "running", "is_wandering": False,
                "first_seen": "00:10.0", "last_seen": "00:14.0",
                "first_seen_seconds": 10.0, "last_seen_seconds": 14.0,
                "duration": 4.0, "visits": 1, "nearby": [], "nearby_track_ids": [],
                "location": "unknown", "altitude": "unknown", "start_time": "unknown",
                "mean_confidence": 0.8, "majority_class_share": 1.0, "mean_box_height": 64.0,
                "frame_ids": ["F0050"], "best_frame": "F0050",
            },
        ],
    )
    assert res_disjoint["alerts"] == []
    eval_by_rule = {e["rule"]: e for e in res_disjoint["decision_report"]["rule_evaluations"]}
    assert eval_by_rule["A"]["status"] == "not checked"
    assert eval_by_rule["A"]["sps"] == "-"
    assert eval_by_rule["A"]["ecs"] == "-"
    assert eval_by_rule["D"]["status"] == "disabled"
    assert "Group running detection disabled: unreliable with a moving drone" in eval_by_rule["D"]["actual_value"]

    from sentinel.app.perception.upload_alerts import load_upload_alert_config
    cfg_d_on = load_upload_alert_config()
    cfg_d_on = {**cfg_d_on, "rules": {**(cfg_d_on.get("rules") or {}), "D_enabled": True}}

    # Two running people nearby & overlapping 00:12.0-00:18.0 -> Rule D alert for that window
    res_group = evaluate_upload_alerts(
        "VID-D2",
        [
            {
                "video_id": "VID-D2", "track_id": "10", "type": "person", "colour": "dark",
                "activity": "running", "movement": "running", "is_wandering": False,
                "first_seen": "00:10.0", "last_seen": "00:18.0",
                "first_seen_seconds": 10.0, "last_seen_seconds": 18.0,
                "duration": 8.0, "visits": 1, "nearby": ["person #11"], "nearby_track_ids": ["11"],
                "location": "parking", "altitude": "20", "start_time": "14:00",
                "mean_confidence": 0.8, "majority_class_share": 1.0, "mean_box_height": 64.0,
                "frame_ids": ["F0010"], "best_frame": "F0010",
            },
            {
                "video_id": "VID-D2", "track_id": "11", "type": "person", "colour": "blue",
                "activity": "running", "movement": "running", "is_wandering": False,
                "first_seen": "00:12.0", "last_seen": "00:20.0",
                "first_seen_seconds": 12.0, "last_seen_seconds": 20.0,
                "duration": 8.0, "visits": 1, "nearby": ["person #10"], "nearby_track_ids": ["10"],
                "location": "parking", "altitude": "20", "start_time": "14:00",
                "mean_confidence": 0.8, "majority_class_share": 1.0, "mean_box_height": 64.0,
                "frame_ids": ["F0012"], "best_frame": "F0012",
            },
        ],
        cfg=cfg_d_on,
    )
    assert len(res_group["alerts"]) == 1
    assert res_group["alerts"][0]["first_seen"] == "00:10.0"
    assert res_group["alerts"][0]["last_seen"] == "00:20.0"


def _mk_runner(tid: str, s: float, e: float, cx: float, cy: float, nearby: list[str]) -> dict:
    return {
        "video_id": "VID-INC", "track_id": tid, "type": "person", "colour": "unclear",
        "activity": "running", "movement": "running", "is_wandering": False,
        "first_seen": f"00:{s:04.1f}", "last_seen": f"00:{e:04.1f}",
        "first_seen_seconds": s, "last_seen_seconds": e,
        "duration": e - s, "visits": 1,
        "nearby": [f"person #{n}" for n in nearby], "nearby_track_ids": nearby,
        "mean_center": [cx, cy],
        "location": "parking", "altitude": "20", "start_time": "14:00",
        "mean_confidence": 0.8, "majority_class_share": 1.0, "mean_box_height": 64.0,
        "frame_ids": ["F0001"], "best_frame": "F0001",
    }


def test_group_running_incidents_id_switch_two_groups_and_long_stop(tmp_path: Path) -> None:
    from sentinel.app.perception.upload_alerts import load_upload_alert_config
    cfg_d_on = load_upload_alert_config()
    cfg_d_on = {**cfg_d_on, "rules": {**(cfg_d_on.get("rules") or {}), "D_enabled": True}}

    # 1. Group of 3 with 1 ID switch (#3 -> #4 at 4.2s) -> 1 alert with peak 3 people (NOT 4)
    res_id_sw = evaluate_upload_alerts(
        "VID-SW",
        [
            _mk_runner("1", 0.0, 8.0, 200.0, 200.0, ["2", "3", "4"]),
            _mk_runner("2", 0.0, 8.0, 220.0, 210.0, ["1", "3", "4"]),
            _mk_runner("3", 0.0, 4.0, 210.0, 220.0, ["1", "2"]),
            _mk_runner("4", 4.2, 8.0, 215.0, 225.0, ["1", "2"]),
        ],
        cfg=cfg_d_on,
    )
    assert len(res_id_sw["alerts"]) == 1
    al = res_id_sw["alerts"][0]
    assert al["peak_people_count"] == 3
    assert "3 people running" in al["reason"]
    assert len(res_id_sw["decision_report"]["sentences"]) == 1

    # Verify 1 search entry per incident
    db_p = tmp_path / "inc_search.db"
    index_video_frames_fts("VID-SW", "RUN-SW", [], [], alerts=res_id_sw["alerts"], db_path=db_p)
    sr = search_video_frames_fts("VID-SW", "incident", db_path=db_p)
    assert len(sr["matches"]) == 1

    # 2. Two groups far apart -> 2 alerts
    res_two_grp = evaluate_upload_alerts(
        "VID-2G",
        [
            _mk_runner("10", 1.0, 6.0, 100.0, 100.0, ["11"]),
            _mk_runner("11", 1.0, 6.0, 120.0, 110.0, ["10"]),
            _mk_runner("20", 2.0, 7.0, 900.0, 500.0, ["21"]),
            _mk_runner("21", 2.0, 7.0, 920.0, 510.0, ["20"]),
        ],
        cfg=cfg_d_on,
    )
    assert len(res_two_grp["alerts"]) == 2

    # 3. Same group running again after a long stop (> 10s gap) -> 2 alerts
    res_re_run = evaluate_upload_alerts(
        "VID-RE",
        [
            _mk_runner("1", 0.0, 4.0, 200.0, 200.0, ["2"]),
            _mk_runner("2", 0.0, 4.0, 210.0, 205.0, ["1"]),
            _mk_runner("3", 15.0, 19.0, 205.0, 202.0, ["4"]),
            _mk_runner("4", 15.0, 19.0, 215.0, 208.0, ["3"]),
        ],
        cfg=cfg_d_on,
    )
    assert len(res_re_run["alerts"]) == 2
