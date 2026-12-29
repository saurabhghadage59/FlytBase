"""Tests for the simple Drone Security Analyst Agent (drone_agent.py & app.py)."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from drone_agent import (
    DEFAULT_FRAMES_PATH,
    answer_question,
    ingest_frame,
    init_db,
    load_simulated_file,
    one_sentence_summary,
    query_frames,
)


def test_truck_logged_correctly(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "t.db")
    ingest_frame(
        conn,
        {"frame_id": "F01", "time": "09:00", "location": "garage", "x": 45, "y": 15, "altitude": 22, "description": "Blue Ford F150 at garage"},
    )
    res = ingest_frame(
        conn,
        {"frame_id": "F02", "time": "12:00", "location": "garage", "x": 46, "y": 16, "altitude": 22, "description": "Blue Ford F150 at garage"},
    )
    assert "Blue Ford F150 spotted at garage, 12:00." in res["log_line"]
    assert "entered twice today" in res["log_line"]
    alerts = conn.execute("SELECT * FROM alerts;").fetchall()
    assert len(alerts) == 0


def test_alert_raised_at_midnight(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "t.db")
    ingest_frame(
        conn,
        {"frame_id": "F19", "time": "00:05", "location": "restricted gate", "x": 15, "y": 80, "altitude": 26, "description": "Person standing at restricted gate"},
    )
    alerts = conn.execute("SELECT * FROM alerts;").fetchall()
    assert len(alerts) == 1
    assert "Nighttime" in alerts[0]["rule_name"]
    assert alerts[0]["recommended_action"]


def test_no_alert_for_normal_daytime_activity(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "t.db")
    ingest_frame(
        conn,
        {"frame_id": "F01", "time": "10:15", "location": "parking lot", "x": 35, "y": 50, "altitude": 24, "description": "Person walking across parking lot"},
    )
    ingest_frame(
        conn,
        {"frame_id": "F02", "time": "12:20", "location": "parking lot", "x": 30, "y": 55, "altitude": 25, "description": "Green SUV parked in parking lot"},
    )
    assert conn.execute("SELECT COUNT(*) FROM alerts;").fetchone()[0] == 0


def test_loitering_and_repeat_vehicle_3x_alerts(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "t.db")
    cnt = load_simulated_file(conn, DEFAULT_FRAMES_PATH)
    assert cnt == 20
    rules = {r["rule_name"] for r in conn.execute("SELECT rule_name FROM alerts;").fetchall()}
    assert "Person loitering at main gate" in rules
    assert "Nighttime person at gate/restricted area" in rules
    assert "Repeat vehicle entry (3+ times)" in rules


def test_query_by_object_and_time_and_followup(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "t.db")
    load_simulated_file(conn, DEFAULT_FRAMES_PATH)

    trucks = query_frames(conn, obj_query="truck")
    assert len(trucks) >= 4
    assert any(t["frame_id"] == "F06" for t in trucks)

    noon = query_frames(conn, start_time="12:00", end_time="13:00")
    assert [r["frame_id"] for r in noon] == ["F06", "F07"]

    summary = one_sentence_summary(conn)
    assert "20 frame(s)" in summary

    ans = answer_question(conn, "What objects were in the video?")
    assert "person" in ans.lower() and "truck" in ans.lower()


def test_streamlit_app_renders_cleanly() -> None:
    at = AppTest.from_file("app.py", default_timeout=15)
    at.run()
    assert not at.exception
