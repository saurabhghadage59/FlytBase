"""Step 1-3 upgrade tests: end-to-end real upload, observations API, WebSocket live feed,
and operator escalation persistence.
"""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from sentinel.app.api.app import create_app
from sentinel.app.storage import DatabaseManager


def test_real_upload_end_to_end_observations_and_websocket(tmp_path: Path) -> None:
    sample = Path("Video/sentinel_synthetic_drone_surveillance_60fps.mp4")
    assert sample.is_file()

    test_db = tmp_path / "upload_e2e.db"
    app = create_app(db_path=test_db, enable_watcher=False)
    client = TestClient(app)

    with sample.open("rb") as fh:
        up = client.post(
            "/api/videos/upload",
            files={"file": ("sentinel_synthetic_drone_surveillance_60fps.mp4", fh, "video/mp4")},
        )
    assert up.status_code == 200
    upload_name = up.json()["upload_name"]

    try:
        start = client.post(
            "/api/runs/start?dataset=real",
            json={
                "source_kind": "uploaded",
                "source_name": upload_name,
                "zone": "parking",
                "sampling_interval_seconds": 2.0,
                "max_frames": 6,
                "enable_tracking": True,
            },
        )
        assert start.status_code == 200
        run_id = start.json()["run_id"]

        # Stream over WebSocket until completion
        ws_events = []
        with client.websocket_connect(f"/api/ws/runs/{run_id}") as ws:
            for _ in range(120):
                msg = ws.receive_json()
                ws_events.append(msg)
                if msg.get("type") in {"completed", "state", "error"}:
                    break

        frame_msgs = [m for m in ws_events if m.get("type") == "frame"]
        assert len(frame_msgs) == 6
        assert all(m["simulated_telemetry"]["simulated"] is True for m in frame_msgs)

        # Confirm same DB read & write: observations, frames, events, scores all populated
        db = DatabaseManager(test_db)
        assert db.count_rows("video_frames") == 6
        assert db.count_rows("frames") == 6
        assert db.count_rows("observations") >= 6
        assert db.count_rows("telemetry") == 6
        obs_api = client.get(f"/api/observations?dataset=real&run_id={run_id}")
        assert obs_api.status_code == 200
        assert len(obs_api.json()) >= 6
        assert db.count_rows("events") >= 1
        assert db.count_rows("event_scores") >= 1

        obs_resp = client.get(f"/api/observations?dataset=real&run_id={run_id}")
        assert obs_resp.status_code == 200
        obs_list = obs_resp.json()
        assert len(obs_list) >= 6
        assert all(
            o["zone"] in {"main_gate", "parking", "warehouse", "restricted_gate", "perimeter", "control_room_exterior"}
            for o in obs_list
        )
        assert any(o.get("track_id") is not None for o in obs_list)

        det_resp = client.get("/api/detections?dataset=real")
        assert det_resp.status_code == 200
        assert any(d.get("track_id") is not None for d in det_resp.json())

        frames_resp = client.get(f"/api/frames?dataset=real&run_id={run_id}")
        assert frames_resp.status_code == 200
        frames_list = frames_resp.json()
        assert len(frames_list) == 6
        assert frames_list[0]["zone"] in {"main_gate", "parking", "warehouse", "restricted_gate", "perimeter", "control_room_exterior"}
        assert frames_list[0]["telemetry_status"] == "present"
    finally:
        # Clean up uploaded copy created during test
        uploaded_copy = Path("data/videos/uploads") / upload_name
        uploaded_copy.unlink(missing_ok=True)


def test_operator_escalation_persistence_on_synthetic_db(tmp_path: Path) -> None:
    import shutil

    copy_db = tmp_path / "synth_copy.db"
    shutil.copy2("data/sentinel.db", copy_db)
    app = create_app(db_path=copy_db, enable_watcher=False)
    client = TestClient(app)

    alerts = client.get("/api/alerts?dataset=synthetic").json()
    assert alerts
    aid = alerts[0]["alert_id"]

    act = client.post(
        f"/api/alerts/{aid}/action?dataset=synthetic",
        json={"action": "acknowledged", "note": "Verified on camera feed."},
    )
    assert act.status_code == 200
    assert act.json()["status"] == "acknowledged"
    assert len(act.json()["history"]) == 1

    detail = client.get(f"/api/alerts/{aid}?dataset=synthetic").json()
    assert detail["status"] == "acknowledged"
    assert len(detail["operator_actions"]) == 1
