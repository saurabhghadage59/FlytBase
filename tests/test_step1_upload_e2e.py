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
    sample = Path("Video/vidssave.com Intelligence-led drone operation leads to arrest of smash-and-grab suspects 720P.mp4")
    assert sample.is_file()

    test_db = tmp_path / "upload_e2e.db"
    app = create_app(db_path=test_db, enable_watcher=False)
    client = TestClient(app)

    with sample.open("rb") as fh:
        up = client.post(
            "/api/videos/upload",
            files={"file": ("vidssave.com Intelligence-led drone operation leads to arrest of smash-and-grab suspects 720P.mp4", fh, "video/mp4")},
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


def test_live_camera_ws_backpressure_and_alert_evidence(tmp_path: Path) -> None:
    import base64
    import shutil
    import cv2

    sample = Path("data/samples/vidssave.com Intelligence-led drone operation leads to arrest of smash-and-grab suspects 720P.mp4")
    assert sample.is_file()

    cap = cv2.VideoCapture(str(sample))
    jpegs: list[str] = []
    for idx in range(5):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx * 30)
        ok, frame = cap.read()
        assert ok
        ok_enc, buf = cv2.imencode(".jpg", frame)
        assert ok_enc
        jpegs.append("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii"))
    cap.release()

    app = create_app(db_path=tmp_path / "dummy.db", enable_watcher=False)
    client = TestClient(app)
    session_id = ""
    try:
        with client.websocket_connect("/api/ws/live-camera?zone=restricted_gate&simulated_time=00:01") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            session_id = ready["session_id"]

            results = []
            for seq, b64 in enumerate(jpegs, start=1):
                ws.send_json({"type": "frame", "image_b64": b64, "seq": seq})
                res = ws.receive_json()
                while res.get("type") == "vlm_update":
                    res = ws.receive_json()
                assert res["type"] == "camera_result"
                assert res["simulated_telemetry"]["simulated"] is True
                assert res["simulated_time_active"] is True
                results.append(res)

            ws.send_json({"type": "stop"})

        assert any(len(r["detections"]) > 0 for r in results)
        assert any(len(r["observations"]) > 0 for r in results)
        assert any(r["alert_evidence_saved"] for r in results)
        ev_dir = Path("data/frames/camera_evidence") / session_id
        assert ev_dir.is_dir() and any(ev_dir.glob("*_annotated.jpg"))
    finally:
        if session_id:
            shutil.rmtree(Path("data/frames/camera_evidence") / session_id, ignore_errors=True)


def test_non_person_non_vehicle_objects_log_observations_without_alerting(tmp_path: Path) -> None:
    """Other COCO objects (e.g. bottle, chair, cell phone) log observations with 0 alerts."""
    from datetime import datetime, timezone
    from sentinel.app.config import ZoneId
    from sentinel.app.intelligence import EventMemoryService
    from sentinel.app.perception.detection_models import Detection
    from sentinel.app.perception.detector import DetectorConfig
    from sentinel.app.perception.frame_extractor import ExtractedFrame
    from sentinel.app.perception.perception_adapter import PerceptionAdapter
    from sentinel.app.scoring import ScoringAndAlertService
    from sentinel.app.storage import FrameRepository, ObservationRepository

    cfg = DetectorConfig(detect_all_coco=True)
    assert cfg.confidence_threshold == 0.35
    assert cfg.img_size == 640

    db = DatabaseManager(tmp_path / "other_obj.db")
    db.initialize()
    t0 = datetime(2026, 12, 15, 0, 1, tzinfo=timezone.utc)
    ef = ExtractedFrame(
        video_id="CAM-TEST",
        frame_id="CAM-TEST-F00001",
        processing_run_id="CAM-TEST",
        original_frame_index=0,
        source_timestamp_ms=0.0,
        timestamp_reliable=True,
        width=640,
        height=480,
        original_image_path="camera://CAM-TEST/F00001",
        extracted_at=t0,
    )
    dets = [
        Detection(
            detection_id="DET-1",
            frame_id=ef.frame_id,
            class_id=39,
            class_name="bottle",
            confidence=0.82,
            x_min=10.0,
            y_min=260.0,
            x_max=60.0,
            y_max=380.0,
            image_width=640,
            image_height=480,
            track_id=11,
        ),
        Detection(
            detection_id="DET-2",
            frame_id=ef.frame_id,
            class_id=67,
            class_name="cell phone",
            confidence=0.79,
            x_min=80.0,
            y_min=260.0,
            x_max=130.0,
            y_max=350.0,
            image_width=640,
            image_height=480,
            track_id=12,
        ),
    ]
    frame_obj, obs_list = PerceptionAdapter().to_frame_and_observations(
        ef, dets, zone=ZoneId.RESTRICTED_GATE, video_base_time_utc=t0
    )
    assert len(obs_list) == 2
    assert {o.metadata["class_name"] for o in obs_list} == {"bottle", "cell phone"}

    with db.transaction() as conn:
        FrameRepository.insert_if_absent(conn, frame_obj)
        for o in obs_list:
            ObservationRepository.insert_if_absent(conn, o)

    EventMemoryService(db).process_uncorrelated()
    res = ScoringAndAlertService(db).run()
    assert db.count_rows("observations") == 2
    assert res.alerts_created == 0
    assert db.count_rows("alerts") == 0
