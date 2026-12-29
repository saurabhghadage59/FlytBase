"""Tests for FastAPI endpoints, Real VERIFY before/after rescoring, and folder watcher."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from sentinel.app.api.app import create_app
from sentinel.app.api.stage_tracker import StageTracker
from sentinel.app.api.watcher import SampleFolderWatcher
from sentinel.app.config import ZoneId
from sentinel.app.intelligence import ObservationContext
from sentinel.app.schemas import Event, EventStatus, ObjectCategory, ObservationQuality, TelemetryStatus
from sentinel.app.scoring.verify_service import VerifyService
from sentinel.app.storage import DatabaseManager
from tests.test_perception import _create_sample_video
from tests.test_video_integration import _StubPersonDetector


def test_real_verify_resamples_and_stores_before_after(
    temp_db: DatabaseManager, tmp_path: Path
) -> None:
    sample = _create_sample_video(tmp_path / "verify.avi", fps=10.0, num_frames=40)
    t0 = datetime(2026, 12, 15, 1, 0, tzinfo=timezone.utc)
    event = Event(
        event_id="EVT-VRF-1",
        start_timestamp=t0,
        end_timestamp=t0,
        first_seen=t0,
        last_seen=t0,
        zone=ZoneId.RESTRICTED_GATE,
        object_category=ObjectCategory.PERSON,
        summary="Weak evidence person near restricted gate.",
        status=EventStatus.MONITORING,
        observation_count=1,
    )
    with temp_db.transaction() as conn:
        conn.execute(
            "INSERT INTO events (event_id, start_timestamp, end_timestamp, zone, object_category, summary, status, first_seen, last_seen, observation_count) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
            (
                event.event_id,
                t0.isoformat(),
                t0.isoformat(),
                event.zone.value,
                event.object_category.value,
                event.summary,
                event.status.value,
                t0.isoformat(),
                t0.isoformat(),
                1,
            ),
        )
    base_obs = [
        ObservationContext(
            observation_id="OBS-V0",
            frame_id="FRM-V0",
            timestamp=t0,
            zone=ZoneId.RESTRICTED_GATE,
            object_category=ObjectCategory.PERSON,
            activity="standing_near_gate",
            quality=ObservationQuality.INCOMPLETE,
            telemetry_status=TelemetryStatus.MISSING,
        )
    ]

    svc = VerifyService(temp_db, window_pad_ms=1500.0, high_rate_interval_ms=500.0, max_extra_frames=4)
    res = svc.verify_event(
        event,
        base_obs,
        video_path=sample,
        video_id="VID-VRF",
        center_timestamp_ms=1500.0,
        detector=_StubPersonDetector(),
        output_dir=tmp_path / "vrf_frames",
    )
    assert res.extra_frames_sampled >= 1
    assert res.extra_detections_found >= 1
    assert res.before_outcome == "VERIFY"
    assert res.final_outcome in {"ALERT", "LOG", "HUMAN_REVIEW"}
    assert temp_db.count_rows("verify_records") == 1
    assert temp_db.count_rows("alerts") == 0  # VERIFY never counts itself as an alert


def test_stage_tracker_lifecycle() -> None:
    tr = StageTracker()
    tr.start_run("RUN-1", "clip.mp4")
    tr.set_stage("RUN-1", "ingest", "done", "ok")
    tr.set_stage("RUN-1", "detection", "running", "yolo11n")
    tr.finish_run("RUN-1", "completed", result={"ok": True})
    snap = tr.get("RUN-1")
    assert snap is not None
    assert snap["status"] == "completed"
    assert snap["stages"]["ingest"]["status"] == "done"
    assert snap["stages"]["detection"]["status"] == "running"


def test_folder_watcher_detects_new_video_only(tmp_path: Path) -> None:
    existing = tmp_path / "old.mp4"
    existing.write_bytes(b"old")
    seen: list[str] = []
    watcher = SampleFolderWatcher(tmp_path, lambda p: seen.append(p.name), poll_interval_seconds=0.1)
    watcher.start()
    try:
        watcher._scan_once()
        assert seen == []
        new_vid = tmp_path / "new_clip.mp4"
        new_vid.write_bytes(b"new")
        watcher._scan_once()
        assert seen == ["new_clip.mp4"]
    finally:
        watcher.stop()


def test_fastapi_endpoints_on_real_and_synthetic_dbs() -> None:
    app = create_app(enable_watcher=False)
    client = TestClient(app)

    assert client.get("/api/health?dataset=real").status_code == 200
    assert client.get("/api/health?dataset=synthetic").status_code == 200

    samples = client.get("/api/samples")
    assert samples.status_code == 200
    assert any("vidssave.com Intelligence-led drone operation leads to arrest of smash-and-grab suspects 720P.mp4" == s["name"] for s in samples.json())

    ov = client.get("/api/overview?dataset=real")
    assert ov.status_code == 200
    total_ev = ov.json()["kpis"]["total_events"]
    assert total_ev >= 1

    ev_list = client.get("/api/events?dataset=real").json()
    assert len(ev_list) == total_ev
    assert client.get(f"/api/events/{ev_list[0]['event_id']}?dataset=real").status_code == 200

    # Synthetic alerts "Why this alert?" terms check
    synth_alerts = client.get("/api/alerts?dataset=synthetic").json()
    assert len(synth_alerts) == 12
    why = client.get(f"/api/alerts/{synth_alerts[0]['alert_id']}?dataset=synthetic").json()
    assert len(why["sps_terms"]) == 5
    assert len(why["ecs_terms"]) == 4
    assert "thresholds" in why
    assert "recommended_action" in why

    # Search, detections, scores, runs, chat
    assert client.get("/api/detections?dataset=real").status_code == 200
    assert client.get("/api/scores?dataset=real").status_code == 200
    assert client.get("/api/runs?dataset=real").status_code == 200
    assert client.get("/api/search?q=person&dataset=real").status_code == 200
    chat = client.post("/api/chat?dataset=real", json={"question": "Show person detections"})
    assert chat.status_code == 200
    assert chat.json()["cited_frame_ids"]

    # Reject invalid upload format cleanly
    bad_up = client.post(
        "/api/videos/upload",
        files={"file": ("malware.exe", b"MZ123", "application/octet-stream")},
    )
    assert bad_up.status_code == 400
