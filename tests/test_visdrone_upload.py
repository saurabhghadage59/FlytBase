"""Tests for real-only VisDrone YOLO11m + ByteTrack upload pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from sentinel.app.api.app import create_app
from sentinel.app.perception.visdrone_upload import (
    VISDRONE_CLASS_MAP,
    analyze_uploaded_drone_video,
    load_upload_scoring_config,
)


def test_upload_scoring_config_and_class_mapping() -> None:
    cfg = load_upload_scoring_config()
    assert cfg.imgsz == 960
    assert cfg.conf == 0.25
    assert cfg.target_fps == 5.0
    assert cfg.restricted_zone_points == 0
    assert cfg.night_points == 30
    assert cfg.long_stay_points == 20
    assert cfg.repeat_visit_points == 10
    assert cfg.alert_threshold == 50
    assert cfg.person_conf == 0.20

    assert VISDRONE_CLASS_MAP["pedestrian"] == "person"
    assert VISDRONE_CLASS_MAP["people"] == "person"
    assert VISDRONE_CLASS_MAP["motor"] == "bike"
    for kept in ("bicycle", "car", "van", "truck", "bus"):
        assert VISDRONE_CLASS_MAP[kept] == kept
    assert "others" not in VISDRONE_CLASS_MAP


def test_unknown_location_time_and_zero_zone_points_without_polygon(tmp_path: Path) -> None:
    # Build a short blank 10-frame video at 5 FPS (2s)
    vid = tmp_path / "empty_scene.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (320, 240))
    for _ in range(10):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()

    res = analyze_uploaded_drone_video(
        vid,
        "UPL-TEST-EMPTY",
        location="",
        start_time_hhmm="",
        user_polygon=None,
        output_dir=tmp_path / "out",
    )
    assert res["location"] == "unknown"
    assert res["start_time"] == "unknown"
    assert Path(res["annotated_video_path"]).is_file()
    assert res["counts"]["frames_processed"] == 10
    assert res["counts"]["total_detections"] == 0
    assert res["alerts"] == []


def test_two_different_videos_produce_different_real_results(tmp_path: Path) -> None:
    src = Path(
        "Video/vidssave.com Intelligence-led drone operation leads to arrest of smash-and-grab suspects 720P.mp4"
    )
    assert src.is_file()

    # Create two distinct 3-second aerial drone clips from different parts of the footage
    cap = cv2.VideoCapture(str(src))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    vid1 = tmp_path / "drone_clip_a.mp4"
    w1 = cv2.VideoWriter(str(vid1), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for _ in range(int(fps * 3)):
        ok, frame = cap.read()
        if not ok:
            break
        w1.write(frame)
    w1.release()

    vid2 = tmp_path / "drone_clip_b.mp4"
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(fps * 35))
    w2 = cv2.VideoWriter(str(vid2), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for _ in range(int(fps * 3)):
        ok, frame = cap.read()
        if not ok:
            break
        w2.write(frame)
    w2.release()
    cap.release()

    app = create_app(db_path=tmp_path / "api.db", enable_watcher=False)
    client = TestClient(app)

    with vid1.open("rb") as fh1:
        r1 = client.post(
            "/api/upload-analyze?run_vlm=false",
            files={"file": ("drone_clip_a.mp4", fh1, "video/mp4")},
            data={"location": "", "start_time": "23:30", "zone_polygon": "[[0,0],[1,0],[1,1],[0,1]]"},
        )
    assert r1.status_code == 200
    res1 = r1.json()

    with vid2.open("rb") as fh2:
        r2 = client.post(
            "/api/upload-analyze?run_vlm=false",
            files={"file": ("drone_clip_b.mp4", fh2, "video/mp4")},
            data={"location": "", "start_time": "", "zone_polygon": ""},
        )
    assert r2.status_code == 200
    res2 = r2.json()

    assert res1["location"] == "unknown"
    assert res2["location"] == "unknown"
    assert res2["start_time"] == "unknown"
    assert res1["counts"]["total_detections"] >= 1
    assert res2["counts"]["unique_tracks"] >= 1
    assert res1["counts"]["total_detections"] != res2["counts"]["total_detections"]
    assert res1["counts"]["unique_tracks"] != res2["counts"]["unique_tracks"]
    assert len(res1["activity_log"]) == res1["counts"]["unique_tracks"]
    rec0 = res1["activity_log"][0]
    for field in (
        "track_id", "type", "colour", "activity", "description",
        "first_seen", "last_seen", "duration", "visits", "nearby",
        "location", "altitude", "mean_confidence", "best_frame",
    ):
        assert field in rec0
    assert rec0["location"] == "unknown"
    assert rec0["altitude"] == "unknown"
    assert all(t["score_parts"]["restricted_zone"] == 0 for t in res2["tracks"])
    assert all(t["score_parts"]["night"] == 0 for t in res2["tracks"])
