"""Tests for per-video isolation (video_id), NMS (IoU 0.5), <1s filter, broken-track merging, alert dedup, and Gemini caching."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from sentinel.app.api.app import create_app
from sentinel.app.perception.context_log import describe_track_crops_vlm
from sentinel.app.perception.visdrone_upload import (
    _TrackAccumulator,
    _deduplicate_key_moment_alerts,
    merge_broken_tracks,
    merge_duplicate_boxes,
)


def test_same_frame_nms_iou_050_merges_same_class_only() -> None:
    boxes = [
        [10.0, 10.0, 110.0, 110.0],
        [14.0, 14.0, 112.0, 112.0],  # high IoU (>0.5) same class -> merge
        [14.0, 14.0, 112.0, 112.0],  # different class -> keep
    ]
    merged = merge_duplicate_boxes(boxes, [0.9, 0.7, 0.8], [0, 0, 2], iou_threshold=0.50)
    assert len(merged) == 2


def test_broken_track_merging_rules() -> None:
    t1 = _TrackAccumulator(
        track_key="1",
        first_sec=0.0,
        last_sec=2.0,
        first_frame_id="F0001",
        last_frame_id="F0010",
        frame_ids=["F0001", "F0010"],
        seen_secs=[0.0, 2.0],
        positions=[(0.0, 100.0, 100.0), (2.0, 110.0, 100.0)],
        confs=[0.8, 0.8],
    )
    t1.class_votes["person"] = 2

    # Valid broken track: same class, gap=1.0s (<2s), dist=10px (<=120px), disjoint frames
    t2 = _TrackAccumulator(
        track_key="2",
        first_sec=3.0,
        last_sec=4.5,
        first_frame_id="F0015",
        last_frame_id="F0022",
        frame_ids=["F0015", "F0022"],
        seen_secs=[3.0, 4.5],
        positions=[(3.0, 120.0, 100.0), (4.5, 130.0, 100.0)],
        confs=[0.7, 0.7],
    )
    t2.class_votes["person"] = 2

    # Overlapping frame F0010 -> must NOT merge
    t3 = _TrackAccumulator(
        track_key="3",
        first_sec=2.5,
        last_sec=4.0,
        first_frame_id="F0010",
        last_frame_id="F0020",
        frame_ids=["F0010", "F0020"],
        seen_secs=[2.5, 4.0],
        positions=[(2.5, 112.0, 100.0), (4.0, 115.0, 100.0)],
        confs=[0.7, 0.7],
    )
    t3.class_votes["person"] = 2

    merged, logs = merge_broken_tracks(
        {"1": t1, "2": t2, "3": t3}, max_gap_seconds=2.0, max_distance_px=120.0
    )
    assert "1" in merged and "2" not in merged and "3" in merged
    assert len(logs) == 1
    assert logs[0]["from_track_id"] == "2" and logs[0]["to_track_id"] == "1"


def test_alert_dedup_and_gemini_cache(tmp_path: Path) -> None:
    deduped = _deduplicate_key_moment_alerts(
        "VID-ABC",
        [
            {"rule": "person_night_activity", "track_ids": ["1"], "frames": ["F0001", "F0002"], "needs_review": False, "status": "confirmed"},
            {"rule": "person_night_activity", "track_ids": ["1"], "frames": ["F0002", "F0003"], "needs_review": True, "status": "needs review"},
        ],
    )
    assert len(deduped) == 1
    assert deduped[0]["video_id"] == "VID-ABC"
    assert deduped[0]["frames"] == ["F0001", "F0002", "F0003"]
    assert deduped[0]["needs_review"] is True

    crop = np.zeros((40, 40, 3), dtype=np.uint8)
    cache_file = tmp_path / "vlm_cache.json"
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": '{"colour": "white", "activity": "standing", "description": "Person standing."}'}}]
    }
    with patch("sentinel.app.perception.context_log.requests.post", return_value=mock_resp) as mpost, \
         patch.dict("os.environ", {"SENTINEL_VLM_API_KEY": "test-key"}):
        r1 = describe_track_crops_vlm("1", "person", [crop], video_id="VID-1", movement_activity="stationary", cache_path=cache_file)
        r2 = describe_track_crops_vlm("1", "person", [crop], video_id="VID-1", movement_activity="stationary", cache_path=cache_file)
        r3 = describe_track_crops_vlm("1", "person", [crop], video_id="VID-1", movement_activity="running", cache_path=cache_file)
    assert r1["api_called"] is True and r1["cache_hit"] is False
    assert r2["api_called"] is False and r2["cache_hit"] is True
    assert r3["api_called"] is True
    assert mpost.call_count == 2


def test_two_videos_never_share_data_and_rerun_replaces(tmp_path: Path) -> None:
    src = Path(
        "Video/vidssave.com Intelligence-led drone operation leads to arrest of smash-and-grab suspects 720P.mp4"
    )
    cap = cv2.VideoCapture(str(src))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    v1 = tmp_path / "v1.mp4"
    wr1 = cv2.VideoWriter(str(v1), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for _ in range(int(fps * 2)):
        ok, fr = cap.read()
        if not ok:
            break
        wr1.write(fr)
    wr1.release()

    v2 = tmp_path / "v2.mp4"
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(fps * 35))
    wr2 = cv2.VideoWriter(str(v2), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for _ in range(int(fps * 2)):
        ok, fr = cap.read()
        if not ok:
            break
        wr2.write(fr)
    wr2.release()
    cap.release()

    app = create_app(db_path=tmp_path / "iso.db", enable_watcher=False)
    client = TestClient(app)

    with v1.open("rb") as fh1:
        res1 = client.post("/api/upload-analyze?run_vlm=false", files={"file": ("v1.mp4", fh1, "video/mp4")}).json()
    with v1.open("rb") as fh1b:
        res1_rerun = client.post("/api/upload-analyze?run_vlm=false", files={"file": ("v1.mp4", fh1b, "video/mp4")}).json()
    with v2.open("rb") as fh2:
        res2 = client.post("/api/upload-analyze?run_vlm=false", files={"file": ("v2.mp4", fh2, "video/mp4")}).json()

    assert res1["video_id"] == res1_rerun["video_id"]
    assert res1["video_id"] != res2["video_id"]
    assert client.get(f"/api/upload-runs/{res1['run_id']}").status_code == 404  # replaced by rerun!
    assert client.get(f"/api/upload-runs/{res1_rerun['run_id']}").status_code == 200
    assert all(r["video_id"] == res1_rerun["video_id"] for r in res1_rerun["activity_log"])
    assert all(r["video_id"] == res2["video_id"] for r in res2["activity_log"])
