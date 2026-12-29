"""Stage 6 end-to-end tests: real-video perception -> unchanged Sentinel intelligence."""

from __future__ import annotations

from pathlib import Path

from sentinel.app.perception import (
    Detection,
    FrameDetectionResult,
    FrameExtractionConfig,
)
from sentinel.app.perception.integration import (
    VideoIntelligencePipeline,
    build_video_traceability_report,
)
from sentinel.app.schemas import ZoneId
from sentinel.app.storage import DatabaseManager
from tests.test_perception import _create_sample_video


class _StubPersonDetector:
    @property
    def active_device(self) -> str:
        return "cpu"

    @property
    def model_name(self) -> str:
        return "stub-yolo"

    def initialize(self) -> None:
        return None

    def detect(self, image_path: Path | str, frame_id: str) -> FrameDetectionResult:
        return FrameDetectionResult(
            frame_id=frame_id,
            detections=[
                Detection(
                    detection_id=f"DET-{frame_id}-001",
                    frame_id=frame_id,
                    class_id=0,
                    class_name="person",
                    confidence=0.87,
                    x_min=30.0,
                    y_min=40.0,
                    x_max=110.0,
                    y_max=190.0,
                    image_width=320,
                    image_height=240,
                )
            ],
            inference_device="cpu",
            model_name="stub-yolo",
        )


def test_video_to_intelligence_full_chain_and_idempotency(
    temp_db: DatabaseManager, tmp_path: Path
) -> None:
    sample = _create_sample_video(tmp_path / "e2e.avi", fps=10.0, num_frames=25)
    pipeline = VideoIntelligencePipeline(
        temp_db,
        data_root=tmp_path / "data",
        detector=_StubPersonDetector(),
        extraction_config=FrameExtractionConfig(sampling_interval_seconds=1.0, max_frames=5),
    )

    first = pipeline.process_video_end_to_end(sample, zone=ZoneId.PARKING)
    assert first.processing.status == "completed"
    assert first.temporal is not None
    assert first.scoring is not None
    assert first.temporal.observations_considered == first.processing.total_processed_frames
    assert first.scoring.events_scored == temp_db.count_rows("events")
    assert first.scoring.evidence_bundles_saved == temp_db.count_rows("events")

    trace = build_video_traceability_report(temp_db, first.processing.video_id)
    assert len(trace) == first.processing.total_processed_frames
    for item in trace:
        assert item["observation_id"] is not None
        assert item["event_id"] is not None
        assert item["sps"] is not None
        assert item["ecs"] is not None
        assert item["bundle_id"] is not None
        assert item["detection_count"] == 1
        assert Path(item["original_path"]).is_file()
        assert Path(item["annotated_path"]).is_file()

    # Re-running Stage 2/3 on already processed records is idempotent
    second_t, second_s = pipeline.run_intelligence_on_existing_observations()
    assert second_t.observations_considered == 0
    assert second_t.events_created == 0
    assert second_s.alerts_created == 0


class _TrackSequenceDetector:
    """Simulates multi-object ByteTrack sequence: stable ID -> lost ID -> changed ID."""

    def __init__(self) -> None:
        self._call = 0

    @property
    def active_device(self) -> str:
        return "cpu"

    @property
    def model_name(self) -> str:
        return "stub-bytetrack"

    def initialize(self) -> None:
        return None

    def detect(self, image_path: Path | str, frame_id: str) -> FrameDetectionResult:
        self._call += 1
        # Frames 1 & 2: car track_id=7 + person track_id=2 (stable tracking -> dwell time)
        # Frame 3: car track_id=None (lost ID -> uncertain, not new visit)
        # Frame 4: car track_id=99 (changed ID -> uncertain, not new visit)
        if self._call in (1, 2):
            car_tid: int | None = 7
        elif self._call == 3:
            car_tid = None
        else:
            car_tid = 99

        dets = [
            Detection(
                detection_id=f"DET-{frame_id}-001",
                frame_id=frame_id,
                class_id=2,
                class_name="car",
                confidence=0.91,
                x_min=20.0,
                y_min=20.0,
                x_max=140.0,
                y_max=100.0,
                image_width=320,
                image_height=240,
                track_id=car_tid,
            )
        ]
        if self._call in (1, 2):
            dets.append(
                Detection(
                    detection_id=f"DET-{frame_id}-002",
                    frame_id=frame_id,
                    class_id=0,
                    class_name="person",
                    confidence=0.84,
                    x_min=160.0,
                    y_min=30.0,
                    x_max=200.0,
                    y_max=160.0,
                    image_width=320,
                    image_height=240,
                    track_id=2,
                )
            )
        return FrameDetectionResult(
            frame_id=frame_id,
            detections=dets,
            inference_device="cpu",
            model_name="stub-bytetrack",
        )


def test_bytetrack_dwell_time_and_uncertain_lost_changed_id(
    temp_db: DatabaseManager, tmp_path: Path
) -> None:
    sample = _create_sample_video(tmp_path / "track_seq.avi", fps=10.0, num_frames=40)
    pipeline = VideoIntelligencePipeline(
        temp_db,
        data_root=tmp_path / "data",
        detector=_TrackSequenceDetector(),
        extraction_config=FrameExtractionConfig(sampling_interval_seconds=1.0, max_frames=4),
    )
    res = pipeline.process_video_end_to_end(sample, zone=ZoneId.MAIN_GATE)
    assert res.processing.status == "completed"
    # 2 dets on frame 1, 2 dets on frame 2, 1 det on frame 3, 1 det on frame 4 = 6 detections
    assert res.processing.total_detection_instances == 6
    # Adapter preserves ALL 6 detections as observations (no multi-object data loss)
    assert temp_db.count_rows("observations") == 6
    assert temp_db.count_rows("detections") == 6

    import json

    with temp_db.transaction() as conn:
        det_tids = [r["track_id"] for r in conn.execute("SELECT track_id FROM detections ORDER BY detection_id;").fetchall()]
        assert 7 in det_tids and 2 in det_tids and 99 in det_tids and None in det_tids

        events = conn.execute("SELECT * FROM events ORDER BY event_id;").fetchall()
        # car #7 linked (frames 1+2), person #2 linked (frames 1+2), car lost-ID (uncertain_split), car changed-ID (uncertain_split)
        assert len(events) == 4
        confirmed = [json.loads(e["metadata_json"]) for e in events if json.loads(e["metadata_json"]).get("visit_status") == "confirmed_visit"]
        uncertain = [json.loads(e["metadata_json"]) for e in events if json.loads(e["metadata_json"]).get("visit_status") == "uncertain"]
        assert len(confirmed) == 2
        assert len(uncertain) == 2
        assert all(m["dwell_time_seconds"] >= 1.0 for m in confirmed)
        assert all(m["uncertain_track_continuity"] is True for m in uncertain)


def test_polygon_zone_bottom_center_and_majority_class_vote(
    temp_db: DatabaseManager, tmp_path: Path
) -> None:
    from collections import Counter
    from sentinel.app.perception.processing_service import _apply_majority_class_vote
    from sentinel.app.perception.frame_extractor import ExtractedFrame
    from datetime import datetime, timezone

    # 1. Bottom-center polygon assignment via config/zones.yaml
    # main_gate is [0.0..0.50, 0.0..0.55], restricted_gate is [0.0..0.50, 0.55..1.0]
    from sentinel.app.yaml_config import assign_zone_from_bbox_bottom_center, load_zones_from_yaml

    zones = load_zones_from_yaml()
    # Bottom center at (100, 400) in 800x500 -> (0.125, 0.80) => restricted_gate
    z_rest, (bx, by) = assign_zone_from_bbox_bottom_center(
        50.0, 200.0, 150.0, 400.0, 800, 500, zones=zones
    )
    assert z_rest == ZoneId.RESTRICTED_GATE
    assert (bx, by) == (100.0, 400.0)

    # Bottom center at (600, 200) in 800x500 -> (0.75, 0.40) => parking
    z_park, _ = assign_zone_from_bbox_bottom_center(
        550.0, 100.0, 650.0, 200.0, 800, 500, zones=zones
    )
    assert z_park == ZoneId.PARKING

    # 2. Majority vote per track keeps one class per track
    ef = ExtractedFrame(
        video_id="VID-TEST",
        frame_id="VID-TEST-F00001",
        processing_run_id="RUN-TEST",
        original_frame_index=0,
        source_timestamp_ms=0.0,
        timestamp_reliable=True,
        width=800,
        height=500,
        original_image_path=str(tmp_path / "f1.jpg"),
        extracted_at=datetime.now(timezone.utc),
    )
    det_flip = FrameDetectionResult(
        frame_id=ef.frame_id,
        detections=[
            Detection(
                detection_id="DET-1",
                frame_id=ef.frame_id,
                class_id=7,
                class_name="truck",
                confidence=0.60,
                x_min=10.0,
                y_min=10.0,
                x_max=100.0,
                y_max=100.0,
                image_width=800,
                image_height=500,
                track_id=35,
            )
        ],
    )
    votes = {35: Counter({"car": 4, "truck": 1})}
    confs = {35: {"car": 3.4, "truck": 0.6}}
    _apply_majority_class_vote([(ef, det_flip)], votes, confs, {"car": 2, "truck": 7})
    assert det_flip.detections[0].class_name == "car"
    assert det_flip.detections[0].class_id == 2
