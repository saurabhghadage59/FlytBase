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
