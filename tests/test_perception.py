"""Comprehensive Stage 5 unit & integration tests for real video perception."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from sentinel.app.perception import (
    Detection,
    DetectorInitializationError,
    ExtractedFrame,
    FrameAnnotator,
    FrameDetectionResult,
    FrameExtractionConfig,
    FrameExtractor,
    PerceptionAdapter,
    VideoProcessingService,
    VideoValidationError,
    VideoValidator,
)
from sentinel.app.schemas import ObjectCategory, TelemetryStatus, ZoneId
from sentinel.app.storage import DatabaseManager


def _create_sample_video(path: Path, fps: float = 10.0, num_frames: int = 30, size: tuple[int, int] = (320, 240)) -> Path:
    """Create a tiny valid MP4/AVI video using OpenCV for deterministic testing."""
    import cv2

    w, h = size
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    assert writer.isOpened()
    for i in range(num_frames):
        frame = np.full((h, w, 3), (i * 5 % 255, 60, 120), dtype=np.uint8)
        cv2.rectangle(frame, (40 + i, 50), (120 + i, 180), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return path


class _MockDetector:
    def __init__(self, detections_by_call: list[list[Detection]] | None = None, fail_init: bool = False) -> None:
        self._fail_init = fail_init
        self._calls = 0
        self._detections = detections_by_call

    @property
    def active_device(self) -> str:
        return "cpu"

    @property
    def model_name(self) -> str:
        return "mock-yolo"

    def initialize(self) -> None:
        if self._fail_init:
            raise DetectorInitializationError("Simulated model load failure")

    def detect(self, image_path: Path | str, frame_id: str) -> FrameDetectionResult:
        if self._detections is not None:
            raw = self._detections[self._calls % len(self._detections)]
            dets = [d.model_copy(update={"frame_id": frame_id, "detection_id": f"DET-{frame_id}-{idx+1:03d}"}) for idx, d in enumerate(raw)]
        else:
            dets = [
                Detection(
                    detection_id=f"DET-{frame_id}-001",
                    frame_id=frame_id,
                    class_id=0,
                    class_name="person",
                    confidence=0.88,
                    x_min=40.0,
                    y_min=50.0,
                    x_max=120.0,
                    y_max=180.0,
                    image_width=320,
                    image_height=240,
                ),
                Detection(
                    detection_id=f"DET-{frame_id}-002",
                    frame_id=frame_id,
                    class_id=2,
                    class_name="car",
                    confidence=0.73,
                    x_min=150.0,
                    y_min=80.0,
                    x_max=290.0,
                    y_max=210.0,
                    image_width=320,
                    image_height=240,
                ),
            ]
        self._calls += 1
        return FrameDetectionResult(
            frame_id=frame_id,
            detections=dets,
            inference_device="cpu",
            model_name="mock-yolo",
        )


def test_video_validator_valid_and_invalid_cases(tmp_path: Path) -> None:
    validator = VideoValidator()
    sample = _create_sample_video(tmp_path / "sample.avi")
    meta = validator.validate(sample)
    assert meta.video_id.startswith("VID-")
    assert meta.width == 320
    assert meta.height == 240
    assert meta.file_size_bytes > 0

    with pytest.raises(VideoValidationError, match="does not exist"):
        validator.validate(tmp_path / "missing.avi")

    txt = tmp_path / "not_video.txt"
    txt.write_text("hello", encoding="utf-8")
    with pytest.raises(VideoValidationError, match="Unsupported"):
        validator.validate(txt)

    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with pytest.raises(VideoValidationError, match="empty"):
        validator.validate(empty)

    corrupt = tmp_path / "corrupt.avi"
    corrupt.write_bytes(b"NOT_A_REAL_VIDEO_STREAM_1234567890")
    with pytest.raises(VideoValidationError):
        validator.validate(corrupt)


def test_frame_extractor_sampling_dimensions_and_unique_ids(tmp_path: Path) -> None:
    sample = _create_sample_video(tmp_path / "extract.avi", fps=10.0, num_frames=30)
    meta = VideoValidator().validate(sample)
    extractor = FrameExtractor(FrameExtractionConfig(sampling_interval_seconds=1.0, max_frames=10))
    frames = extractor.extract(meta, processing_run_id="RUN-TEST", output_dir=tmp_path / "orig")

    assert 2 <= len(frames) <= 4
    ids = [f.frame_id for f in frames]
    assert len(ids) == len(set(ids))
    for f in frames:
        assert Path(f.original_image_path).is_file()
        assert f.width == 320
        assert f.height == 240
        assert f.source_timestamp_ms is not None


def test_detection_validation_rejects_bad_confidence_and_bbox() -> None:
    with pytest.raises(ValidationError):
        Detection(
            detection_id="DET-1",
            frame_id="FRM-1",
            class_id=0,
            class_name="person",
            confidence=1.5,
            x_min=10,
            y_min=10,
            x_max=50,
            y_max=50,
            image_width=100,
            image_height=100,
        )
    with pytest.raises(ValidationError, match="x_max"):
        Detection(
            detection_id="DET-2",
            frame_id="FRM-1",
            class_id=0,
            class_name="person",
            confidence=0.5,
            x_min=60,
            y_min=10,
            x_max=50,
            y_max=50,
            image_width=100,
            image_height=100,
        )
    with pytest.raises(ValidationError, match="exceeds image_width"):
        Detection(
            detection_id="DET-3",
            frame_id="FRM-1",
            class_id=0,
            class_name="person",
            confidence=0.5,
            x_min=10,
            y_min=10,
            x_max=150,
            y_max=50,
            image_width=100,
            image_height=100,
        )


def test_annotator_preserves_original_and_rejects_overwrite(tmp_path: Path) -> None:
    sample = _create_sample_video(tmp_path / "ann.avi", fps=10.0, num_frames=5)
    meta = VideoValidator().validate(sample)
    ef = FrameExtractor(FrameExtractionConfig(max_frames=1)).extract(
        meta, processing_run_id="RUN-ANN", output_dir=tmp_path / "orig"
    )[0]
    orig_bytes = Path(ef.original_image_path).read_bytes()
    annotator = FrameAnnotator()

    with pytest.raises(ValueError, match="never overwrite"):
        annotator.annotate(ef.original_image_path, [], ef.original_image_path)

    det = Detection(
        detection_id="DET-1",
        frame_id=ef.frame_id,
        class_id=0,
        class_name="person",
        confidence=0.91,
        x_min=20,
        y_min=20,
        x_max=100,
        y_max=120,
        image_width=ef.width,
        image_height=ef.height,
    )
    out = annotator.annotate(ef.original_image_path, [det], tmp_path / "ann" / "out.jpg")
    assert Path(out).is_file()
    assert Path(ef.original_image_path).read_bytes() == orig_bytes


def test_perception_adapter_maps_multi_and_empty_detections(tmp_path: Path) -> None:
    ef = ExtractedFrame(
        video_id="VID-ABC123",
        frame_id="VID-ABC123-F00001",
        processing_run_id="RUN-1",
        original_frame_index=0,
        source_timestamp_ms=1000.0,
        timestamp_reliable=True,
        width=320,
        height=240,
        original_image_path=str(tmp_path / "f1.jpg"),
        extracted_at=datetime(2026, 12, 28, 10, 0, tzinfo=timezone.utc),
    )
    det_person = Detection(
        detection_id="DET-1",
        frame_id=ef.frame_id,
        class_id=0,
        class_name="person",
        confidence=0.92,
        x_min=10,
        y_min=10,
        x_max=80,
        y_max=120,
        image_width=320,
        image_height=240,
    )
    adapter = PerceptionAdapter()
    frame, obs = adapter.to_frame_and_observation(ef, [det_person], zone=ZoneId.MAIN_GATE)
    assert frame.object_category == ObjectCategory.PERSON
    assert obs.detector_confidence == 0.92
    assert obs.telemetry_status == TelemetryStatus.MISSING
    assert obs.metadata["video_id"] == "VID-ABC123"
    assert obs.metadata["detection_count"] == 1
    assert obs.metadata["identity_claim"] == "none"

    empty_frame, empty_obs = adapter.to_frame_and_observation(ef, [], zone=ZoneId.MAIN_GATE)
    assert empty_frame.object_category is None
    assert empty_frame.activity == "scene_clear"
    assert empty_obs.detector_confidence is None


def test_processing_service_end_to_end_idempotency_and_init_failure(
    temp_db: DatabaseManager, tmp_path: Path
) -> None:
    sample = _create_sample_video(tmp_path / "pipeline.avi", fps=10.0, num_frames=25)
    service = VideoProcessingService(
        temp_db,
        data_root=tmp_path / "data",
        detector=_MockDetector(),
        extraction_config=FrameExtractionConfig(sampling_interval_seconds=1.0, max_frames=10),
    )
    res1 = service.process_video(sample, zone=ZoneId.PERIMETER)
    res2 = service.process_video(sample, zone=ZoneId.PERIMETER)

    assert res1.status == "completed"
    assert res1.total_processed_frames >= 2
    assert res1.person_detection_count == res1.total_processed_frames
    assert res1.vehicle_detection_count == res1.total_processed_frames
    assert temp_db.count_rows("videos") == 1
    assert temp_db.count_rows("video_frames") == res1.total_processed_frames
    assert temp_db.count_rows("detections") == res1.total_detection_instances
    assert temp_db.count_rows("frames") == res1.total_processed_frames
    assert temp_db.count_rows("observations") == res1.total_detection_instances

    # Repeated run with same video & config does not duplicate rows
    assert res2.status == "completed"
    assert temp_db.count_rows("video_frames") == res1.total_processed_frames
    assert temp_db.count_rows("detections") == res1.total_detection_instances

    # Failed detector initialization is handled gracefully
    failing = VideoProcessingService(
        temp_db,
        data_root=tmp_path / "data",
        detector=_MockDetector(fail_init=True),
    )
    fail_res = failing.process_video(sample)
    assert fail_res.status == "failed"
    assert fail_res.errors
