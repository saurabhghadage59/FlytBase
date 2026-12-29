"""Orchestration service for Sentinel Stage 5 real video perception pipeline."""

from __future__ import annotations

import json
import logging
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

from sentinel.app.config import PROJECT_ROOT
from sentinel.app.perception.annotation import FrameAnnotator
from sentinel.app.perception.detection_models import VEHICLE_CLASSES
from sentinel.app.perception.detector import (
    DetectorConfig,
    DetectorProtocol,
    YoloObjectDetector,
)
from sentinel.app.perception.frame_extractor import (
    FrameExtractionConfig,
    FrameExtractor,
)
from sentinel.app.perception.perception_adapter import PerceptionAdapter
from sentinel.app.perception.video_validator import (
    VideoMetadata,
    VideoValidator,
    sanitize_filename,
)
from sentinel.app.schemas import ZoneId
from sentinel.app.storage import DatabaseManager, FrameRepository, ObservationRepository

logger = logging.getLogger("sentinel.perception.processing_service")


class ProcessingResult(BaseModel):
    """Structured result summarizing a single video processing run.

    Note:
        Detection counts reflect **detection instances across sampled frames**,
        NOT unique tracked physical objects.
    """

    processing_id: str
    video_id: str
    status: str  # "completed" | "partial" | "failed"
    started_at: datetime
    completed_at: datetime
    total_extracted_frames: int = 0
    total_processed_frames: int = 0
    total_detection_instances: int = 0
    person_detection_count: int = 0
    vehicle_detection_count: int = 0
    other_detection_count: int = 0
    class_counts: dict[str, int] = Field(default_factory=dict)
    execution_device: str = "cpu"
    model_name: str = ""
    processing_duration_seconds: float = 0.0
    video_metadata: VideoMetadata | None = None
    errors: list[str] = Field(default_factory=list)


class VideoProcessingService:
    """Runs the end-to-end Stage 5 video-to-visual-observation pipeline."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        *,
        data_root: Path | None = None,
        detector: DetectorProtocol | None = None,
        detector_config: DetectorConfig | None = None,
        extraction_config: FrameExtractionConfig | None = None,
    ) -> None:
        self.db_manager = db_manager
        self.data_root = Path(data_root) if data_root else (PROJECT_ROOT / "data")
        self.videos_dir = self.data_root / "videos"
        self.original_frames_dir = self.data_root / "frames" / "original"
        self.annotated_frames_dir = self.data_root / "frames" / "annotated"
        self.validator = VideoValidator()
        self.extraction_config = extraction_config or FrameExtractionConfig()
        self.extractor = FrameExtractor(self.extraction_config)
        self.detector_config = detector_config or DetectorConfig()
        self.detector: DetectorProtocol = detector or YoloObjectDetector(self.detector_config)
        self.annotator = FrameAnnotator()
        self.adapter = PerceptionAdapter()

    def process_video(
        self,
        source_video_path: Path | str,
        *,
        original_filename: str | None = None,
        zone: ZoneId = ZoneId.PERIMETER,
        copy_to_storage: bool = True,
        run_id: str | None = None,
        persist_to_core_tables: bool = True,
    ) -> ProcessingResult:
        """Validate, extract frames, run detection, annotate, and persist results."""
        started_at = datetime.now(timezone.utc)
        t0 = time.perf_counter()
        self.db_manager.initialize()

        errors: list[str] = []
        src = Path(source_video_path)
        safe_orig_name = sanitize_filename(original_filename or src.name)

        # 1. Validate source video before copying/registering
        try:
            meta = self.validator.validate(src, original_filename=safe_orig_name)
        except Exception as exc:
            completed = datetime.now(timezone.utc)
            return ProcessingResult(
                processing_id=run_id or f"RUN-FAILED-{int(started_at.timestamp())}",
                video_id="UNKNOWN",
                status="failed",
                started_at=started_at,
                completed_at=completed,
                processing_duration_seconds=round(time.perf_counter() - t0, 3),
                errors=[str(exc)],
            )

        # 2. Copy into controlled safe path if requested
        if copy_to_storage:
            self.videos_dir.mkdir(parents=True, exist_ok=True)
            ext = Path(safe_orig_name).suffix.lower() or f".{meta.video_format}"
            dest = self.videos_dir / f"{meta.video_id}{ext}"
            if src.resolve() != dest.resolve() and not dest.exists():
                shutil.copy2(src, dest)
            meta.stored_path = str(dest)

        # Deterministic run identity preserves separate model configurations
        cfg_tag = f"{self.detector_config.model_weights}-c{int(self.detector_config.confidence_threshold*100)}-i{self.detector_config.img_size}-s{int(self.extraction_config.sampling_interval_seconds*10)}"
        safe_tag = sanitize_filename(cfg_tag).replace(".", "_")
        processing_id = run_id or f"RUN-{meta.video_id}-{safe_tag}"

        # 3. Extract frames on disk
        run_orig_dir = self.original_frames_dir / processing_id
        run_ann_dir = self.annotated_frames_dir / processing_id
        id_prefix = (
            f"{meta.video_id}-{processing_id[-6:]}"
            if run_id is not None
            else meta.video_id
        )
        extracted = self.extractor.extract(
            meta,
            processing_run_id=processing_id,
            output_dir=run_orig_dir,
            frame_id_prefix=id_prefix,
        )

        # 4. Initialize detector once
        try:
            self.detector.initialize()
        except Exception as exc:
            completed = datetime.now(timezone.utc)
            return ProcessingResult(
                processing_id=processing_id,
                video_id=meta.video_id,
                status="failed",
                started_at=started_at,
                completed_at=completed,
                total_extracted_frames=len(extracted),
                processing_duration_seconds=round(time.perf_counter() - t0, 3),
                video_metadata=meta,
                errors=[str(exc)],
            )

        # 5-9. Run inference, annotate, adapt, and persist inside transaction
        total_processed = 0
        total_dets = 0
        person_count = 0
        vehicle_count = 0
        other_count = 0
        class_counts: dict[str, int] = {}

        with self.db_manager.transaction() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO videos (
                    video_id, original_filename, stored_path, file_size_bytes,
                    duration_seconds, width, height, fps, total_frame_count,
                    video_format, status, uploaded_at, sha256_prefix, limitations_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    meta.video_id,
                    meta.original_filename,
                    meta.stored_path,
                    meta.file_size_bytes,
                    meta.duration_seconds,
                    meta.width,
                    meta.height,
                    meta.fps,
                    meta.total_frame_count,
                    meta.video_format,
                    meta.status,
                    meta.uploaded_at.isoformat(),
                    meta.sha256_prefix,
                    json.dumps(meta.limitations),
                ),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO processing_runs (
                    processing_id, video_id, model_name, confidence_threshold,
                    img_size, sampling_interval_seconds, execution_device,
                    status, started_at, completed_at,
                    total_extracted_frames, total_processed_frames,
                    total_detection_instances, person_detection_count,
                    vehicle_detection_count, other_detection_count,
                    processing_duration_seconds, errors_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    processing_id,
                    meta.video_id,
                    self.detector.model_name,
                    self.detector_config.confidence_threshold,
                    self.detector_config.img_size,
                    self.extraction_config.sampling_interval_seconds,
                    self.detector.active_device,
                    "running",
                    started_at.isoformat(),
                    None,
                    len(extracted),
                    0,
                    0,
                    0,
                    0,
                    0,
                    0.0,
                    "[]",
                ),
            )

            for ef in extracted:
                try:
                    det_res = self.detector.detect(ef.original_image_path, ef.frame_id)
                    ann_filename = f"{ef.frame_id}_annotated.{self.extraction_config.output_format}"
                    ann_path = self.annotator.annotate(
                        ef.original_image_path,
                        det_res.detections,
                        run_ann_dir / ann_filename,
                    )

                    conn.execute(
                        """
                        INSERT OR IGNORE INTO video_frames (
                            frame_id, video_id, processing_run_id,
                            original_frame_index, source_timestamp_ms,
                            timestamp_reliable, width, height,
                            original_path, annotated_path, extracted_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            ef.frame_id,
                            ef.video_id,
                            processing_id,
                            ef.original_frame_index,
                            ef.source_timestamp_ms,
                            1 if ef.timestamp_reliable else 0,
                            ef.width,
                            ef.height,
                            ef.original_image_path,
                            ann_path,
                            ef.extracted_at.isoformat(),
                        ),
                    )

                    for d in det_res.detections:
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO detections (
                                detection_id, frame_id, processing_run_id,
                                class_id, class_name, confidence,
                                x_min, y_min, x_max, y_max,
                                image_width, image_height, track_id
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                            """,
                            (
                                d.detection_id,
                                d.frame_id,
                                processing_id,
                                d.class_id,
                                d.class_name,
                                d.confidence,
                                d.x_min,
                                d.y_min,
                                d.x_max,
                                d.y_max,
                                d.image_width,
                                d.image_height,
                                d.track_id,
                            ),
                        )
                        total_dets += 1
                        class_counts[d.class_name] = class_counts.get(d.class_name, 0) + 1
                        if d.class_name == "person":
                            person_count += 1
                        elif d.class_name in VEHICLE_CLASSES:
                            vehicle_count += 1
                        else:
                            other_count += 1

                    if persist_to_core_tables:
                        frame_obj, obs_list = self.adapter.to_frame_and_observations(
                            ef,
                            det_res.detections,
                            annotated_image_path=ann_path,
                            zone=zone,
                            video_base_time_utc=meta.uploaded_at,
                            model_name=self.detector.model_name,
                            processing_run_id=processing_id,
                        )
                        FrameRepository.insert_if_absent(conn, frame_obj)
                        for obs_obj in obs_list:
                            ObservationRepository.insert_if_absent(conn, obs_obj)

                    total_processed += 1
                except Exception as exc:
                    msg = f"Frame {ef.frame_id} failed: {exc}"
                    logger.exception(msg)
                    errors.append(msg)

            completed_at = datetime.now(timezone.utc)
            duration_s = round(time.perf_counter() - t0, 3)
            if total_processed == len(extracted) and not errors:
                final_status = "completed"
            elif total_processed > 0:
                final_status = "partial"
            else:
                final_status = "failed"

            conn.execute(
                """
                UPDATE processing_runs
                SET status = ?,
                    completed_at = ?,
                    total_processed_frames = ?,
                    total_detection_instances = ?,
                    person_detection_count = ?,
                    vehicle_detection_count = ?,
                    other_detection_count = ?,
                    processing_duration_seconds = ?,
                    errors_json = ?
                WHERE processing_id = ?;
                """,
                (
                    final_status,
                    completed_at.isoformat(),
                    total_processed,
                    total_dets,
                    person_count,
                    vehicle_count,
                    other_count,
                    duration_s,
                    json.dumps(errors),
                    processing_id,
                ),
            )

        logger.info(
            "Video processing %s finished (%s): frames=%d/%d dets=%d device=%s time=%.2fs",
            processing_id,
            final_status,
            total_processed,
            len(extracted),
            total_dets,
            self.detector.active_device,
            duration_s,
        )
        return ProcessingResult(
            processing_id=processing_id,
            video_id=meta.video_id,
            status=final_status,
            started_at=started_at,
            completed_at=completed_at,
            total_extracted_frames=len(extracted),
            total_processed_frames=total_processed,
            total_detection_instances=total_dets,
            person_detection_count=person_count,
            vehicle_detection_count=vehicle_count,
            other_detection_count=other_count,
            class_counts=class_counts,
            execution_device=self.detector.active_device,
            model_name=self.detector.model_name,
            processing_duration_seconds=duration_s,
            video_metadata=meta,
            errors=errors,
        )
