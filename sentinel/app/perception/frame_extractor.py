"""Configurable frame extraction saving real image files to disk."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from sentinel.app.perception.video_reader import VideoReader
from sentinel.app.perception.video_validator import VideoMetadata

logger = logging.getLogger("sentinel.perception.frame_extractor")


class FrameExtractionConfig(BaseModel):
    """Configuration controlling video frame sampling and output encoding."""

    sampling_interval_seconds: float = Field(default=1.0, gt=0.0, le=300.0)
    tracking_fps: float = Field(
        default=6.0,
        ge=5.0,
        le=10.0,
        description="ByteTrack inference rate in FPS (5-10 fps) while storing frames at sampling_interval_seconds (1 fps).",
    )
    max_frames: int = Field(default=60, ge=1, le=5000)
    output_format: Literal["jpg", "png"] = "jpg"
    jpeg_quality: int = Field(default=92, ge=30, le=100)
    resize_max_width: int | None = Field(default=None, ge=160, le=3840)


class ExtractedFrame(BaseModel):
    """Metadata record for a single extracted real video frame image."""

    video_id: str
    frame_id: str
    processing_run_id: str
    original_frame_index: int = Field(..., ge=0)
    source_timestamp_ms: float | None = Field(default=None, ge=0.0)
    timestamp_reliable: bool = True
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    original_image_path: str
    extracted_at: datetime


class FrameExtractor:
    """Samples frames from a validated video and stores images on disk."""

    def __init__(self, config: FrameExtractionConfig | None = None) -> None:
        self.config = config or FrameExtractionConfig()

    def extract(
        self,
        video_meta: VideoMetadata,
        *,
        processing_run_id: str,
        output_dir: Path | str,
        frame_id_prefix: str | None = None,
    ) -> list[ExtractedFrame]:
        """Extract sampled frames into ``output_dir`` and return frame metadata."""
        import cv2

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        interval_ms = self.config.sampling_interval_seconds * 1000.0
        step_frames: int | None = None
        if video_meta.fps and video_meta.fps > 0.0:
            step_frames = max(1, int(round(video_meta.fps * self.config.sampling_interval_seconds)))

        extracted: list[ExtractedFrame] = []
        last_sampled_ms: float | None = None

        with VideoReader(video_meta.stored_path) as reader:
            for raw in reader.iter_frames():
                if len(extracted) >= self.config.max_frames:
                    break

                should_take = False
                if raw.frame_index == 0:
                    should_take = True
                elif raw.source_timestamp_ms is not None and raw.timestamp_reliable:
                    if last_sampled_ms is None or (raw.source_timestamp_ms - last_sampled_ms) >= (interval_ms - 1.0):
                        should_take = True
                elif step_frames is not None:
                    if raw.frame_index % step_frames == 0:
                        should_take = True
                else:
                    should_take = True

                if not should_take:
                    continue

                image = raw.image
                if self.config.resize_max_width is not None:
                    h, w = image.shape[:2]
                    if w > self.config.resize_max_width:
                        scale = self.config.resize_max_width / float(w)
                        new_h = max(1, int(round(h * scale)))
                        image = cv2.resize(
                            image, (self.config.resize_max_width, new_h), interpolation=cv2.INTER_AREA
                        )

                height, width = image.shape[:2]
                seq = len(extracted) + 1
                prefix = frame_id_prefix or video_meta.video_id
                frame_id = f"{prefix}-F{seq:05d}"
                filename = f"{frame_id}.{self.config.output_format}"
                target = out_path / filename

                if self.config.output_format == "jpg":
                    params = [int(cv2.IMWRITE_JPEG_QUALITY), self.config.jpeg_quality]
                else:
                    params = [int(cv2.IMWRITE_PNG_COMPRESSION), 3]

                ok = cv2.imwrite(str(target), image, params)
                if not ok:
                    logger.warning("Failed to write extracted frame %s", filename)
                    continue

                last_sampled_ms = raw.source_timestamp_ms
                extracted.append(
                    ExtractedFrame(
                        video_id=video_meta.video_id,
                        frame_id=frame_id,
                        processing_run_id=processing_run_id,
                        original_frame_index=raw.frame_index,
                        source_timestamp_ms=raw.source_timestamp_ms,
                        timestamp_reliable=raw.timestamp_reliable,
                        width=width,
                        height=height,
                        original_image_path=str(target),
                        extracted_at=datetime.now(timezone.utc),
                    )
                )

        logger.info(
            "Extracted %d frame(s) from %s (interval=%.2fs, max=%d)",
            len(extracted),
            video_meta.video_id,
            self.config.sampling_interval_seconds,
            self.config.max_frames,
        )
        return extracted
