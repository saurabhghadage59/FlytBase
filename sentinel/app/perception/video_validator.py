"""Video file validation and safe metadata extraction for Sentinel Stage 5."""

from __future__ import annotations

import hashlib
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

logger = logging.getLogger("sentinel.perception.video_validator")

SUPPORTED_VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v", ".webm"}
)
SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class VideoValidationError(ValueError):
    """Raised when a video file fails existence, format, or readability checks."""


class VideoMetadata(BaseModel):
    """Validated metadata for an ingested real video file."""

    video_id: str
    original_filename: str
    stored_path: str
    file_size_bytes: int = Field(..., gt=0)
    duration_seconds: float | None = Field(default=None, ge=0.0)
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    fps: float | None = Field(default=None, ge=0.0)
    total_frame_count: int | None = Field(default=None, ge=0)
    video_format: str
    status: str = "validated"
    uploaded_at: datetime
    sha256_prefix: str
    limitations: list[str] = Field(default_factory=list)


def sanitize_filename(filename: str) -> str:
    """Strip unsafe path components and characters from an uploaded filename."""
    base = Path(filename).name
    cleaned = SAFE_FILENAME_RE.sub("_", base).strip("._")
    return cleaned or "video.mp4"


def compute_sha256_prefix(file_path: Path, length: int = 12) -> str:
    """Compute a deterministic SHA-256 hex prefix by streaming file chunks."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()[:length]


class VideoValidator:
    """Validates video files by checking existence, extension, and OpenCV decoding."""

    def __init__(
        self,
        supported_extensions: frozenset[str] = SUPPORTED_VIDEO_EXTENSIONS,
    ) -> None:
        self.supported_extensions = supported_extensions

    def validate(
        self,
        video_path: Path | str,
        *,
        original_filename: str | None = None,
        video_id: str | None = None,
    ) -> VideoMetadata:
        """Validate a video file and extract reliable metadata via OpenCV.

        Does not trust file extensions alone: opens the container with
        ``cv2.VideoCapture`` and verifies at least one frame can be decoded.
        """
        path = Path(video_path)
        if not path.exists() or not path.is_file():
            raise VideoValidationError(f"Video file does not exist: {path.name}")

        size_bytes = path.stat().st_size
        if size_bytes <= 0:
            raise VideoValidationError(f"Video file is empty: {path.name}")

        ext = path.suffix.lower()
        if ext not in self.supported_extensions:
            raise VideoValidationError(
                f"Unsupported video format '{ext or 'none'}'. "
                f"Allowed: {sorted(self.supported_extensions)}."
            )

        try:
            import cv2  # Local import so pure schema tests stay fast
        except ImportError as exc:
            raise VideoValidationError(
                "OpenCV (cv2) is not installed; install opencv-python-headless."
            ) from exc

        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise VideoValidationError(
                    f"OpenCV could not open video stream: {path.name}"
                )

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

            ok, first_frame = cap.read()
            if not ok or first_frame is None:
                raise VideoValidationError(
                    f"Video stream appears corrupted or unreadable (failed first frame decode): {path.name}"
                )

            if width <= 0 or height <= 0:
                height, width = first_frame.shape[:2]
            if width <= 0 or height <= 0:
                raise VideoValidationError(
                    f"Invalid frame dimensions ({width}x{height}) in {path.name}"
                )
        finally:
            cap.release()

        limitations: list[str] = []
        fps: float | None = round(raw_fps, 4) if raw_fps > 0.0 else None
        if fps is None:
            limitations.append("Source FPS metadata unavailable or zero.")

        total_frames: int | None = raw_frames if raw_frames > 0 else None
        if total_frames is None:
            limitations.append("Source total frame count unavailable.")

        duration_s: float | None = None
        if fps is not None and total_frames is not None and fps > 0:
            duration_s = round(total_frames / fps, 3)
        else:
            limitations.append("Duration could not be computed reliably from header metadata.")

        sha_prefix = compute_sha256_prefix(path)
        assigned_id = video_id or f"VID-{sha_prefix.upper()}"
        safe_name = sanitize_filename(original_filename or path.name)

        meta = VideoMetadata(
            video_id=assigned_id,
            original_filename=safe_name,
            stored_path=str(path),
            file_size_bytes=size_bytes,
            duration_seconds=duration_s,
            width=width,
            height=height,
            fps=fps,
            total_frame_count=total_frames,
            video_format=ext.lstrip("."),
            status="validated",
            uploaded_at=datetime.now(timezone.utc),
            sha256_prefix=sha_prefix,
            limitations=limitations,
        )
        logger.info(
            "Validated video %s (%dx%d, fps=%s, frames=%s, duration=%ss)",
            meta.video_id,
            meta.width,
            meta.height,
            meta.fps,
            meta.total_frame_count,
            meta.duration_seconds,
        )
        return meta
