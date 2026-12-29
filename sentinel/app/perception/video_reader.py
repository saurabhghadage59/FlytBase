"""Incremental OpenCV video reader with deterministic resource cleanup."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sentinel.app.perception.video_validator import VideoValidationError

logger = logging.getLogger("sentinel.perception.video_reader")


@dataclass(frozen=True)
class RawVideoFrame:
    """Single decoded frame yielded incrementally from a video file."""

    frame_index: int
    source_timestamp_ms: float | None
    timestamp_reliable: bool
    image: Any  # numpy.ndarray (BGR)


class VideoReader:
    """Context-managed incremental reader that never loads full videos into RAM."""

    def __init__(self, video_path: Path | str) -> None:
        self.video_path = Path(video_path)
        self._cap: Any = None
        self.fps: float | None = None

    def __enter__(self) -> VideoReader:
        import cv2

        if not self.video_path.is_file():
            raise VideoValidationError(f"Video not found: {self.video_path.name}")
        self._cap = cv2.VideoCapture(str(self.video_path))
        if not self._cap.isOpened():
            self._cap.release()
            self._cap = None
            raise VideoValidationError(f"Unable to open video: {self.video_path.name}")
        raw_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = raw_fps if raw_fps > 0.0 else None
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Release underlying OpenCV capture resources."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def iter_frames(self, *, max_decode_errors: int = 10) -> Iterator[RawVideoFrame]:
        """Yield frames sequentially, gracefully tolerating isolated decode errors."""
        import cv2

        if self._cap is None:
            raise RuntimeError("VideoReader must be used as a context manager.")

        idx = 0
        consecutive_errors = 0
        while True:
            ok, image = self._cap.read()
            if not ok or image is None:
                # End-of-stream check: stop cleanly when EOF reached or repeated errors occur
                consecutive_errors += 1
                if consecutive_errors >= 1 and idx > 0:
                    pos = self._cap.get(cv2.CAP_PROP_POS_FRAMES)
                    total = self._cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    if total > 0 and pos >= total:
                        break
                if consecutive_errors >= max_decode_errors:
                    if idx == 0:
                        raise VideoValidationError(
                            f"Failed to decode any frames from {self.video_path.name}"
                        )
                    logger.warning(
                        "Stopping read of %s after %d consecutive decode errors at index %d.",
                        self.video_path.name,
                        consecutive_errors,
                        idx,
                    )
                    break
                idx += 1
                continue

            consecutive_errors = 0
            pos_msec = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            if pos_msec > 0.0 or idx == 0:
                ts_ms: float | None = round(pos_msec, 3)
                reliable = True
            elif self.fps and self.fps > 0.0:
                ts_ms = round((idx / self.fps) * 1000.0, 3)
                reliable = False
            else:
                ts_ms = None
                reliable = False

            yield RawVideoFrame(
                frame_index=idx,
                source_timestamp_ms=ts_ms,
                timestamp_reliable=reliable,
                image=image,
            )
            idx += 1
