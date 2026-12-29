"""Validated Pydantic models for Stage 5 object detection outputs."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


# Initial supported COCO classes for Sentinel Stage 5
SUPPORTED_COCO_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

VEHICLE_CLASSES: frozenset[str] = frozenset(
    {"bicycle", "car", "motorcycle", "bus", "truck"}
)


class Detection(BaseModel):
    """Single validated object detection instance within a video frame.

    Note:
        ``confidence`` is the raw object detector score in ``[0.0, 1.0]``.
        It is NOT a security threat probability or Sentinel's ECS.
    """

    model_config = ConfigDict(extra="forbid")

    detection_id: str = Field(..., min_length=2, max_length=128)
    frame_id: str = Field(..., min_length=2, max_length=128)
    class_id: int = Field(..., ge=0)
    class_name: str = Field(..., min_length=1, max_length=64)
    confidence: float = Field(..., ge=0.0, le=1.0)
    x_min: float = Field(..., ge=0.0)
    y_min: float = Field(..., ge=0.0)
    x_max: float = Field(..., ge=0.0)
    y_max: float = Field(..., ge=0.0)
    image_width: int = Field(..., gt=0)
    image_height: int = Field(..., gt=0)
    track_id: int | None = Field(
        default=None,
        ge=0,
        description="Optional tracker-assigned ID (ByteTrack/Ultralytics) when tracking is enabled.",
    )

    @model_validator(mode="after")
    def validate_bbox(self) -> Detection:
        """Ensure bounding box coordinates are ordered and inside frame bounds."""
        if self.x_max <= self.x_min:
            raise ValueError("x_max must be strictly greater than x_min.")
        if self.y_max <= self.y_min:
            raise ValueError("y_max must be strictly greater than y_min.")
        if self.x_max > float(self.image_width):
            raise ValueError(
                f"x_max ({self.x_max}) exceeds image_width ({self.image_width})."
            )
        if self.y_max > float(self.image_height):
            raise ValueError(
                f"y_max ({self.y_max}) exceeds image_height ({self.image_height})."
            )
        return self


class FrameDetectionResult(BaseModel):
    """Detection outputs produced for a single extracted frame."""

    frame_id: str
    detections: list[Detection] = Field(default_factory=list)
    inference_device: str = "cpu"
    model_name: str = ""
