"""Frame data contract suitable for synthetic data and future video input."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from sentinel.app.schemas.common import (
    ObjectCategory,
    SafeIdentifier,
    SourceType,
    TimezoneAwareDatetime,
    ZoneId,
)


class Frame(BaseModel):
    """Represents a single video-frame observation input before correlation.

    Descriptions are intentionally factual and avoid asserting personal
    identity or unverified visual characteristics.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    frame_id: SafeIdentifier = Field(
        ..., description="Unique identifier for the frame record."
    )
    timestamp: TimezoneAwareDatetime = Field(
        ..., description="Timezone-aware UTC timestamp of frame capture."
    )
    description: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Factual textual description of what appears in the frame.",
    )
    object_category: ObjectCategory | None = Field(
        default=None,
        description="Observed object category when present; None if no object or unknown.",
    )
    activity: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Brief description of the observed activity or scene state.",
    )
    zone: ZoneId = Field(
        ..., description="Authoritative site zone identifier for this frame."
    )
    telemetry_id: SafeIdentifier | None = Field(
        default=None,
        description="Optional reference to a Telemetry record. None means missing telemetry.",
    )
    source_type: SourceType = Field(
        default=SourceType.SYNTHETIC,
        description="Origin modality (synthetic, video_frame, or live_stream).",
    )
    source_ref: str | None = Field(
        default=None,
        max_length=500,
        description="Optional source pointer (e.g., video filename or stream ID).",
    )
    camera_id: SafeIdentifier | None = Field(
        default=None,
        description="Optional camera or sensor identifier.",
    )
    drone_id: SafeIdentifier | None = Field(
        default=None,
        description="Optional drone platform identifier.",
    )
    sequence_index: int | None = Field(
        default=None,
        ge=0,
        description="Optional non-negative frame index within a clip or sortie.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional non-identity metadata (e.g., lighting, visibility).",
    )
