"""Normalized observation contract derived from an ingested frame."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from sentinel.app.schemas.common import (
    ObjectCategory,
    ObservationQuality,
    SafeIdentifier,
    TelemetryStatus,
    TimezoneAwareDatetime,
    ZoneId,
)


class Observation(BaseModel):
    """Structured observation extracted from a validated ``Frame``.

    Note:
        ``detector_confidence`` (when present) represents an optional raw
        upstream detector score, NOT Sentinel's Stage 2 Evidence Confidence
        Score (ECS).
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    observation_id: SafeIdentifier = Field(
        ..., description="Unique identifier for this observation."
    )
    frame_id: SafeIdentifier = Field(
        ..., description="Foreign key reference to the originating Frame."
    )
    timestamp: TimezoneAwareDatetime = Field(
        ..., description="Timezone-aware UTC timestamp inherited from the Frame."
    )
    zone: ZoneId = Field(
        ..., description="Authoritative zone identifier for the observation."
    )
    object_category: ObjectCategory | None = Field(
        default=None,
        description="Observed object category, or None if absent/unclassified.",
    )
    activity: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Normalized activity description from the Frame.",
    )
    detector_confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional raw detector confidence in [0.0, 1.0].",
    )
    telemetry_status: TelemetryStatus = Field(
        default=TelemetryStatus.MISSING,
        description="Availability status of telemetry linked to this frame.",
    )
    quality: ObservationQuality = Field(
        default=ObservationQuality.COMPLETE,
        description="Completeness/consistency flag for the observation.",
    )
    source_ref: str | None = Field(
        default=None,
        max_length=500,
        description="Optional pointer to upstream video/source artifact.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional structured observation notes (no identity claims).",
    )
