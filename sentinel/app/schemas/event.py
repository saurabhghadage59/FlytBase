"""Event data contract extended backward-compatibly for Stage 2."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sentinel.app.schemas.common import (
    EventStatus,
    ObjectCategory,
    SafeIdentifier,
    TimezoneAwareDatetime,
    ZoneId,
)


class Event(BaseModel):
    """Represents a temporally correlated security event in event memory.

    Stage 2 adds optional temporal memory and audit fields while remaining
    backward-compatible with Stage 1 callers.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    event_id: SafeIdentifier = Field(
        ..., description="Unique identifier for the event."
    )
    start_timestamp: TimezoneAwareDatetime = Field(
        ..., description="Timezone-aware UTC start timestamp (first_seen)."
    )
    end_timestamp: TimezoneAwareDatetime | None = Field(
        default=None,
        description="Optional timezone-aware UTC end timestamp (last_seen, >= start_timestamp).",
    )
    zone: ZoneId = Field(
        ..., description="Primary authoritative zone associated with the event."
    )
    object_category: ObjectCategory | None = Field(
        default=None,
        description="Primary object category associated with the event, if known.",
    )
    summary: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Factual summary describing the correlated activity.",
    )
    status: EventStatus = Field(
        default=EventStatus.OBSERVED,
        description="Current lifecycle status.",
    )
    source_frame_ids: list[SafeIdentifier] = Field(
        default_factory=list,
        description="Ordered list of supporting Frame IDs.",
    )
    activity_summary: str = Field(
        default="",
        max_length=1000,
        description="Concise summary of observed activities linked to this event.",
    )
    first_seen: TimezoneAwareDatetime | None = Field(
        default=None,
        description="Earliest observation timestamp linked to this event (UTC).",
    )
    last_seen: TimezoneAwareDatetime | None = Field(
        default=None,
        description="Latest observation timestamp linked to this event (UTC).",
    )
    observation_count: int = Field(
        default=0,
        ge=0,
        description="Number of observations associated with this event.",
    )
    telemetry_ids: list[SafeIdentifier] = Field(
        default_factory=list,
        description="Supporting Telemetry IDs when available.",
    )
    correlation_rationale: str = Field(
        default="",
        max_length=2000,
        description="Explainable rationale describing why this event exists/updated.",
    )
    created_at: TimezoneAwareDatetime | None = Field(
        default=None,
        description="UTC timestamp when this event record was created.",
    )
    updated_at: TimezoneAwareDatetime | None = Field(
        default=None,
        description="UTC timestamp when this event record was last updated.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Extensible metadata reserved for future stages.",
    )

    @model_validator(mode="after")
    def validate_time_window(self) -> Event:
        """Ensure ``end_timestamp`` is not earlier than ``start_timestamp``."""
        if self.end_timestamp is not None and self.end_timestamp < self.start_timestamp:
            raise ValueError("end_timestamp cannot be earlier than start_timestamp.")
        if (
            self.first_seen is not None
            and self.last_seen is not None
            and self.last_seen < self.first_seen
        ):
            raise ValueError("last_seen cannot be earlier than first_seen.")
        return self
