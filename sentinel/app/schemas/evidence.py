"""Evidence Pydantic contract (explicitly exported alongside Frame/Event/Alert)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from sentinel.app.schemas.common import SafeIdentifier, TimezoneAwareDatetime, ZoneId


class Evidence(BaseModel):
    """Traceable factual evidence record backing an event score or alert."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: SafeIdentifier
    event_id: SafeIdentifier
    created_at: TimezoneAwareDatetime
    zone: ZoneId
    frame_ids: list[SafeIdentifier] = Field(default_factory=list)
    observation_ids: list[SafeIdentifier] = Field(default_factory=list)
    telemetry_ids: list[SafeIdentifier] = Field(default_factory=list)
    detection_ids: list[str] = Field(default_factory=list)
    original_image_paths: list[str] = Field(default_factory=list)
    annotated_image_paths: list[str] = Field(default_factory=list)
    sps_normalized: float | None = Field(default=None, ge=0.0, le=1.0)
    ecs_normalized: float | None = Field(default=None, ge=0.0, le=1.0)
    limitations: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
