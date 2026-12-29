"""Alert data contract (schema-only in Stage 1; populated in Stage 2)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from sentinel.app.schemas.common import (
    AlertSeverity,
    AlertStatus,
    SafeIdentifier,
    TimezoneAwareDatetime,
    ZoneId,
)


class Alert(BaseModel):
    """Represents a future evidence-backed operator alert.

    In Stage 1, no alert evaluation engine is implemented. This contract
    prepares the validated schema and persistence table for later stages.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    alert_id: SafeIdentifier = Field(
        ..., description="Unique identifier for the alert."
    )
    event_id: SafeIdentifier | None = Field(
        default=None,
        description="Optional foreign key reference to the originating Event.",
    )
    created_at: TimezoneAwareDatetime = Field(
        ..., description="Timezone-aware UTC timestamp when the alert was created."
    )
    zone: ZoneId = Field(
        ..., description="Authoritative zone associated with the alert."
    )
    severity: AlertSeverity = Field(
        ..., description="Severity classification for operator triage."
    )
    status: AlertStatus = Field(
        default=AlertStatus.ACTIVE,
        description="Current operator triage status.",
    )
    title: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Concise headline describing the alert.",
    )
    rationale: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Explainable evidence-backed rationale for the alert.",
    )
    evidence_frame_ids: list[SafeIdentifier] = Field(
        default_factory=list,
        description="List of supporting Frame IDs referenced as evidence.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Extensible metadata reserved for future stages.",
    )
