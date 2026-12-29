"""Structured, traceable evidence bundles for Sentinel Stage 3 alerts."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from sentinel.app.intelligence.policy import ObservationContext
from sentinel.app.scoring.ecs import ECSResult
from sentinel.app.scoring.sps import SPSResult


class EvidenceBundle(BaseModel):
    """Factual evidence package attached to an event score and any alert.

    Every reference is traceable to stored SQLite rows. Never invents
    identities, plates, timestamps, or visual attributes.
    """

    bundle_id: str
    event_id: str
    generated_at: datetime
    zone: str
    object_category: str | None
    activities: list[str] = Field(default_factory=list)
    first_seen: datetime
    last_seen: datetime
    observation_count: int
    frame_ids: list[str] = Field(default_factory=list)
    observation_ids: list[str] = Field(default_factory=list)
    telemetry_ids: list[str] = Field(default_factory=list)
    sps: float
    sps_band: str
    sps_breakdown: dict[str, Any] = Field(default_factory=dict)
    ecs: float
    ecs_breakdown: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    identity_disclaimer: str = (
        "No identity recognition performed. All findings reflect deterministic "
        "rule evaluation over stored observations and telemetry only."
    )


def build_evidence_bundle(
    event: Any,
    observations: list[ObservationContext],
    sps_result: SPSResult,
    ecs_result: ECSResult,
    generated_at: datetime | None = None,
) -> EvidenceBundle:
    """Construct a deterministic ``EvidenceBundle`` from stored event records."""
    unique_obs = sorted(
        {o.observation_id: o for o in observations}.values(),
        key=lambda o: (o.timestamp, o.observation_id),
    )
    frame_ids = list(dict.fromkeys(o.frame_id for o in unique_obs))
    observation_ids = [o.observation_id for o in unique_obs]
    telemetry_ids = list(
        dict.fromkeys(o.telemetry_id for o in unique_obs if o.telemetry_id)
    )
    activities = list(dict.fromkeys(o.activity for o in unique_obs))
    first_seen = (event.first_seen or event.start_timestamp).astimezone(timezone.utc)
    last_seen = (event.last_seen or event.end_timestamp or first_seen).astimezone(
        timezone.utc
    )

    return EvidenceBundle(
        bundle_id=f"BND-{event.event_id}",
        event_id=event.event_id,
        generated_at=(generated_at or datetime.now(timezone.utc)).astimezone(timezone.utc),
        zone=event.zone.value,
        object_category=event.object_category.value if event.object_category else None,
        activities=activities,
        first_seen=first_seen,
        last_seen=last_seen,
        observation_count=len(unique_obs),
        frame_ids=frame_ids,
        observation_ids=observation_ids,
        telemetry_ids=telemetry_ids,
        sps=sps_result.sps,
        sps_band=sps_result.severity_band.value,
        sps_breakdown={
            "persistence": sps_result.persistence,
            "zone_sensitivity": sps_result.zone_sensitivity,
            "time_risk": sps_result.time_risk,
            "repetition": sps_result.repetition,
            "movement_anomaly": sps_result.movement_anomaly,
            "contributions": sps_result.contributions,
            "movement_rules_triggered": sps_result.movement_rules_triggered,
            "explanation": sps_result.explanation,
        },
        ecs=ecs_result.ecs,
        ecs_breakdown={
            "observation_quality": ecs_result.observation_quality,
            "consistency": ecs_result.consistency,
            "timestamp_telemetry": ecs_result.timestamp_telemetry,
            "structured_evidence": ecs_result.structured_evidence,
            "contributions": ecs_result.contributions,
            "explanation": ecs_result.explanation,
        },
        limitations=ecs_result.limitations,
    )
