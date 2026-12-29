"""Explicit, configurable policies for Stage 2 temporal intelligence.

All thresholds are configurable prototype assumptions. No Security Pressure
Score (SPS), Evidence Confidence Score (ECS), ML matching, or LLM logic exists
in this module.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from sentinel.app.schemas.common import (
    ObjectCategory,
    ObservationQuality,
    TelemetryStatus,
    ZoneId,
)


DEFAULT_DEPARTURE_ACTIVITIES: frozenset[str] = frozenset(
    {
        "departing_site",
        "exiting_parking",
        "moving_away",
        "departing_dock",
        "turning_away",
    }
)

# Deterministic activity compatibility buckets (not identity assertions)
ACTIVITY_GROUPS: dict[str, str] = {
    "entering_site": "transit",
    "gate_checkin": "transit",
    "walking_across": "transit",
    "slow_approach": "vehicle_patrol",
    "slow_transit": "vehicle_patrol",
    "perimeter_pass": "vehicle_patrol",
    "rear_lane_transit": "vehicle_patrol",
    "parked_stationary": "stationary",
    "parked_after_hours": "stationary",
    "loading_unloading": "operations",
    "standing_near_gate": "restricted_presence",
    "pacing_outside_gate": "restricted_presence",
    "lingering_near_doorway": "restricted_presence",
    "stationary_observation": "restricted_presence",
    "walking_along_fence": "after_hours_presence",
    "stopped_after_hours": "after_hours_presence",
    "standing_after_hours": "after_hours_presence",
    "crossing_apron": "after_hours_presence",
    "wildlife_movement": "wildlife",
    "departing_site": "departure",
    "exiting_parking": "departure",
    "moving_away": "departure",
    "departing_dock": "departure",
    "turning_away": "departure",
    "patrol_observation_no_telemetry": "patrol",
    "patrol_observation_partial_telemetry": "patrol",
    "delayed_frame_upload": "delayed_upload",
    "scene_clear": "clear",
    "indeterminate_motion": "ambiguous",
    "conflicting_direction": "ambiguous",
    "unverified_shadow": "ambiguous",
    "ambiguous_motion": "ambiguous",
    "entry": "transit",
    "exit": "departure",
    "passing_by": "transit",
    "stationary": "stationary",
    "loitering": "restricted_presence",
    "wandering": "restricted_presence",
    "restricted_zone_entry": "restricted_presence",
    "repeat_visit": "restricted_presence",
}

# Compatible activity group transitions (e.g., restricted_presence -> departure)
COMPATIBLE_GROUP_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("restricted_presence", "departure"),
        ("after_hours_presence", "departure"),
        ("vehicle_patrol", "departure"),
        ("vehicle_patrol", "stationary"),
        ("stationary", "departure"),
        ("transit", "departure"),
        ("transit", "stationary"),
        ("operations", "departure"),
    }
)


def classify_activity_group(activity: str) -> str:
    """Map an activity string to a deterministic compatibility group."""
    return ACTIVITY_GROUPS.get(activity.strip().lower(), "other")


def are_activities_compatible(event_groups: set[str], incoming_activity: str) -> bool:
    """Return whether an incoming activity is compatible with existing event groups."""
    incoming_group = classify_activity_group(incoming_activity)
    if incoming_group in {"ambiguous", "clear"} or not event_groups:
        return False
    if incoming_group in event_groups:
        return True
    for existing in event_groups:
        if (existing, incoming_group) in COMPATIBLE_GROUP_PAIRS:
            return True
    return False


class CorrelationPolicy(BaseModel):
    """Configurable rules governing observation-to-event correlation.

    Attributes:
        correlation_window_seconds: Maximum time gap (default ``900s`` / 15 min)
            between an observation and an event's temporal anchor for linkage.
            15 minutes captures short drone revisits and lingering observations
            while preventing separate patrols hours apart from merging.
        tight_continuity_seconds: Shorter window (default ``300s`` / 5 min)
            where matching category, zone, compatible activity, and same sensor
            stream provide stronger contextual continuity without claiming identity.
        require_zone_match: When ``True`` (default), observations in different
            zones are never merged on object category alone.
        allow_uncertain_corroboration_without_attributes: When ``False``
            (default), same category + same zone + within window STILL requires
            either matching genuinely available descriptor attributes OR tight
            continuous same-camera/same-drone observation.
        max_telemetry_distance_m: Optional proximity limit when both records
            contain valid GPS coordinates.
    """

    correlation_window_seconds: int = Field(default=900, ge=60, le=86400)
    tight_continuity_seconds: int = Field(default=300, ge=30, le=3600)
    require_zone_match: bool = True
    require_corroborating_cue: bool = True
    max_telemetry_distance_m: float = Field(default=250.0, ge=10.0, le=5000.0)


class LifecyclePolicy(BaseModel):
    """Configurable deterministic rules for event lifecycle transitions.

    Lifecycle state graph:
        ``OBSERVED -> MONITORING -> ESCALATED -> RESOLVED -> ARCHIVED``
    """

    monitoring_min_observations: int = Field(default=2, ge=2, le=100)
    escalation_min_observations_restricted_zone: int = Field(default=3, ge=2, le=100)
    escalation_min_observations_restricted_hours: int = Field(default=2, ge=2, le=100)
    archive_after_seconds: int = Field(default=3600, ge=60, le=604800)
    departure_activities: frozenset[str] = Field(
        default_factory=lambda: DEFAULT_DEPARTURE_ACTIVITIES
    )


class ObservationContext(BaseModel):
    """Normalized observation paired with optional frame/telemetry context."""

    observation_id: str
    frame_id: str
    timestamp: datetime
    zone: ZoneId
    object_category: ObjectCategory | None = None
    activity: str
    telemetry_status: TelemetryStatus = TelemetryStatus.MISSING
    quality: ObservationQuality = ObservationQuality.COMPLETE
    frame_description: str = ""
    telemetry_id: str | None = None
    drone_id: str | None = None
    camera_id: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    altitude_m: float | None = None
    speed_mps: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
