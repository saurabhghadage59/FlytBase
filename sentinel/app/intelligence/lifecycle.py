"""Deterministic event lifecycle state machine (separate from correlation).

Enforces the directed lifecycle:
    ``OBSERVED -> MONITORING -> ESCALATED -> RESOLVED -> ARCHIVED``

No Security Pressure Score (SPS) or Evidence Confidence Score (ECS) is used.
Single-frame absence never triggers resolution.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from sentinel.app.config import OperatingScheduleConfig, get_zone_config
from sentinel.app.intelligence.policy import LifecyclePolicy
from sentinel.app.schemas.common import EventStatus, ObjectCategory
from sentinel.app.schemas.event import Event


ALLOWED_TRANSITIONS: dict[EventStatus, frozenset[EventStatus]] = {
    EventStatus.OBSERVED: frozenset({EventStatus.MONITORING}),
    EventStatus.MONITORING: frozenset({EventStatus.ESCALATED, EventStatus.RESOLVED}),
    EventStatus.ESCALATED: frozenset({EventStatus.RESOLVED}),
    EventStatus.RESOLVED: frozenset({EventStatus.ARCHIVED}),
    EventStatus.ARCHIVED: frozenset(),
    # Legacy Stage 1 aliases cannot jump into Stage 2 states arbitrarily
    EventStatus.OPEN: frozenset(),
    EventStatus.CLOSED: frozenset(),
}


class InvalidLifecycleTransitionError(ValueError):
    """Raised when an event attempts a disallowed lifecycle transition."""


@dataclass(frozen=True)
class LifecycleTransition:
    """Validated lifecycle transition ready for audit persistence."""

    event_id: str
    from_status: EventStatus | None
    to_status: EventStatus
    trigger_rule: str
    rationale: str
    supporting_observation_id: str | None
    transitioned_at: datetime


class EventLifecycleManager:
    """Validates and evaluates deterministic event lifecycle transitions."""

    def __init__(
        self,
        policy: LifecyclePolicy | None = None,
        schedule: OperatingScheduleConfig | None = None,
    ) -> None:
        self.policy = policy or LifecyclePolicy()
        self.schedule = schedule or OperatingScheduleConfig()

    def validate_transition(
        self, from_status: EventStatus, to_status: EventStatus
    ) -> None:
        """Raise ``InvalidLifecycleTransitionError`` if transition is disallowed."""
        allowed = ALLOWED_TRANSITIONS.get(from_status, frozenset())
        if to_status not in allowed:
            raise InvalidLifecycleTransitionError(
                f"Invalid lifecycle transition: {from_status.value} -> {to_status.value}. "
                f"Allowed from {from_status.value}: "
                f"{sorted(s.value for s in allowed) or 'none'}."
            )

    def create_initial_transition(
        self,
        event: Event,
        observation_id: str,
        timestamp: datetime,
    ) -> LifecycleTransition:
        """Return the immutable creation record ``None -> OBSERVED``."""
        return LifecycleTransition(
            event_id=event.event_id,
            from_status=None,
            to_status=EventStatus.OBSERVED,
            trigger_rule="initial_observation",
            rationale="New event initialized from first unlinked observation.",
            supporting_observation_id=observation_id,
            transitioned_at=timestamp.astimezone(timezone.utc),
        )

    def apply_transition(
        self,
        event: Event,
        to_status: EventStatus,
        trigger_rule: str,
        rationale: str,
        supporting_observation_id: str | None = None,
        transitioned_at: datetime | None = None,
    ) -> LifecycleTransition:
        """Validate and mutate ``event.status`` in place, returning the audit record."""
        self.validate_transition(event.status, to_status)
        previous = event.status
        ts = (transitioned_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
        event.status = to_status
        event.updated_at = ts
        return LifecycleTransition(
            event_id=event.event_id,
            from_status=previous,
            to_status=to_status,
            trigger_rule=trigger_rule,
            rationale=rationale,
            supporting_observation_id=supporting_observation_id,
            transitioned_at=ts,
        )

    def evaluate_after_observation(
        self,
        event: Event,
        observation_id: str,
        observation_timestamp: datetime,
        activity: str,
    ) -> list[LifecycleTransition]:
        """Deterministically evaluate legal state transitions after linking an observation.

        Notes:
            - Resolution requires explicit departure activity evidence.
            - Absence from a single frame never triggers resolution.
            - No skipped states: ``OBSERVED -> ESCALATED`` steps explicitly
              through ``MONITORING`` if both rules are satisfied.
        """
        transitions: list[LifecycleTransition] = []
        zone_cfg = get_zone_config(event.zone)
        is_restricted_zone = zone_cfg.is_restricted
        is_restricted_hours = self.schedule.is_restricted_hour(observation_timestamp)
        is_departure = activity.strip().lower() in self.policy.departure_activities
        non_wildlife_subject = event.object_category in {
            ObjectCategory.PERSON,
            ObjectCategory.VEHICLE,
            ObjectCategory.DRONE,
        }

        if event.status == EventStatus.OBSERVED:
            if event.observation_count >= self.policy.monitoring_min_observations:
                transitions.append(
                    self.apply_transition(
                        event,
                        EventStatus.MONITORING,
                        trigger_rule="repeated_observation_count",
                        rationale=(
                            f"Observation count reached {event.observation_count} "
                            f"(threshold >= {self.policy.monitoring_min_observations})."
                        ),
                        supporting_observation_id=observation_id,
                        transitioned_at=observation_timestamp,
                    )
                )
            elif is_restricted_zone and non_wildlife_subject:
                transitions.append(
                    self.apply_transition(
                        event,
                        EventStatus.MONITORING,
                        trigger_rule="restricted_zone_observation",
                        rationale=(
                            f"Subject category '{event.object_category.value}' observed "
                            f"in restricted zone '{event.zone.value}'."
                        ),
                        supporting_observation_id=observation_id,
                        transitioned_at=observation_timestamp,
                    )
                )
            elif is_restricted_hours and non_wildlife_subject:
                transitions.append(
                    self.apply_transition(
                        event,
                        EventStatus.MONITORING,
                        trigger_rule="restricted_hours_observation",
                        rationale=(
                            f"Subject category '{event.object_category.value}' observed "
                            f"during configured restricted hours (UTC)."
                        ),
                        supporting_observation_id=observation_id,
                        transitioned_at=observation_timestamp,
                    )
                )

        if event.status == EventStatus.MONITORING:
            if (
                is_restricted_zone
                and non_wildlife_subject
                and event.observation_count
                >= self.policy.escalation_min_observations_restricted_zone
            ):
                transitions.append(
                    self.apply_transition(
                        event,
                        EventStatus.ESCALATED,
                        trigger_rule="sustained_restricted_zone_activity",
                        rationale=(
                            f"{event.observation_count} correlated observations in "
                            f"restricted zone '{event.zone.value}' "
                            f"(threshold >= {self.policy.escalation_min_observations_restricted_zone})."
                        ),
                        supporting_observation_id=observation_id,
                        transitioned_at=observation_timestamp,
                    )
                )
            elif (
                is_restricted_hours
                and non_wildlife_subject
                and event.observation_count
                >= self.policy.escalation_min_observations_restricted_hours
            ):
                transitions.append(
                    self.apply_transition(
                        event,
                        EventStatus.ESCALATED,
                        trigger_rule="sustained_restricted_hours_activity",
                        rationale=(
                            f"{event.observation_count} correlated observations during "
                            f"restricted hours "
                            f"(threshold >= {self.policy.escalation_min_observations_restricted_hours})."
                        ),
                        supporting_observation_id=observation_id,
                        transitioned_at=observation_timestamp,
                    )
                )

        if event.status in {EventStatus.MONITORING, EventStatus.ESCALATED} and is_departure:
            transitions.append(
                self.apply_transition(
                    event,
                    EventStatus.RESOLVED,
                    trigger_rule="explicit_departure_evidence",
                    rationale=(
                        f"Observation '{observation_id}' recorded explicit departure "
                        f"activity '{activity}'."
                    ),
                    supporting_observation_id=observation_id,
                    transitioned_at=observation_timestamp,
                )
            )

        return transitions

    def evaluate_archival(
        self, event: Event, reference_time: datetime
    ) -> LifecycleTransition | None:
        """Archive a ``RESOLVED`` event once the retention window has elapsed."""
        if event.status != EventStatus.RESOLVED:
            return None
        anchor = event.last_seen or event.end_timestamp or event.start_timestamp
        elapsed = (reference_time.astimezone(timezone.utc) - anchor).total_seconds()
        if elapsed >= self.policy.archive_after_seconds:
            return self.apply_transition(
                event,
                EventStatus.ARCHIVED,
                trigger_rule="resolved_retention_elapsed",
                rationale=(
                    f"Event remained resolved for {int(elapsed)}s "
                    f"(threshold >= {self.policy.archive_after_seconds}s)."
                ),
                supporting_observation_id=None,
                transitioned_at=reference_time,
            )
        return None
