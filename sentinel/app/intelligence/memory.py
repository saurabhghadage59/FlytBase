"""Persistent temporal event memory service for Sentinel Stage 2."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel

from sentinel.app.config import OperatingScheduleConfig
from sentinel.app.intelligence.activity import classify_event_activity_and_story
from sentinel.app.intelligence.correlation import (
    TemporalCorrelationEngine,
    extract_explicit_attributes,
)
from sentinel.app.yaml_config import load_activity_policy_from_yaml
from sentinel.app.intelligence.lifecycle import EventLifecycleManager
from sentinel.app.intelligence.policy import (
    CorrelationPolicy,
    LifecyclePolicy,
    ObservationContext,
    classify_activity_group,
)
from sentinel.app.schemas.common import EventStatus, ObjectCategory, ObservationQuality, TelemetryStatus, ZoneId
from sentinel.app.schemas.event import Event
from sentinel.app.storage import (
    CorrelationDecisionRepository,
    DatabaseManager,
    EventLifecycleTransitionRepository,
    EventObservationRepository,
    EventRepository,
    ObservationRepository,
)

logger = logging.getLogger("sentinel.intelligence.memory")


class TemporalProcessingReport(BaseModel):
    """Summary returned after processing uncorrelated observations."""

    observations_considered: int = 0
    events_created: int = 0
    events_updated: int = 0
    observations_linked_existing: int = 0
    observations_created_new: int = 0
    observations_uncertain_split: int = 0
    lifecycle_transitions_recorded: int = 0
    events_archived: int = 0


def _row_to_context(row: dict[str, Any]) -> ObservationContext:
    """Convert an enriched SQLite row into an ``ObservationContext``."""
    obs_meta = json.loads(row.get("obs_metadata_json") or "{}")
    frame_meta = json.loads(row.get("frame_metadata_json") or "{}")
    merged_meta = {**frame_meta, **obs_meta}
    return ObservationContext(
        observation_id=row["observation_id"],
        frame_id=row["frame_id"],
        timestamp=datetime.fromisoformat(row["obs_timestamp"]).astimezone(timezone.utc),
        zone=ZoneId(row["zone"]),
        object_category=ObjectCategory(row["object_category"])
        if row["object_category"]
        else None,
        activity=row["activity"],
        telemetry_status=TelemetryStatus(row["telemetry_status"]),
        quality=ObservationQuality(row["quality"]),
        frame_description=row.get("frame_description") or "",
        telemetry_id=row.get("telemetry_id"),
        drone_id=row.get("drone_id"),
        camera_id=row.get("camera_id"),
        latitude=row.get("tel_latitude"),
        longitude=row.get("tel_longitude"),
        altitude_m=row.get("tel_altitude_m"),
        speed_mps=row.get("tel_speed_mps"),
        metadata=merged_meta,
    )


class EventMemoryService:
    """Correlates unprocessed observations and maintains SQLite event memory."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        correlation_policy: CorrelationPolicy | None = None,
        lifecycle_policy: LifecyclePolicy | None = None,
        schedule: OperatingScheduleConfig | None = None,
    ) -> None:
        self.db_manager = db_manager
        self.correlator = TemporalCorrelationEngine(correlation_policy)
        self.lifecycle = EventLifecycleManager(lifecycle_policy, schedule)

    def _next_event_id(self, conn: Any) -> str:
        """Generate the next deterministic sequential event identifier."""
        row = conn.execute("SELECT COUNT(*) AS cnt FROM events;").fetchone()
        next_num = int(row["cnt"]) + 1
        return f"EVT-{next_num:04d}"

    def process_uncorrelated(
        self, archive_reference_time: datetime | None = None
    ) -> TemporalProcessingReport:
        """Process all uncorrelated observations atomically and idempotently.

        Observations are fetched ordered by ``(timestamp ASC, observation_id ASC)``
        so historical frame records remain untouched while ``first_seen`` and
        ``last_seen`` are always computed accurately—even for out-of-order uploads.
        """
        self.db_manager.initialize()
        report = TemporalProcessingReport()

        with self.db_manager.transaction() as conn:
            raw_rows = ObservationRepository.list_uncorrelated_with_context(conn)
            active_events = EventRepository.list_active(conn)
            events_by_id: dict[str, Event] = {e.event_id: e for e in active_events}
            updated_event_ids: set[str] = set()
            created_event_ids: set[str] = set()

            for row in raw_rows:
                ctx = _row_to_context(row)
                report.observations_considered += 1
                obs_group = classify_activity_group(ctx.activity)
                obs_attrs = extract_explicit_attributes(ctx.frame_description)

                decision = self.correlator.evaluate(ctx, list(events_by_id.values()))
                now_utc = datetime.now(timezone.utc)

                if decision.decision == "linked_existing" and decision.target_event_id:
                    event = events_by_id[decision.target_event_id]

                    # Update temporal bounds deterministically (handles out-of-order)
                    current_first = event.first_seen or event.start_timestamp
                    current_last = event.last_seen or event.end_timestamp or event.start_timestamp
                    new_first = min(current_first, ctx.timestamp)
                    new_last = max(current_last, ctx.timestamp)

                    event.first_seen = new_first
                    event.last_seen = new_last
                    event.start_timestamp = new_first
                    event.end_timestamp = new_last
                    event.observation_count += 1

                    if ctx.frame_id not in event.source_frame_ids:
                        event.source_frame_ids.append(ctx.frame_id)
                    if ctx.telemetry_id and ctx.telemetry_id not in event.telemetry_ids:
                        event.telemetry_ids.append(ctx.telemetry_id)

                    activities = [
                        a.strip() for a in event.activity_summary.split(",") if a.strip()
                    ]
                    if ctx.activity not in activities:
                        activities.append(ctx.activity)
                    event.activity_summary = ", ".join(activities)

                    groups = set(event.metadata.get("activity_groups", []))
                    groups.add(obs_group)
                    event.metadata["activity_groups"] = sorted(groups)

                    merged_attrs = dict(event.metadata.get("explicit_attributes", {}))
                    for k, v in obs_attrs.items():
                        merged_attrs.setdefault(k, v)
                    event.metadata["explicit_attributes"] = merged_attrs

                    if ctx.drone_id:
                        event.metadata["last_drone_id"] = ctx.drone_id
                    if ctx.camera_id:
                        event.metadata["last_camera_id"] = ctx.camera_id
                    if ctx.latitude is not None and ctx.longitude is not None:
                        event.metadata["last_latitude"] = ctx.latitude
                        event.metadata["last_longitude"] = ctx.longitude

                    obs_tid = ctx.metadata.get("track_id")
                    if obs_tid is not None:
                        tids = set(int(t) for t in event.metadata.get("track_ids", []) if t is not None)
                        tids.add(int(obs_tid))
                        event.metadata["track_ids"] = sorted(tids)
                    event.metadata["dwell_time_seconds"] = round(
                        max(0.0, (new_last - new_first).total_seconds()), 2
                    )

                    event.correlation_rationale = decision.rationale
                    event.updated_at = now_utc

                    # Persist junction link & audit decision first
                    EventObservationRepository.link_if_absent(
                        conn,
                        observation_id=ctx.observation_id,
                        event_id=event.event_id,
                        frame_id=ctx.frame_id,
                        link_type="correlated",
                        rationale=decision.rationale,
                        match_strength=decision.match_strength,
                        linked_at=now_utc,
                    )
                    CorrelationDecisionRepository.record_if_absent(
                        conn,
                        observation_id=ctx.observation_id,
                        event_id=event.event_id,
                        decision=decision.decision,
                        rationale=decision.rationale,
                        factors=decision.factors,
                        candidate_event_id=decision.candidate_event_id,
                        decided_at=now_utc,
                    )

                    # Evaluate lifecycle transitions separately
                    transitions = self.lifecycle.evaluate_after_observation(
                        event=event,
                        observation_id=ctx.observation_id,
                        observation_timestamp=ctx.timestamp,
                        activity=ctx.activity,
                    )
                    for tr in transitions:
                        EventLifecycleTransitionRepository.record(
                            conn,
                            event_id=tr.event_id,
                            from_status=tr.from_status.value if tr.from_status else None,
                            to_status=tr.to_status.value,
                            trigger_rule=tr.trigger_rule,
                            rationale=tr.rationale,
                            supporting_observation_id=tr.supporting_observation_id,
                            transitioned_at=tr.transitioned_at,
                        )
                        report.lifecycle_transitions_recorded += 1

                    EventRepository.update(conn, event)
                    if event.status in {
                        EventStatus.RESOLVED,
                        EventStatus.ARCHIVED,
                        EventStatus.CLOSED,
                    }:
                        events_by_id.pop(event.event_id, None)

                    report.observations_linked_existing += 1
                    if event.event_id not in created_event_ids:
                        updated_event_ids.add(event.event_id)
                else:
                    event_id = self._next_event_id(conn)
                    cat_label = (
                        ctx.object_category.value if ctx.object_category else "unclassified"
                    )
                    meta: dict[str, Any] = {
                        "activity_groups": [obs_group],
                        "explicit_attributes": obs_attrs,
                        "identity_claim": "none",
                        "origin_decision": decision.decision,
                        "dwell_time_seconds": 0.0,
                        "visit_status": (
                            "uncertain"
                            if decision.decision == "uncertain_split"
                            else "confirmed_visit"
                        ),
                        "uncertain_track_continuity": decision.decision == "uncertain_split",
                    }
                    if ctx.metadata.get("track_id") is not None:
                        meta["track_ids"] = [int(ctx.metadata["track_id"])]
                    if ctx.drone_id:
                        meta["last_drone_id"] = ctx.drone_id
                    if ctx.camera_id:
                        meta["last_camera_id"] = ctx.camera_id
                    if ctx.latitude is not None and ctx.longitude is not None:
                        meta["last_latitude"] = ctx.latitude
                        meta["last_longitude"] = ctx.longitude

                    event = Event(
                        event_id=event_id,
                        start_timestamp=ctx.timestamp,
                        end_timestamp=ctx.timestamp,
                        first_seen=ctx.timestamp,
                        last_seen=ctx.timestamp,
                        zone=ctx.zone,
                        object_category=ctx.object_category,
                        summary=(
                            f"Observed {cat_label} in {ctx.zone.value} "
                            f"({ctx.activity})."
                        ),
                        status=EventStatus.OBSERVED,
                        source_frame_ids=[ctx.frame_id],
                        activity_summary=ctx.activity,
                        observation_count=1,
                        telemetry_ids=[ctx.telemetry_id] if ctx.telemetry_id else [],
                        correlation_rationale=decision.rationale,
                        created_at=now_utc,
                        updated_at=now_utc,
                        metadata=meta,
                    )
                    EventRepository.insert_if_absent(conn, event)

                    initial_tr = self.lifecycle.create_initial_transition(
                        event=event,
                        observation_id=ctx.observation_id,
                        timestamp=ctx.timestamp,
                    )
                    EventLifecycleTransitionRepository.record(
                        conn,
                        event_id=initial_tr.event_id,
                        from_status=None,
                        to_status=initial_tr.to_status.value,
                        trigger_rule=initial_tr.trigger_rule,
                        rationale=initial_tr.rationale,
                        supporting_observation_id=initial_tr.supporting_observation_id,
                        transitioned_at=initial_tr.transitioned_at,
                    )
                    report.lifecycle_transitions_recorded += 1

                    EventObservationRepository.link_if_absent(
                        conn,
                        observation_id=ctx.observation_id,
                        event_id=event.event_id,
                        frame_id=ctx.frame_id,
                        link_type="created_new",
                        rationale=decision.rationale,
                        match_strength=decision.match_strength,
                        linked_at=now_utc,
                    )
                    CorrelationDecisionRepository.record_if_absent(
                        conn,
                        observation_id=ctx.observation_id,
                        event_id=event.event_id,
                        decision=decision.decision,
                        rationale=decision.rationale,
                        factors=decision.factors,
                        candidate_event_id=decision.candidate_event_id,
                        decided_at=now_utc,
                    )

                    # Evaluate immediate single-observation lifecycle rules
                    # (e.g., restricted zone / restricted hours -> MONITORING)
                    transitions = self.lifecycle.evaluate_after_observation(
                        event=event,
                        observation_id=ctx.observation_id,
                        observation_timestamp=ctx.timestamp,
                        activity=ctx.activity,
                    )
                    for tr in transitions:
                        EventLifecycleTransitionRepository.record(
                            conn,
                            event_id=tr.event_id,
                            from_status=tr.from_status.value if tr.from_status else None,
                            to_status=tr.to_status.value,
                            trigger_rule=tr.trigger_rule,
                            rationale=tr.rationale,
                            supporting_observation_id=tr.supporting_observation_id,
                            transitioned_at=tr.transitioned_at,
                        )
                        report.lifecycle_transitions_recorded += 1
                    if transitions:
                        EventRepository.update(conn, event)

                    if ctx.quality not in {
                        ObservationQuality.CONFLICTING,
                        ObservationQuality.INCOMPLETE,
                    } and ctx.object_category is not None:
                        events_by_id[event.event_id] = event

                    created_event_ids.add(event.event_id)
                    report.events_created += 1
                    if decision.decision == "uncertain_split":
                        report.observations_uncertain_split += 1
                    else:
                        report.observations_created_new += 1

            # Compute per-track activity classification and human-readable story
            touched_ids = created_event_ids | updated_event_ids
            if touched_ids:
                act_policy = load_activity_policy_from_yaml()
                for eid in sorted(touched_ids):
                    ev = EventRepository.get_by_id(conn, eid)
                    if ev is None:
                        continue
                    obs_rows = conn.execute(
                        """
                        SELECT o.*, f.description AS frame_description, f.metadata_json AS frame_metadata_json,
                               o.timestamp AS obs_timestamp, o.metadata_json AS obs_metadata_json
                        FROM observations o
                        JOIN event_observations eo ON eo.observation_id = o.observation_id
                        LEFT JOIN frames f ON f.frame_id = o.frame_id
                        WHERE eo.event_id = ?
                        ORDER BY o.timestamp ASC, o.observation_id ASC;
                        """,
                        (eid,),
                    ).fetchall()
                    obs_ctxs = [_row_to_context(dict(r)) for r in obs_rows]
                    assess = classify_event_activity_and_story(ev, obs_ctxs, policy=act_policy)
                    ev.metadata["classified_activity"] = assess.activity
                    ev.metadata["dwell_time_seconds"] = assess.dwell_seconds
                    ev.metadata["visit_count"] = assess.visit_count
                    ev.metadata["direction_changes"] = assess.direction_changes
                    ev.metadata["appearance_match_label"] = assess.appearance_match_label
                    ev.metadata["event_story"] = assess.story
                    ev.summary = assess.story
                    ev.activity_summary = assess.activity
                    EventRepository.update(conn, ev)

            # Optional archival pass for resolved events
            if archive_reference_time is not None:
                for event in EventRepository.list_all(conn):
                    tr = self.lifecycle.evaluate_archival(event, archive_reference_time)
                    if tr is not None:
                        EventLifecycleTransitionRepository.record(
                            conn,
                            event_id=tr.event_id,
                            from_status=tr.from_status.value if tr.from_status else None,
                            to_status=tr.to_status.value,
                            trigger_rule=tr.trigger_rule,
                            rationale=tr.rationale,
                            supporting_observation_id=None,
                            transitioned_at=tr.transitioned_at,
                        )
                        EventRepository.update(conn, event)
                        report.lifecycle_transitions_recorded += 1
                        report.events_archived += 1

            report.events_updated = len(updated_event_ids)

        logger.info(
            "Temporal processing complete: obs=%d created=%d updated=%d linked=%d "
            "new=%d uncertain_split=%d transitions=%d archived=%d",
            report.observations_considered,
            report.events_created,
            report.events_updated,
            report.observations_linked_existing,
            report.observations_created_new,
            report.observations_uncertain_split,
            report.lifecycle_transitions_recorded,
            report.events_archived,
        )
        return report
