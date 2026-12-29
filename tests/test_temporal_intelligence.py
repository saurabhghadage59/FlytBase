"""Comprehensive Stage 2 tests: correlation, event memory, and lifecycle."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from sentinel.app.ingestion import IngestionPipeline
from sentinel.app.intelligence import (
    CorrelationPolicy,
    EventLifecycleManager,
    EventMemoryService,
    InvalidLifecycleTransitionError,
    LifecyclePolicy,
    ObservationContext,
    TemporalCorrelationEngine,
    extract_explicit_attributes,
)
from sentinel.app.schemas import (
    Event,
    EventStatus,
    ObjectCategory,
    ObservationQuality,
    TelemetryStatus,
    ZoneId,
)
from sentinel.app.storage import (
    CorrelationDecisionRepository,
    DatabaseManager,
    EventLifecycleTransitionRepository,
    EventObservationRepository,
    EventRepository,
)


def _ingest_custom_frames(
    db: DatabaseManager,
    frames: list[dict],
    telemetry: list[dict] | None = None,
) -> None:
    pipeline = IngestionPipeline(db)
    pipeline.ingest_records(raw_frames=frames, raw_telemetry=telemetry or [])


def test_first_observation_creates_new_event(temp_db: DatabaseManager) -> None:
    _ingest_custom_frames(
        temp_db,
        [
            {
                "frame_id": "FRM-T01",
                "timestamp": "2026-12-15T10:00:00Z",
                "description": "Single person walking across parking.",
                "object_category": "person",
                "activity": "walking_across",
                "zone": "parking",
            }
        ],
    )
    service = EventMemoryService(temp_db)
    report = service.process_uncorrelated()
    assert report.observations_considered == 1
    assert report.events_created == 1
    assert report.observations_created_new == 1
    assert report.lifecycle_transitions_recorded == 1

    with temp_db.transaction() as conn:
        events = EventRepository.list_all(conn)
        assert len(events) == 1
        assert events[0].status == EventStatus.OBSERVED
        assert events[0].observation_count == 1
        assert events[0].source_frame_ids == ["FRM-T01"]
        transitions = EventLifecycleTransitionRepository.list_for_event(
            conn, events[0].event_id
        )
        assert len(transitions) == 1
        assert transitions[0]["from_status"] is None
        assert transitions[0]["to_status"] == "observed"


def test_sufficiently_matching_observations_link_and_escalate(
    temp_db: DatabaseManager,
) -> None:
    _ingest_custom_frames(
        temp_db,
        [
            {
                "frame_id": "FRM-R01",
                "timestamp": "2026-12-15T10:00:00Z",
                "description": "Person standing near restricted gate.",
                "object_category": "person",
                "activity": "standing_near_gate",
                "zone": "restricted_gate",
                "drone_id": "DRN-01",
                "camera_id": "CAM-EO-01",
            },
            {
                "frame_id": "FRM-R02",
                "timestamp": "2026-12-15T10:02:00Z",
                "description": "Person pacing outside restricted gate.",
                "object_category": "person",
                "activity": "pacing_outside_gate",
                "zone": "restricted_gate",
                "drone_id": "DRN-01",
                "camera_id": "CAM-EO-01",
            },
            {
                "frame_id": "FRM-R03",
                "timestamp": "2026-12-15T10:04:00Z",
                "description": "Person lingering near restricted gate.",
                "object_category": "person",
                "activity": "standing_near_gate",
                "zone": "restricted_gate",
                "drone_id": "DRN-01",
                "camera_id": "CAM-EO-01",
            },
        ],
    )
    report = EventMemoryService(temp_db).process_uncorrelated()
    assert report.events_created == 1
    assert report.observations_linked_existing == 2

    with temp_db.transaction() as conn:
        event = EventRepository.list_all(conn)[0]
        assert event.observation_count == 3
        assert event.status == EventStatus.ESCALATED
        assert event.source_frame_ids == ["FRM-R01", "FRM-R02", "FRM-R03"]
        transitions = EventLifecycleTransitionRepository.list_for_event(
            conn, event.event_id
        )
        assert [t["to_status"] for t in transitions] == [
            "observed",
            "monitoring",
            "escalated",
        ]


def test_same_category_and_zone_without_corroboration_stay_separate() -> None:
    engine = TemporalCorrelationEngine(CorrelationPolicy())
    t0 = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)
    existing = Event(
        event_id="EVT-0001",
        start_timestamp=t0,
        end_timestamp=t0,
        first_seen=t0,
        last_seen=t0,
        zone=ZoneId.PARKING,
        object_category=ObjectCategory.VEHICLE,
        summary="Observed vehicle in parking.",
        status=EventStatus.OBSERVED,
        activity_summary="slow_transit",
        metadata={
            "activity_groups": ["vehicle_patrol"],
            "explicit_attributes": {},
            "last_drone_id": "DRN-01",
            "last_camera_id": "CAM-01",
        },
    )
    # Gap is 10 minutes (> tight 5 min continuity window), different drone, no attributes
    incoming = ObservationContext(
        observation_id="OBS-FRM-X",
        frame_id="FRM-X",
        timestamp=t0 + timedelta(minutes=10),
        zone=ZoneId.PARKING,
        object_category=ObjectCategory.VEHICLE,
        activity="slow_transit",
        frame_description="Vehicle moving slowly in parking lot.",
        drone_id="DRN-02",
        camera_id="CAM-02",
    )
    decision = engine.evaluate(incoming, [existing])
    assert decision.decision == "created_new"
    assert decision.target_event_id is None
    assert decision.candidate_event_id == "EVT-0001"


def test_same_category_different_zone_stays_separate() -> None:
    engine = TemporalCorrelationEngine(CorrelationPolicy())
    t0 = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)
    existing = Event(
        event_id="EVT-0001",
        start_timestamp=t0,
        end_timestamp=t0,
        first_seen=t0,
        last_seen=t0,
        zone=ZoneId.MAIN_GATE,
        object_category=ObjectCategory.VEHICLE,
        summary="Dark sedan at main gate.",
        status=EventStatus.OBSERVED,
        activity_summary="slow_approach",
        metadata={
            "activity_groups": ["vehicle_patrol"],
            "explicit_attributes": {"color_phrase": "dark", "vehicle_type": "sedan"},
            "last_drone_id": "DRN-01",
            "last_camera_id": "CAM-01",
        },
    )
    incoming = ObservationContext(
        observation_id="OBS-FRM-Z",
        frame_id="FRM-Z",
        timestamp=t0 + timedelta(minutes=2),
        zone=ZoneId.PARKING,
        object_category=ObjectCategory.VEHICLE,
        activity="slow_transit",
        frame_description="Dark sedan moving in parking.",
        drone_id="DRN-01",
        camera_id="CAM-01",
    )
    decision = engine.evaluate(incoming, [existing])
    assert decision.decision == "created_new"
    assert decision.target_event_id is None


def test_conflicting_descriptors_do_not_force_merge() -> None:
    engine = TemporalCorrelationEngine(CorrelationPolicy())
    t0 = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)
    existing = Event(
        event_id="EVT-0001",
        start_timestamp=t0,
        end_timestamp=t0,
        first_seen=t0,
        last_seen=t0,
        zone=ZoneId.PARKING,
        object_category=ObjectCategory.VEHICLE,
        summary="Dark sedan parked.",
        status=EventStatus.OBSERVED,
        activity_summary="parked_stationary",
        metadata={
            "activity_groups": ["stationary"],
            "explicit_attributes": {"color_phrase": "dark", "vehicle_type": "sedan"},
            "last_drone_id": "DRN-01",
            "last_camera_id": "CAM-01",
        },
    )
    incoming = ObservationContext(
        observation_id="OBS-FRM-W",
        frame_id="FRM-W",
        timestamp=t0 + timedelta(minutes=2),
        zone=ZoneId.PARKING,
        object_category=ObjectCategory.VEHICLE,
        activity="parked_stationary",
        frame_description="White utility van parked near exit.",
        drone_id="DRN-01",
        camera_id="CAM-01",
    )
    decision = engine.evaluate(incoming, [existing])
    assert decision.decision == "created_new"
    assert decision.factors.get("attribute_conflict") is True


def test_extract_explicit_attributes_does_not_invent_absent_values() -> None:
    assert extract_explicit_attributes("Dark sedan near gate.") == {
        "color_phrase": "dark",
        "vehicle_type": "sedan",
    }
    assert extract_explicit_attributes("Vehicle near gate.") == {}
    assert extract_explicit_attributes("Single person walking.") == {}


def test_out_of_order_timestamps_compute_exact_first_and_last_seen(
    temp_db: DatabaseManager,
) -> None:
    _ingest_custom_frames(
        temp_db,
        [
            {
                "frame_id": "FRM-LATE",
                "timestamp": "2026-12-15T10:04:00Z",
                "description": "Person lingering outside restricted gate.",
                "object_category": "person",
                "activity": "standing_near_gate",
                "zone": "restricted_gate",
                "drone_id": "DRN-01",
                "camera_id": "CAM-EO-01",
            },
            {
                "frame_id": "FRM-EARLY",
                "timestamp": "2026-12-15T10:00:00Z",
                "description": "Person approaching restricted gate.",
                "object_category": "person",
                "activity": "standing_near_gate",
                "zone": "restricted_gate",
                "drone_id": "DRN-01",
                "camera_id": "CAM-EO-01",
            },
            {
                "frame_id": "FRM-MID",
                "timestamp": "2026-12-15T10:02:00Z",
                "description": "Person pacing outside restricted gate.",
                "object_category": "person",
                "activity": "pacing_outside_gate",
                "zone": "restricted_gate",
                "drone_id": "DRN-01",
                "camera_id": "CAM-EO-01",
            },
        ],
    )
    EventMemoryService(temp_db).process_uncorrelated()
    with temp_db.transaction() as conn:
        event = EventRepository.list_all(conn)[0]
        assert event.first_seen == datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)
        assert event.last_seen == datetime(2026, 12, 15, 10, 4, tzinfo=timezone.utc)
        assert event.observation_count == 3


def test_missing_and_partial_telemetry_do_not_break_correlation(
    temp_db: DatabaseManager,
) -> None:
    _ingest_custom_frames(
        temp_db,
        frames=[
            {
                "frame_id": "FRM-M1",
                "timestamp": "2026-12-15T10:00:00Z",
                "description": "Dark sedan moving slowly along parking.",
                "object_category": "vehicle",
                "activity": "slow_transit",
                "zone": "parking",
                "telemetry_id": None,
                "drone_id": "DRN-01",
            },
            {
                "frame_id": "FRM-M2",
                "timestamp": "2026-12-15T10:03:00Z",
                "description": "Dark sedan moving slowly along parking.",
                "object_category": "vehicle",
                "activity": "slow_transit",
                "zone": "parking",
                "telemetry_id": "TEL-PART",
                "drone_id": "DRN-01",
            },
        ],
        telemetry=[
            {
                "telemetry_id": "TEL-PART",
                "timestamp": "2026-12-15T10:03:00Z",
                "altitude_m": None,
                "speed_mps": 0.0,
            }
        ],
    )
    report = EventMemoryService(temp_db).process_uncorrelated()
    assert report.events_created == 1
    assert report.observations_linked_existing == 1
    with temp_db.transaction() as conn:
        event = EventRepository.list_all(conn)[0]
        assert event.telemetry_ids == ["TEL-PART"]


def test_conflicting_observation_creates_uncertain_split_event(
    temp_db: DatabaseManager,
) -> None:
    _ingest_custom_frames(
        temp_db,
        [
            {
                "frame_id": "FRM-C1",
                "timestamp": "2026-12-15T10:00:00Z",
                "description": "Dark sedan at main gate.",
                "object_category": "vehicle",
                "activity": "slow_approach",
                "zone": "main_gate",
                "drone_id": "DRN-01",
            },
            {
                "frame_id": "FRM-C2",
                "timestamp": "2026-12-15T10:01:00Z",
                "description": "Glare obscures vehicle; conflicting direction.",
                "object_category": "vehicle",
                "activity": "conflicting_direction",
                "zone": "main_gate",
                "drone_id": "DRN-01",
                "metadata": {"quality_flag": "conflicting"},
            },
        ],
    )
    report = EventMemoryService(temp_db).process_uncorrelated()
    assert report.events_created == 2
    assert report.observations_uncertain_split == 1


def test_lifecycle_valid_and_invalid_transitions() -> None:
    mgr = EventLifecycleManager(LifecyclePolicy(archive_after_seconds=600))
    t0 = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)
    event = Event(
        event_id="EVT-LC",
        start_timestamp=t0,
        end_timestamp=t0,
        first_seen=t0,
        last_seen=t0,
        zone=ZoneId.MAIN_GATE,
        object_category=ObjectCategory.PERSON,
        summary="Lifecycle test.",
        status=EventStatus.OBSERVED,
    )

    with pytest.raises(InvalidLifecycleTransitionError):
        mgr.apply_transition(event, EventStatus.ESCALATED, "bad", "skip monitoring")
    with pytest.raises(InvalidLifecycleTransitionError):
        mgr.apply_transition(event, EventStatus.RESOLVED, "bad", "skip monitoring")
    with pytest.raises(InvalidLifecycleTransitionError):
        mgr.apply_transition(event, EventStatus.ARCHIVED, "bad", "skip to archived")

    mgr.apply_transition(event, EventStatus.MONITORING, "rule", "to monitoring", transitioned_at=t0)
    mgr.apply_transition(event, EventStatus.ESCALATED, "rule", "to escalated", transitioned_at=t0)
    with pytest.raises(InvalidLifecycleTransitionError):
        mgr.apply_transition(event, EventStatus.ARCHIVED, "bad", "skip resolved")
    mgr.apply_transition(event, EventStatus.RESOLVED, "explicit_departure_evidence", "departed", transitioned_at=t0)

    # Not yet eligible for archival
    assert mgr.evaluate_archival(event, t0 + timedelta(seconds=300)) is None
    # Eligible after retention window
    tr = mgr.evaluate_archival(event, t0 + timedelta(seconds=600))
    assert tr is not None
    assert event.status == EventStatus.ARCHIVED


def test_resolution_requires_explicit_departure_evidence(
    temp_db: DatabaseManager,
) -> None:
    _ingest_custom_frames(
        temp_db,
        [
            {
                "frame_id": "FRM-D1",
                "timestamp": "2026-12-15T10:00:00Z",
                "description": "Person standing near restricted gate.",
                "object_category": "person",
                "activity": "standing_near_gate",
                "zone": "restricted_gate",
                "drone_id": "DRN-01",
            },
            {
                "frame_id": "FRM-D2",
                "timestamp": "2026-12-15T10:02:00Z",
                "description": "Person moving away from restricted gate.",
                "object_category": "person",
                "activity": "moving_away",
                "zone": "restricted_gate",
                "drone_id": "DRN-01",
            },
        ],
    )
    service = EventMemoryService(temp_db)
    report = service.process_uncorrelated(
        archive_reference_time=datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)
    )
    assert report.events_archived == 1

    with temp_db.transaction() as conn:
        event = EventRepository.list_all(conn)[0]
        assert event.status == EventStatus.ARCHIVED
        transitions = EventLifecycleTransitionRepository.list_for_event(
            conn, event.event_id
        )
        assert [t["to_status"] for t in transitions] == [
            "observed",
            "monitoring",
            "resolved",
            "archived",
        ]


def test_full_dataset_processing_is_idempotent_and_preserves_evidence(
    temp_db: DatabaseManager, settings
) -> None:
    IngestionPipeline(temp_db).run(
        frames_path=settings.frames_dataset_path,
        telemetry_path=settings.telemetry_dataset_path,
    )
    service = EventMemoryService(temp_db)
    first = service.process_uncorrelated()
    second = service.process_uncorrelated()

    assert first.observations_considered == 128
    assert second.observations_considered == 0
    assert second.events_created == 0
    assert second.observations_linked_existing == 0

    assert temp_db.count_rows("event_observations") == 128
    assert temp_db.count_rows("correlation_decisions") == 128
    assert temp_db.count_rows("events") == first.events_created
    assert temp_db.count_rows("event_lifecycle_transitions") == first.lifecycle_transitions_recorded

    with temp_db.transaction() as conn:
        for ev in EventRepository.list_all(conn):
            links = EventObservationRepository.list_for_event(conn, ev.event_id)
            decisions = CorrelationDecisionRepository.list_for_event(conn, ev.event_id)
            assert len(links) == ev.observation_count
            assert len(decisions) == ev.observation_count
