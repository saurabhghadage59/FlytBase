"""Comprehensive Stage 3 tests: SPS, ECS, evidence bundles, and alert engine."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from sentinel.app.config import OperatingScheduleConfig, get_zone_config
from sentinel.app.ingestion import IngestionPipeline
from sentinel.app.intelligence import EventMemoryService, ObservationContext
from sentinel.app.schemas import (
    Event,
    EventStatus,
    ObjectCategory,
    ObservationQuality,
    TelemetryStatus,
    ZoneId,
)
from sentinel.app.scoring import (
    AlertRuleEngine,
    ECSCalculator,
    SPSCalculator,
    SPSPolicy,
    ScoringAndAlertService,
    SeverityBand,
)
from sentinel.app.storage import DatabaseManager


def _make_event(
    event_id: str,
    zone: ZoneId,
    start: datetime,
    duration_s: int = 0,
    category: ObjectCategory | None = ObjectCategory.PERSON,
) -> Event:
    end = start + timedelta(seconds=duration_s)
    return Event(
        event_id=event_id,
        start_timestamp=start,
        end_timestamp=end,
        first_seen=start,
        last_seen=end,
        zone=zone,
        object_category=category,
        summary="Test scoring event.",
        status=EventStatus.MONITORING,
        observation_count=1,
    )


def _make_obs(
    obs_id: str,
    frame_id: str,
    ts: datetime,
    zone: ZoneId,
    activity: str = "standing_near_gate",
    category: ObjectCategory | None = ObjectCategory.PERSON,
    quality: ObservationQuality = ObservationQuality.COMPLETE,
    tel_status: TelemetryStatus = TelemetryStatus.PRESENT,
    tel_id: str | None = "TEL-0001",
    description: str = "Person near gate.",
    speed_mps: float | None = 1.0,
    altitude_m: float | None = 25.0,
) -> ObservationContext:
    return ObservationContext(
        observation_id=obs_id,
        frame_id=frame_id,
        timestamp=ts,
        zone=zone,
        object_category=category,
        activity=activity,
        quality=quality,
        telemetry_status=tel_status,
        telemetry_id=tel_id,
        frame_description=description,
        speed_mps=speed_mps,
        altitude_m=altitude_m,
    )


def test_sps_weighted_formula_persistence_zone_and_time_risk() -> None:
    schedule = OperatingScheduleConfig(operating_start_hour=6, operating_end_hour=20, restricted_start_hour=20, restricted_end_hour=6)
    calc = SPSCalculator(SPSPolicy(), schedule)
    t0 = datetime(2026, 12, 15, 22, 0, tzinfo=timezone.utc)  # restricted hours
    event = _make_event("EVT-S1", ZoneId.CONTROL_ROOM_EXTERIOR, t0, duration_s=300)
    obs = [
        _make_obs("O1", "F1", t0, ZoneId.CONTROL_ROOM_EXTERIOR, "standing_near_gate"),
        _make_obs("O2", "F2", t0 + timedelta(seconds=150), ZoneId.CONTROL_ROOM_EXTERIOR, "pacing_outside_gate"),
        _make_obs("O3", "F3", t0 + timedelta(seconds=300), ZoneId.CONTROL_ROOM_EXTERIOR, "lingering_near_doorway"),
    ]
    res = calc.calculate(event, obs)

    assert res.persistence == 100.0
    assert res.zone_sensitivity == pytest.approx(
        get_zone_config(ZoneId.CONTROL_ROOM_EXTERIOR).sensitivity * 100.0
    )
    assert res.time_risk == 100.0
    assert res.repetition == 60.0  # 3 / 5 * 100
    assert res.movement_anomaly == 40.0  # M1_restricted_zone_lingering
    expected = round(0.30 * 100 + 0.25 * 95 + 0.20 * 100 + 0.15 * 60 + 0.10 * 40, 2)
    assert res.sps == expected
    assert res.severity_band == SeverityBand.HIGH


def test_sps_missing_telemetry_is_not_classified_as_anomalous() -> None:
    calc = SPSCalculator()
    t0 = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)  # normal operating hours
    event = _make_event("EVT-MT", ZoneId.PARKING, t0, duration_s=0)
    obs = [
        _make_obs(
            "O1",
            "F1",
            t0,
            ZoneId.PARKING,
            activity="walking_across",
            tel_status=TelemetryStatus.MISSING,
            tel_id=None,
            speed_mps=None,
            altitude_m=None,
        )
    ]
    res = calc.calculate(event, obs)
    assert res.movement_anomaly == 0.0
    assert res.movement_rules_triggered == []
    assert res.time_risk == 10.0
    assert res.severity_band == SeverityBand.NORMAL


def test_sps_deduplicates_repeated_observation_ids() -> None:
    calc = SPSCalculator()
    t0 = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)
    event = _make_event("EVT-DUP", ZoneId.PARKING, t0, duration_s=0)
    o = _make_obs("O1", "F1", t0, ZoneId.PARKING, activity="walking_across")
    res_single = calc.calculate(event, [o])
    res_dup = calc.calculate(event, [o, o, o])
    assert res_single.repetition == res_dup.repetition == 20.0
    assert res_single.sps == res_dup.sps


def test_severity_band_thresholds() -> None:
    policy = SPSPolicy()
    assert policy.classify_band(0.0) == SeverityBand.NORMAL
    assert policy.classify_band(24.9) == SeverityBand.NORMAL
    assert policy.classify_band(25.0) == SeverityBand.WATCH
    assert policy.classify_band(49.9) == SeverityBand.WATCH
    assert policy.classify_band(50.0) == SeverityBand.ELEVATED
    assert policy.classify_band(74.9) == SeverityBand.ELEVATED
    assert policy.classify_band(75.0) == SeverityBand.HIGH
    assert policy.classify_band(100.0) == SeverityBand.HIGH


def test_ecs_independent_weighted_calculation_and_quality_penalty() -> None:
    calc = ECSCalculator()
    t0 = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)
    event = _make_event("EVT-E1", ZoneId.MAIN_GATE, t0, duration_s=60, category=ObjectCategory.VEHICLE)
    good_obs = [
        _make_obs("O1", "F1", t0, ZoneId.MAIN_GATE, category=ObjectCategory.VEHICLE, description="Dark sedan."),
        _make_obs("O2", "F2", t0 + timedelta(seconds=60), ZoneId.MAIN_GATE, category=ObjectCategory.VEHICLE, description="Dark sedan."),
    ]
    bad_obs = [
        _make_obs(
            "O3",
            "F3",
            t0,
            ZoneId.MAIN_GATE,
            category=ObjectCategory.VEHICLE,
            quality=ObservationQuality.CONFLICTING,
            tel_status=TelemetryStatus.MISSING,
            tel_id=None,
            description="Glare obscures outline.",
        ),
    ]
    good = calc.calculate(event, good_obs)
    bad = calc.calculate(event, bad_obs)
    assert good.observation_quality == 100.0
    assert good.consistency == 100.0
    assert good.timestamp_telemetry == 100.0
    assert good.structured_evidence == 100.0
    assert good.ecs == 100.0

    assert bad.observation_quality == 20.0
    assert bad.consistency == 20.0
    assert bad.timestamp_telemetry == 40.0  # valid timestamp, missing telemetry
    assert bad.ecs < 40.0
    assert any("conflicting" in lim.lower() for lim in bad.limitations)
    assert any("telemetry missing" in lim.lower() for lim in bad.limitations)


def test_ecs_zero_observations_handles_invalid_missing_evidence() -> None:
    calc = ECSCalculator()
    t0 = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)
    event = _make_event("EVT-EMPTY", ZoneId.MAIN_GATE, t0)
    res = calc.calculate(event, [])
    assert res.ecs == 0.0
    assert res.limitations


def test_high_sps_low_ecs_triggers_rule_d_review_needed() -> None:
    t0 = datetime(2026, 12, 15, 22, 30, tzinfo=timezone.utc)  # restricted hours
    event = _make_event("EVT-HL", ZoneId.CONTROL_ROOM_EXTERIOR, t0, duration_s=300)
    obs = [
        _make_obs(
            f"O{i}",
            f"F{i}",
            t0 + timedelta(seconds=i * 60),
            ZoneId.CONTROL_ROOM_EXTERIOR,
            activity="standing_near_gate",
            quality=ObservationQuality.CONFLICTING,
            tel_status=TelemetryStatus.MISSING,
            tel_id=None,
        )
        for i in range(6)
    ]
    sps_res = SPSCalculator().calculate(event, obs)
    ecs_res = ECSCalculator().calculate(event, obs)
    assert sps_res.sps >= 75.0
    assert ecs_res.ecs < 50.0

    evals = {e.rule_id: e for e in AlertRuleEngine().evaluate(event, obs, sps_res, ecs_res)}
    assert evals["RULE_A_HIGH_SPS_RESTRICTED_ZONE"].triggered is True
    assert evals["RULE_D_HIGH_SPS_LOW_ECS_REVIEW"].triggered is True
    assert evals["RULE_E_INCOMPLETE_EVIDENCE_LIMITATION"].triggered is True


def test_full_dataset_scoring_idempotency_and_deduplication(
    temp_db: DatabaseManager, settings
) -> None:
    IngestionPipeline(temp_db).run(
        frames_path=settings.frames_dataset_path,
        telemetry_path=settings.telemetry_dataset_path,
    )
    EventMemoryService(temp_db).process_uncorrelated()
    service = ScoringAndAlertService(temp_db)

    first = service.run()
    second = service.run()

    assert first.events_scored == 118
    assert first.evidence_bundles_saved == 118
    assert first.rule_evaluations_recorded == 118 * 7
    assert first.alerts_created >= 1
    assert first.alerts_deduplicated_updated == 0

    # Re-running within dedup window updates existing alerts instead of duplicating
    assert second.events_scored == 118
    assert second.alerts_created == 0
    assert second.alerts_deduplicated_updated == first.alerts_created
    assert temp_db.count_rows("alerts") == first.alerts_created
    assert temp_db.count_rows("event_scores") == 118
    assert temp_db.count_rows("evidence_bundles") == 118


def test_rule_b_brief_pass_through_does_not_fire() -> None:
    """Brief pass-through (2 frames 1s apart, single visit) must not trigger RULE_B."""
    t0 = datetime(2026, 12, 15, 22, 30, tzinfo=timezone.utc)
    event = _make_event("EVT-PASS", ZoneId.MAIN_GATE, t0, duration_s=1)
    obs = [
        _make_obs("O1", "F1", t0, ZoneId.MAIN_GATE, activity="visual_detection"),
        _make_obs("O2", "F2", t0 + timedelta(seconds=1), ZoneId.MAIN_GATE, activity="visual_detection"),
    ]
    sps_res = SPSCalculator().calculate(event, obs)
    ecs_res = ECSCalculator().calculate(event, obs)
    evals = {e.rule_id: e for e in AlertRuleEngine().evaluate(event, obs, sps_res, ecs_res)}
    assert evals["RULE_B_REPEATED_RESTRICTED_HOURS"].triggered is False


def test_rule_b_one_long_stay_does_not_fire() -> None:
    """One continuous stay (many frames 1s apart, zero absence gap) is 1 visit, not a repeat."""
    t0 = datetime(2026, 12, 15, 22, 30, tzinfo=timezone.utc)
    event = _make_event("EVT-STAY", ZoneId.MAIN_GATE, t0, duration_s=12)
    obs = [
        _make_obs(
            f"O{i}",
            f"F{i}",
            t0 + timedelta(seconds=i),
            ZoneId.MAIN_GATE,
            activity="visual_detection",
        )
        for i in range(13)
    ]
    sps_res = SPSCalculator().calculate(event, obs)
    ecs_res = ECSCalculator().calculate(event, obs)
    evals = {e.rule_id: e for e in AlertRuleEngine().evaluate(event, obs, sps_res, ecs_res)}
    assert evals["RULE_B_REPEATED_RESTRICTED_HOURS"].triggered is False


def test_rule_b_true_return_after_gap_fires() -> None:
    """Object leaves zone and returns after >= repeat_absence_gap_seconds -> RULE_B fires."""
    t0 = datetime(2026, 12, 15, 22, 30, tzinfo=timezone.utc)
    event = _make_event("EVT-RET", ZoneId.MAIN_GATE, t0, duration_s=15)
    obs = [
        _make_obs("O1", "F1", t0, ZoneId.MAIN_GATE, activity="visual_detection"),
        _make_obs("O2", "F2", t0 + timedelta(seconds=1), ZoneId.MAIN_GATE, activity="departing_site"),
        _make_obs("O3", "F3", t0 + timedelta(seconds=12), ZoneId.MAIN_GATE, activity="visual_detection"),
        _make_obs("O4", "F4", t0 + timedelta(seconds=13), ZoneId.MAIN_GATE, activity="visual_detection"),
    ]
    sps_res = SPSCalculator().calculate(event, obs)
    ecs_res = ECSCalculator().calculate(event, obs)
    evals = {e.rule_id: e for e in AlertRuleEngine().evaluate(event, obs, sps_res, ecs_res)}
    assert evals["RULE_B_REPEATED_RESTRICTED_HOURS"].triggered is True


def test_rule_b_track_id_switch_or_loss_is_not_a_repeat() -> None:
    """Lost or switched track ID alone (uncertain continuity) must not trigger RULE_B."""
    t0 = datetime(2026, 12, 15, 22, 30, tzinfo=timezone.utc)
    event = _make_event("EVT-SW", ZoneId.MAIN_GATE, t0, duration_s=10)
    event.metadata["uncertain_track_continuity"] = True
    event.metadata["visit_status"] = "uncertain"
    obs = [
        _make_obs("O1", "F1", t0, ZoneId.MAIN_GATE, activity="visual_detection"),
        _make_obs("O2", "F2", t0 + timedelta(seconds=10), ZoneId.MAIN_GATE, activity="visual_detection"),
    ]
    sps_res = SPSCalculator().calculate(event, obs)
    ecs_res = ECSCalculator().calculate(event, obs)
    evals = {e.rule_id: e for e in AlertRuleEngine().evaluate(event, obs, sps_res, ecs_res)}
    assert evals["RULE_B_REPEATED_RESTRICTED_HOURS"].triggered is False


def test_one_alert_per_event_lists_all_fired_rules(temp_db: DatabaseManager) -> None:
    """ScoringAndAlertService produces at most one alert per event, listing all fired rules."""
    t0 = datetime(2026, 12, 15, 22, 30, tzinfo=timezone.utc)
    event = _make_event("EVT-MULTI-RULE", ZoneId.CONTROL_ROOM_EXTERIOR, t0, duration_s=300)
    obs = [
        _make_obs(
            f"O{i}",
            f"F{i}",
            t0 + timedelta(seconds=i * 60),
            ZoneId.CONTROL_ROOM_EXTERIOR,
            activity="standing_near_gate",
            quality=ObservationQuality.CONFLICTING,
            tel_status=TelemetryStatus.MISSING,
            tel_id=None,
        )
        for i in range(6)
    ]
    temp_db.initialize()
    import json
    from sentinel.app.schemas import Frame, Observation
    from sentinel.app.storage import EventObservationRepository, EventRepository, FrameRepository, ObservationRepository

    with temp_db.transaction() as conn:
        EventRepository.insert_if_absent(conn, event)
        for o in obs:
            FrameRepository.insert_if_absent(
                conn,
                Frame(
                    frame_id=o.frame_id,
                    timestamp=o.timestamp,
                    description=o.frame_description,
                    object_category=o.object_category,
                    activity=o.activity,
                    zone=o.zone,
                ),
            )
            ObservationRepository.insert_if_absent(
                conn,
                Observation(
                    observation_id=o.observation_id,
                    frame_id=o.frame_id,
                    timestamp=o.timestamp,
                    zone=o.zone,
                    object_category=o.object_category,
                    activity=o.activity,
                    telemetry_status=o.telemetry_status,
                    quality=o.quality,
                ),
            )

            EventObservationRepository.link_if_absent(
                conn,
                observation_id=o.observation_id,
                event_id=event.event_id,
                frame_id=o.frame_id,
                link_type="correlated",
                rationale="test",
                match_strength=1.0,
                linked_at=t0,
            )

    res = ScoringAndAlertService(temp_db).run()
    assert res.alerts_created == 1
    assert temp_db.count_rows("alerts") == 1
    with temp_db.transaction() as conn:
        row = conn.execute("SELECT * FROM alerts WHERE event_id = ?;", (event.event_id,)).fetchone()
        meta = json.loads(row["metadata_json"])
        fired = meta["triggered_rules"]
        assert "RULE_A_HIGH_SPS_RESTRICTED_ZONE" in fired
        assert "RULE_D_HIGH_SPS_LOW_ECS_REVIEW" in fired
        assert "RULE_E_INCOMPLETE_EVIDENCE_LIMITATION" in fired
