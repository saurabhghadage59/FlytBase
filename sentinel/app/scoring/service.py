"""Transactional, idempotent Stage 3 scoring and alert persistence service."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from sentinel.app.config import OperatingScheduleConfig
from sentinel.app.intelligence.memory import _row_to_context
from sentinel.app.intelligence.policy import ObservationContext
from sentinel.app.scoring.alerts import AlertRuleEngine
from sentinel.app.scoring.ecs import ECSCalculator
from sentinel.app.scoring.evidence import build_evidence_bundle
from sentinel.app.scoring.policy import AlertRulePolicy, ECSPolicy, SPSPolicy
from sentinel.app.scoring.sps import SPSCalculator
from sentinel.app.storage import DatabaseManager, EventRepository

logger = logging.getLogger("sentinel.scoring.service")


class ScoringRunReport(BaseModel):
    """Summary returned after running Stage 3 scoring and alert evaluation."""

    events_scored: int = 0
    evidence_bundles_saved: int = 0
    rule_evaluations_recorded: int = 0
    alerts_created: int = 0
    alerts_deduplicated_updated: int = 0
    alerts_by_rule: dict[str, int] = Field(default_factory=dict)
    severity_distribution: dict[str, int] = Field(default_factory=dict)


def _fetch_observations_for_event(
    conn: Any, event_id: str
) -> list[ObservationContext]:
    """Load all unique observations linked to ``event_id`` with frame/telemetry context."""
    rows = conn.execute(
        """
        SELECT
            o.observation_id,
            o.frame_id,
            o.timestamp AS obs_timestamp,
            o.zone,
            o.object_category,
            o.activity,
            o.detector_confidence,
            o.telemetry_status,
            o.quality,
            o.source_ref,
            o.metadata_json AS obs_metadata_json,
            f.description AS frame_description,
            f.telemetry_id,
            f.drone_id,
            f.camera_id,
            f.sequence_index,
            f.metadata_json AS frame_metadata_json,
            t.latitude AS tel_latitude,
            t.longitude AS tel_longitude,
            t.altitude_m AS tel_altitude_m,
            t.heading_deg AS tel_heading_deg,
            t.speed_mps AS tel_speed_mps,
            t.battery_pct AS tel_battery_pct
        FROM event_observations eo
        JOIN observations o ON o.observation_id = eo.observation_id
        JOIN frames f ON f.frame_id = o.frame_id
        LEFT JOIN telemetry t ON t.telemetry_id = f.telemetry_id
        WHERE eo.event_id = ?
        ORDER BY o.timestamp ASC, o.observation_id ASC;
        """,
        (event_id,),
    ).fetchall()
    return [_row_to_context(dict(row)) for row in rows]


class ScoringAndAlertService:
    """Runs SPS/ECS scoring, builds evidence bundles, and deduplicates alerts."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        sps_policy: SPSPolicy | None = None,
        ecs_policy: ECSPolicy | None = None,
        alert_policy: AlertRulePolicy | None = None,
        schedule: OperatingScheduleConfig | None = None,
    ) -> None:
        self.db_manager = db_manager
        self.schedule = schedule or OperatingScheduleConfig()
        self.sps_calc = SPSCalculator(sps_policy, self.schedule)
        self.ecs_calc = ECSCalculator(ecs_policy)
        self.alert_policy = alert_policy or AlertRulePolicy()
        self.alert_engine = AlertRuleEngine(self.alert_policy, self.schedule)

    def run(self) -> ScoringRunReport:
        """Score every event in SQLite, persist breakdowns/bundles, and manage alerts."""
        self.db_manager.initialize()
        report = ScoringRunReport()
        now_utc = datetime.now(timezone.utc)
        now_iso = now_utc.isoformat()

        with self.db_manager.transaction() as conn:
            events = EventRepository.list_all(conn)

            for event in events:
                obs_list = _fetch_observations_for_event(conn, event.event_id)
                sps_res = self.sps_calc.calculate(event, obs_list)
                ecs_res = self.ecs_calc.calculate(event, obs_list)
                bundle = build_evidence_bundle(
                    event, obs_list, sps_res, ecs_res, generated_at=now_utc
                )

                # Upsert event_scores
                conn.execute(
                    """
                    INSERT INTO event_scores (
                        event_id, sps, ecs, severity_band,
                        sps_persistence, sps_zone_sensitivity, sps_time_risk,
                        sps_repetition, sps_movement_anomaly,
                        ecs_observation_quality, ecs_consistency,
                        ecs_timestamp_telemetry, ecs_structured_evidence,
                        movement_rules_json, breakdown_json, scored_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(event_id) DO UPDATE SET
                        sps = excluded.sps,
                        ecs = excluded.ecs,
                        severity_band = excluded.severity_band,
                        sps_persistence = excluded.sps_persistence,
                        sps_zone_sensitivity = excluded.sps_zone_sensitivity,
                        sps_time_risk = excluded.sps_time_risk,
                        sps_repetition = excluded.sps_repetition,
                        sps_movement_anomaly = excluded.sps_movement_anomaly,
                        ecs_observation_quality = excluded.ecs_observation_quality,
                        ecs_consistency = excluded.ecs_consistency,
                        ecs_timestamp_telemetry = excluded.ecs_timestamp_telemetry,
                        ecs_structured_evidence = excluded.ecs_structured_evidence,
                        movement_rules_json = excluded.movement_rules_json,
                        breakdown_json = excluded.breakdown_json,
                        scored_at = excluded.scored_at;
                    """,
                    (
                        event.event_id,
                        sps_res.sps,
                        ecs_res.ecs,
                        sps_res.severity_band.value,
                        sps_res.persistence,
                        sps_res.zone_sensitivity,
                        sps_res.time_risk,
                        sps_res.repetition,
                        sps_res.movement_anomaly,
                        ecs_res.observation_quality,
                        ecs_res.consistency,
                        ecs_res.timestamp_telemetry,
                        ecs_res.structured_evidence,
                        json.dumps(sps_res.movement_rules_triggered, sort_keys=True),
                        json.dumps(
                            {
                                "sps_contributions": sps_res.contributions,
                                "sps_explanation": sps_res.explanation,
                                "ecs_contributions": ecs_res.contributions,
                                "ecs_explanation": ecs_res.explanation,
                                "limitations": ecs_res.limitations,
                            },
                            sort_keys=True,
                        ),
                        now_iso,
                    ),
                )
                report.events_scored += 1
                band_key = sps_res.severity_band.value
                report.severity_distribution[band_key] = (
                    report.severity_distribution.get(band_key, 0) + 1
                )

                # Upsert evidence bundle
                conn.execute(
                    """
                    INSERT INTO evidence_bundles (
                        bundle_id, event_id, bundle_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(event_id) DO UPDATE SET
                        bundle_json = excluded.bundle_json,
                        updated_at = excluded.updated_at;
                    """,
                    (
                        bundle.bundle_id,
                        event.event_id,
                        bundle.model_dump_json(),
                        now_iso,
                        now_iso,
                    ),
                )
                report.evidence_bundles_saved += 1

                # Evaluate alert rules A-E
                evaluations = self.alert_engine.evaluate(event, obs_list, sps_res, ecs_res)
                # Record all rule evaluations, then emit at most ONE alert per event
                # listing all triggered rules.
                triggered_rules = []
                for ev_res in evaluations:
                    conn.execute(
                        """
                        INSERT INTO alert_rule_evaluations (
                            event_id, rule_id, triggered, reason, sps, ecs, evaluated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(event_id, rule_id) DO UPDATE SET
                            triggered = excluded.triggered,
                            reason = excluded.reason,
                            sps = excluded.sps,
                            ecs = excluded.ecs,
                            evaluated_at = excluded.evaluated_at;
                        """,
                        (
                            event.event_id,
                            ev_res.rule_id,
                            1 if ev_res.triggered else 0,
                            ev_res.reason,
                            sps_res.sps,
                            ecs_res.ecs,
                            now_iso,
                        ),
                    )
                    report.rule_evaluations_recorded += 1
                    if ev_res.triggered and ev_res.severity is not None:
                        triggered_rules.append(ev_res)

                if triggered_rules:
                    sev_rank = {"high": 3, "medium": 2, "low": 1, "info": 0}
                    primary = max(
                        triggered_rules,
                        key=lambda r: sev_rank.get(r.severity.value if r.severity else "info", 0),
                    )
                    fired_ids = [r.rule_id for r in triggered_rules]
                    combined_reason = " | ".join(
                        f"[{r.rule_id}] {r.reason}" for r in triggered_rules
                    )
                    alert_title = (
                        event.metadata.get("event_story")
                        or primary.title
                        or primary.rule_id
                    )
                    alert_meta = json.dumps(
                        {
                            "observation_ids": bundle.observation_ids,
                            "telemetry_ids": bundle.telemetry_ids,
                            "limitations": bundle.limitations,
                            "identity_disclaimer": bundle.identity_disclaimer,
                            "triggered_rules": fired_ids,
                            "rule_reasons": {r.rule_id: r.reason for r in triggered_rules},
                            "event_story": event.metadata.get("event_story") or event.summary,
                            "classified_activity": event.metadata.get("classified_activity"),
                            "appearance_match_label": event.metadata.get("appearance_match_label"),
                        },
                        sort_keys=True,
                    )

                    # Deduplicate by event_id within dedup_window_seconds (one alert per event)
                    existing = conn.execute(
                        """
                        SELECT alert_id, created_at FROM alerts
                        WHERE event_id = ?
                        ORDER BY created_at DESC LIMIT 1;
                        """,
                        (event.event_id,),
                    ).fetchone()

                    should_update = False
                    if existing is not None:
                        existing_dt = datetime.fromisoformat(existing["created_at"]).astimezone(
                            timezone.utc
                        )
                        age_s = (now_utc - existing_dt).total_seconds()
                        if age_s <= self.alert_policy.dedup_window_seconds:
                            should_update = True

                    if should_update and existing is not None:
                        conn.execute(
                            """
                            UPDATE alerts
                            SET severity = ?,
                                title = ?,
                                rationale = ?,
                                evidence_frame_ids_json = ?,
                                metadata_json = ?,
                                rule_id = ?,
                                sps = ?,
                                ecs = ?,
                                band = ?,
                                recommended_action = ?,
                                bundle_id = ?,
                                updated_at = ?
                            WHERE alert_id = ?;
                            """,
                            (
                                primary.severity.value,
                                alert_title,
                                combined_reason,
                                json.dumps(bundle.frame_ids),
                                alert_meta,
                                primary.rule_id,
                                sps_res.sps,
                                ecs_res.ecs,
                                sps_res.severity_band.value,
                                primary.recommended_action,
                                bundle.bundle_id,
                                now_iso,
                                existing["alert_id"],
                            ),
                        )
                        report.alerts_deduplicated_updated += 1
                    else:
                        alert_id = f"ALT-{event.event_id}"
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO alerts (
                                alert_id, event_id, created_at, zone, severity,
                                status, title, rationale, evidence_frame_ids_json,
                                metadata_json, rule_id, sps, ecs, band,
                                recommended_action, bundle_id, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                            """,
                            (
                                alert_id,
                                event.event_id,
                                now_iso,
                                event.zone.value,
                                primary.severity.value,
                                "active",
                                primary.title or primary.rule_id,
                                combined_reason,
                                json.dumps(bundle.frame_ids),
                                alert_meta,
                                primary.rule_id,
                                sps_res.sps,
                                ecs_res.ecs,
                                sps_res.severity_band.value,
                                primary.recommended_action,
                                bundle.bundle_id,
                                now_iso,
                            ),
                        )
                        report.alerts_created += 1

                    for r in triggered_rules:
                        report.alerts_by_rule[r.rule_id] = (
                            report.alerts_by_rule.get(r.rule_id, 0) + 1
                        )

        logger.info(
            "Stage 3 scoring complete: events=%d bundles=%d alerts_created=%d alerts_dedup_updated=%d",
            report.events_scored,
            report.evidence_bundles_saved,
            report.alerts_created,
            report.alerts_deduplicated_updated,
        )
        return report
