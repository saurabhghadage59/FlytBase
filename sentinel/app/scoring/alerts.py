"""Configurable, evidence-backed alert rule evaluation engine (Stage 3).

No autonomous security actions or drone control. Human operators remain
responsible for all decisions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sentinel.app.config import OperatingScheduleConfig, ZoneId, get_zone_config
from sentinel.app.intelligence.activity import classify_event_activity_and_story
from sentinel.app.intelligence.policy import DEFAULT_DEPARTURE_ACTIVITIES, ObservationContext
from sentinel.app.yaml_config import load_activity_policy_from_yaml
from sentinel.app.schemas.common import AlertSeverity, ObjectCategory, ObservationQuality
from sentinel.app.scoring.ecs import ECSResult
from sentinel.app.scoring.policy import AlertRulePolicy, SeverityBand
from sentinel.app.scoring.sps import SPSResult


@dataclass(frozen=True)
class RuleEvaluation:
    """Result of evaluating one deterministic alert rule against an event."""

    rule_id: str
    triggered: bool
    reason: str
    severity: AlertSeverity | None = None
    title: str | None = None
    recommended_action: str | None = None


class AlertRuleEngine:
    """Evaluates alert rules A-E strictly from SPS, ECS, and stored evidence."""

    def __init__(
        self,
        policy: AlertRulePolicy | None = None,
        schedule: OperatingScheduleConfig | None = None,
    ) -> None:
        self.policy = policy or AlertRulePolicy()
        self.schedule = schedule or OperatingScheduleConfig()

    def evaluate(
        self,
        event: Any,
        observations: list[ObservationContext],
        sps_result: SPSResult,
        ecs_result: ECSResult,
    ) -> list[RuleEvaluation]:
        """Evaluate rules A through E deterministically and return all outcomes."""
        zone_cfg = get_zone_config(event.zone)
        is_restricted_zone = zone_cfg.is_restricted
        any_restricted_hours = any(
            self.schedule.is_restricted_hour(obs.timestamp) for obs in observations
        )
        is_person_or_vehicle = event.object_category in {
            ObjectCategory.PERSON,
            ObjectCategory.VEHICLE,
        }
        non_wildlife = is_person_or_vehicle
        has_incomplete_or_conflicting = any(
            obs.quality in {ObservationQuality.INCOMPLETE, ObservationQuality.CONFLICTING}
            for obs in observations
        )
        has_missing_telemetry = any(
            obs.telemetry_status.value == "missing" for obs in observations
        )

        cat_label = event.object_category.value if event.object_category else "unclassified"
        act_policy = load_activity_policy_from_yaml()
        assess = classify_event_activity_and_story(
            event, observations, policy=act_policy, zone_cfg=zone_cfg
        )
        passing_by_suppressed = (
            assess.activity == "passing_by" and not is_restricted_zone
        )
        results: list[RuleEvaluation] = []

        # Rule A: High SPS activity in restricted zones
        a_hit = (
            is_person_or_vehicle
            and not passing_by_suppressed
            and sps_result.severity_band == SeverityBand.HIGH
            and is_restricted_zone
        )
        results.append(
            RuleEvaluation(
                rule_id="RULE_A_HIGH_SPS_RESTRICTED_ZONE",
                triggered=a_hit,
                reason=(
                    f"SPS={sps_result.sps:.2f} ({sps_result.severity_band.value}) in "
                    f"restricted zone '{event.zone.value}'."
                    if a_hit
                    else "Condition not met (requires HIGH SPS in a restricted zone)."
                ),
                severity=AlertSeverity.HIGH if a_hit else None,
                title=(
                    f"High security pressure near {zone_cfg.display_name} ({cat_label})"
                    if a_hit
                    else None
                ),
                recommended_action=(
                    "Immediate human operator review of supporting frames and zone feed."
                    if a_hit
                    else None
                ),
            )
        )

        # Rule B: Repeated activity during restricted hours
        # A repeat requires the object to have left the zone (departure or
        # absence gap >= repeat_absence_gap_seconds) and returned. A lost or
        # changed track ID alone (uncertain continuity) is NOT a repeat.
        ev_meta = getattr(event, "metadata", {}) or {}
        is_uncertain_track = bool(
            ev_meta.get("uncertain_track_continuity")
            or ev_meta.get("visit_status") == "uncertain"
        )
        sorted_obs = sorted(observations, key=lambda o: o.timestamp)
        visit_count = 0
        if sorted_obs and not is_uncertain_track:
            visit_count = 1
            for prev_obs, curr_obs in zip(sorted_obs, sorted_obs[1:]):
                gap_s = (curr_obs.timestamp - prev_obs.timestamp).total_seconds()
                if (
                    prev_obs.activity in DEFAULT_DEPARTURE_ACTIVITIES
                    or gap_s >= self.policy.repeat_absence_gap_seconds
                ):
                    visit_count += 1

        b_hit = (
            not passing_by_suppressed
            and any_restricted_hours
            and non_wildlife
            and not is_uncertain_track
            and visit_count >= self.policy.repeat_min_visits
        )
        results.append(
            RuleEvaluation(
                rule_id="RULE_B_REPEATED_RESTRICTED_HOURS",
                triggered=b_hit,
                reason=(
                    f"{visit_count} confirmed visit(s) of '{cat_label}' after >= "
                    f"{self.policy.repeat_absence_gap_seconds:.0f}s absence/departure during "
                    f"restricted hours in zone '{event.zone.value}'."
                    if b_hit
                    else (
                        "Track continuity uncertain (lost/changed ID is not a repeat)."
                        if is_uncertain_track
                        else "Condition not met (requires >=2 visits separated by absence gap/departure in restricted hours)."
                    )
                ),
                severity=AlertSeverity.HIGH if sps_result.sps >= self.policy.high_sps_threshold else AlertSeverity.MEDIUM,
                title=(
                    f"Repeated restricted-hours activity at {zone_cfg.display_name} ({cat_label})"
                    if b_hit
                    else None
                ),
                recommended_action=(
                    "Operator review of after-hours timeline and telemetry context."
                    if b_hit
                    else None
                ),
            )
        )

        # Rule C: Elevated SPS with sufficiently strong evidence
        c_hit = (
            is_person_or_vehicle
            and not passing_by_suppressed
            and sps_result.sps >= self.policy.elevated_sps_threshold
            and ecs_result.ecs >= self.policy.strong_ecs_threshold
        )
        results.append(
            RuleEvaluation(
                rule_id="RULE_C_ELEVATED_SPS_STRONG_EVIDENCE",
                triggered=c_hit,
                reason=(
                    f"SPS={sps_result.sps:.2f} (>= {self.policy.elevated_sps_threshold}) "
                    f"with strong ECS={ecs_result.ecs:.2f} (>= {self.policy.strong_ecs_threshold})."
                    if c_hit
                    else "Condition not met (requires elevated SPS and strong ECS)."
                ),
                severity=AlertSeverity.HIGH if sps_result.sps >= self.policy.high_sps_threshold else AlertSeverity.MEDIUM,
                title=(
                    f"Elevated pressure with strong evidence at {zone_cfg.display_name}"
                    if c_hit
                    else None
                ),
                recommended_action=(
                    "Review evidence bundle and determine whether site verification is warranted."
                    if c_hit
                    else None
                ),
            )
        )

        # Rule D: High SPS but low ECS -> review-needed alert with explicit uncertainty
        d_hit = (
            is_person_or_vehicle
            and not passing_by_suppressed
            and sps_result.sps >= self.policy.high_sps_threshold
            and ecs_result.ecs < self.policy.low_ecs_threshold
        )
        results.append(
            RuleEvaluation(
                rule_id="RULE_D_HIGH_SPS_LOW_ECS_REVIEW",
                triggered=d_hit,
                reason=(
                    f"HIGH SPS={sps_result.sps:.2f} paired with LOW ECS={ecs_result.ecs:.2f} "
                    f"(< {self.policy.low_ecs_threshold}); uncertainty prevents reliable conclusion."
                    if d_hit
                    else "Condition not met (requires high SPS paired with low ECS)."
                ),
                severity=AlertSeverity.MEDIUM if d_hit else None,
                title=(
                    f"Review needed (high pressure, low evidence confidence) at {zone_cfg.display_name}"
                    if d_hit
                    else None
                ),
                recommended_action=(
                    "Manual operator verification required due to low evidence completeness; do not treat as confirmed threat."
                    if d_hit
                    else None
                ),
            )
        )

        # Rule E: Incomplete/conflicting evidence limitation record
        e_hit = (
            is_person_or_vehicle
            and not passing_by_suppressed
            and ecs_result.ecs < self.policy.low_ecs_threshold
            and (has_incomplete_or_conflicting or has_missing_telemetry)
        )
        results.append(
            RuleEvaluation(
                rule_id="RULE_E_INCOMPLETE_EVIDENCE_LIMITATION",
                triggered=e_hit,
                reason=(
                    f"ECS={ecs_result.ecs:.2f} (< {self.policy.low_ecs_threshold}) with "
                    f"incomplete/conflicting={has_incomplete_or_conflicting}, "
                    f"missing_telemetry={has_missing_telemetry}."
                    if e_hit
                    else "Condition not met (evidence above low-ECS threshold or no documented data gap)."
                ),
                severity=AlertSeverity.INFO if e_hit else None,
                title=(
                    f"Evidence limitation recorded at {zone_cfg.display_name}"
                    if e_hit
                    else None
                ),
                recommended_action=(
                    "Acknowledge evidence limitation; request clearer capture or telemetry check if relevant."
                    if e_hit
                    else None
                ),
            )
        )

        # Rule F: Loitering or wandering near a restricted gate/zone during restricted hours
        f_hit = (
            not passing_by_suppressed
            and non_wildlife
            and any_restricted_hours
            and (is_restricted_zone or event.zone == ZoneId.MAIN_GATE)
            and assess.activity in {"loitering", "wandering"}
        )
        results.append(
            RuleEvaluation(
                rule_id="RULE_F_RESTRICTED_LOITERING_WANDERING",
                triggered=f_hit,
                reason=(
                    f"Detected {assess.activity} at {zone_cfg.display_name} during restricted hours "
                    f"(dwell={int(round(assess.dwell_seconds))}s, dir_changes={assess.direction_changes})."
                    if f_hit
                    else "Condition not met (requires loitering or wandering near restricted gate during restricted hours)."
                ),
                severity=AlertSeverity.HIGH if f_hit else None,
                title=assess.story if f_hit else None,
                recommended_action=(
                    "Review supporting frames and verify loitering/wandering activity near restricted gate."
                    if f_hit
                    else None
                ),
            )
        )

        # Rule G: Confirmed entry into a restricted zone
        g_hit = (
            not passing_by_suppressed
            and non_wildlife
            and is_restricted_zone
            and assess.activity == "restricted_zone_entry"
        )
        results.append(
            RuleEvaluation(
                rule_id="RULE_G_RESTRICTED_ZONE_ENTRY",
                triggered=g_hit,
                reason=(
                    f"Non-wildlife entry detected inside restricted zone '{zone_cfg.display_name}'."
                    if g_hit
                    else "Condition not met (requires restricted-zone entry)."
                ),
                severity=AlertSeverity.HIGH if g_hit else None,
                title=assess.story if g_hit else None,
                recommended_action=(
                    "Verify authorized access for restricted zone entry using supporting frames."
                    if g_hit
                    else None
                ),
            )
        )

        return results
