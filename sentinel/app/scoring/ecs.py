"""Deterministic Evidence Confidence Score (ECS) calculator (Stage 3).

Formula:
    ``ECS = 0.40*V + 0.30*C + 0.20*T + 0.10*Q``

ECS measures evidence quality and completeness — NEVER the probability that
a person is dangerous or that an incident definitely occurred.
Completely independent of SPS.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from sentinel.app.intelligence.correlation import extract_explicit_attributes
from sentinel.app.intelligence.policy import ObservationContext, classify_activity_group
from sentinel.app.schemas.common import ObservationQuality, TelemetryStatus
from sentinel.app.scoring.policy import ECSPolicy


class ECSResult(BaseModel):
    """Normalized ECS score and factor-level explanation."""

    ecs: float = Field(..., ge=0.0, le=100.0)
    observation_quality: float = Field(..., ge=0.0, le=100.0)
    consistency: float = Field(..., ge=0.0, le=100.0)
    timestamp_telemetry: float = Field(..., ge=0.0, le=100.0)
    structured_evidence: float = Field(..., ge=0.0, le=100.0)
    contributions: dict[str, float] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    explanation: list[str] = Field(default_factory=list)


def _clamp_100(value: float) -> float:
    return round(max(0.0, min(100.0, value)), 2)


class ECSCalculator:
    """Computes independent, explainable Evidence Confidence Scores."""

    def __init__(self, policy: ECSPolicy | None = None) -> None:
        self.policy = policy or ECSPolicy()

    def calculate(
        self,
        event: Any,
        observations: list[ObservationContext],
    ) -> ECSResult:
        """Compute ECS and explicit evidence limitations for an event."""
        unique_obs = list({obs.observation_id: obs for obs in observations}.values())
        limitations: list[str] = []
        explanation: list[str] = []

        if not unique_obs:
            limitations.append("No linked observations available for event scoring.")
            return ECSResult(
                ecs=0.0,
                observation_quality=0.0,
                consistency=0.0,
                timestamp_telemetry=0.0,
                structured_evidence=0.0,
                contributions={
                    "observation_quality": 0.0,
                    "consistency": 0.0,
                    "timestamp_telemetry": 0.0,
                    "structured_evidence": 0.0,
                },
                limitations=limitations,
                explanation=["Event has zero linked observations; ECS set to 0.0."],
            )

        # V: Observation quality (Stage 1 quality flags)
        quality_scores: list[float] = []
        incomplete_count = 0
        conflicting_count = 0
        for obs in unique_obs:
            if obs.quality == ObservationQuality.COMPLETE:
                quality_scores.append(self.policy.quality_complete_score)
            elif obs.quality == ObservationQuality.INCOMPLETE:
                quality_scores.append(self.policy.quality_incomplete_score)
                incomplete_count += 1
            else:
                quality_scores.append(self.policy.quality_conflicting_score)
                conflicting_count += 1

        v_score = _clamp_100(sum(quality_scores) / len(quality_scores))
        if incomplete_count:
            limitations.append(f"{incomplete_count} observation(s) flagged incomplete.")
        if conflicting_count:
            limitations.append(f"{conflicting_count} observation(s) flagged conflicting.")
        explanation.append(
            f"Observation quality (V={v_score:.2f}): complete={len(unique_obs) - incomplete_count - conflicting_count}, "
            f"incomplete={incomplete_count}, conflicting={conflicting_count}."
        )

        # C: Consistency across observations (zone, category, explicit descriptors, quality)
        if len(unique_obs) == 1:
            obs0 = unique_obs[0]
            if obs0.quality == ObservationQuality.CONFLICTING:
                c_score = 20.0
            elif obs0.quality == ObservationQuality.INCOMPLETE:
                c_score = 45.0
            else:
                c_score = self.policy.single_observation_consistency_baseline
            explanation.append(
                f"Consistency (C={c_score:.2f}): single-observation baseline "
                f"(quality={obs0.quality.value})."
            )
        else:
            c_raw = 100.0
            zones = {o.zone for o in unique_obs}
            cats = {o.object_category for o in unique_obs if o.object_category is not None}
            groups = {classify_activity_group(o.activity) for o in unique_obs}
            if len(zones) > 1:
                c_raw -= 25.0
                limitations.append("Observations span multiple zones.")
            if len(cats) > 1:
                c_raw -= 30.0
                limitations.append("Observations report differing object categories.")
            if "ambiguous" in groups:
                c_raw -= 25.0
            if conflicting_count > 0:
                c_raw -= 30.0

            # Check explicit attribute disagreements only when stated on both
            seen_attrs: dict[str, set[str]] = {}
            for obs in unique_obs:
                for k, v in extract_explicit_attributes(obs.frame_description).items():
                    seen_attrs.setdefault(k, set()).add(v)
            attr_conflicts = [k for k, vals in seen_attrs.items() if len(vals) > 1]
            if attr_conflicts:
                c_raw -= 25.0
                limitations.append(f"Conflicting explicit descriptors: {sorted(attr_conflicts)}.")

            c_score = _clamp_100(c_raw)
            explanation.append(
                f"Consistency (C={c_score:.2f}): evaluated across {len(unique_obs)} "
                f"observation(s); attr_conflicts={attr_conflicts or 'none'}."
            )

        # T: Timestamp validity and telemetry completeness
        valid_ts_count = sum(
            1
            for obs in unique_obs
            if obs.timestamp.tzinfo is not None and obs.timestamp.utcoffset() is not None
        )
        ts_fraction = valid_ts_count / len(unique_obs)

        tel_scores: list[float] = []
        missing_tel = 0
        partial_tel = 0
        for obs in unique_obs:
            if obs.telemetry_status == TelemetryStatus.PRESENT:
                tel_scores.append(1.0)
            elif obs.telemetry_status == TelemetryStatus.PARTIAL:
                tel_scores.append(0.5)
                partial_tel += 1
            else:
                tel_scores.append(0.0)
                missing_tel += 1
        tel_fraction = sum(tel_scores) / len(tel_scores)
        if missing_tel:
            limitations.append(
                f"Telemetry missing for {missing_tel} of {len(unique_obs)} observation(s)."
            )
        if partial_tel:
            limitations.append(
                f"Telemetry partial for {partial_tel} of {len(unique_obs)} observation(s)."
            )

        t_score = _clamp_100(
            self.policy.timestamp_weight_within_t * ts_fraction
            + self.policy.telemetry_weight_within_t * tel_fraction
        )
        explanation.append(
            f"Timestamp & telemetry completeness (T={t_score:.2f}): "
            f"valid_ts={valid_ts_count}/{len(unique_obs)}, "
            f"tel_present={len(unique_obs) - missing_tel - partial_tel}, "
            f"tel_partial={partial_tel}, tel_missing={missing_tel}."
        )

        # Q: Structured evidence completeness (6 canonical fields)
        field_checks = [
            all(bool(o.frame_id) for o in unique_obs),
            all(bool(o.observation_id) for o in unique_obs),
            event.first_seen is not None and event.last_seen is not None,
            event.object_category is not None,
            event.zone is not None,
            all(bool(o.activity) for o in unique_obs),
        ]
        if event.object_category is None:
            limitations.append("Object category is missing/unclassified.")
        q_score = _clamp_100((sum(1 for ok in field_checks if ok) / len(field_checks)) * 100.0)
        explanation.append(
            f"Structured evidence (Q={q_score:.2f}): "
            f"{sum(1 for ok in field_checks if ok)}/{len(field_checks)} required fields present."
        )

        contributions = {
            "observation_quality": round(self.policy.weight_observation_quality * v_score, 2),
            "consistency": round(self.policy.weight_consistency * c_score, 2),
            "timestamp_telemetry": round(self.policy.weight_timestamp_telemetry * t_score, 2),
            "structured_evidence": round(self.policy.weight_structured_evidence * q_score, 2),
        }
        ecs = _clamp_100(sum(contributions.values()))

        return ECSResult(
            ecs=ecs,
            observation_quality=v_score,
            consistency=c_score,
            timestamp_telemetry=t_score,
            structured_evidence=q_score,
            contributions=contributions,
            limitations=limitations,
            explanation=explanation,
        )
