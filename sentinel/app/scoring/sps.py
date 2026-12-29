"""Deterministic Security Pressure Score (SPS) calculator (Stage 3).

Formula:
    ``SPS = 0.30*P + 0.25*Z + 0.20*T + 0.15*R + 0.10*M``

Zone sensitivities are read exclusively from the authoritative Stage 1
``ZONE_REGISTRY``. Missing telemetry is never penalized as anomalous movement.
"""

from __future__ import annotations

from datetime import timezone
from typing import Any

from pydantic import BaseModel, Field

from sentinel.app.config import OperatingScheduleConfig, get_zone_config
from sentinel.app.intelligence.policy import ObservationContext
from sentinel.app.scoring.policy import SPSPolicy, SeverityBand


RESTRICTED_LINGERING_ACTIVITIES: frozenset[str] = frozenset(
    {
        "standing_near_gate",
        "pacing_outside_gate",
        "lingering_near_doorway",
        "stationary_observation",
    }
)

AFTER_HOURS_BOUNDARY_ACTIVITIES: frozenset[str] = frozenset(
    {
        "walking_along_fence",
        "stopped_after_hours",
        "standing_after_hours",
        "crossing_apron",
    }
)

SLOW_APPROACH_ACTIVITIES: frozenset[str] = frozenset(
    {
        "slow_approach",
        "slow_transit",
        "perimeter_pass",
        "rear_lane_transit",
    }
)


class SPSResult(BaseModel):
    """Normalized SPS score and full factor-level explanation."""

    sps: float = Field(..., ge=0.0, le=100.0)
    severity_band: SeverityBand
    persistence: float = Field(..., ge=0.0, le=100.0)
    zone_sensitivity: float = Field(..., ge=0.0, le=100.0)
    time_risk: float = Field(..., ge=0.0, le=100.0)
    repetition: float = Field(..., ge=0.0, le=100.0)
    movement_anomaly: float = Field(..., ge=0.0, le=100.0)
    movement_rules_triggered: list[str] = Field(default_factory=list)
    contributions: dict[str, float] = Field(default_factory=dict)
    explanation: list[str] = Field(default_factory=list)


def _clamp_100(value: float) -> float:
    return round(max(0.0, min(100.0, value)), 2)


class SPSCalculator:
    """Computes transparent, rule-based Security Pressure Scores."""

    def __init__(
        self,
        policy: SPSPolicy | None = None,
        schedule: OperatingScheduleConfig | None = None,
    ) -> None:
        self.policy = policy or SPSPolicy()
        self.schedule = schedule or OperatingScheduleConfig()

    def calculate(
        self,
        event: Any,
        observations: list[ObservationContext],
    ) -> SPSResult:
        """Compute SPS and factor breakdown for an event and its unique observations."""
        unique_obs = list({obs.observation_id: obs for obs in observations}.values())
        unique_obs.sort(key=lambda o: (o.timestamp, o.observation_id))

        explanation: list[str] = []

        # 3.1 Persistence (P): linear 0..300s -> 0..100 from event first_seen/last_seen
        first_seen = (event.first_seen or event.start_timestamp).astimezone(timezone.utc)
        last_seen = (event.last_seen or event.end_timestamp or first_seen).astimezone(
            timezone.utc
        )
        duration_s = max(0.0, (last_seen - first_seen).total_seconds())
        p_score = _clamp_100((duration_s / self.policy.persistence_cap_seconds) * 100.0)
        explanation.append(
            f"Persistence (P={p_score:.2f}): event duration {int(duration_s)}s "
            f"(cap={int(self.policy.persistence_cap_seconds)}s)."
        )

        # 3.2 Zone sensitivity (Z): exclusively from authoritative ZONE_REGISTRY
        zone_cfg = get_zone_config(event.zone)
        z_score = _clamp_100(zone_cfg.sensitivity * 100.0)
        explanation.append(
            f"Zone sensitivity (Z={z_score:.2f}): zone '{zone_cfg.zone_id.value}' "
            f"sensitivity={zone_cfg.sensitivity:.2f} from authoritative ZONE_REGISTRY."
        )

        # 3.3 Time risk (T): worst-case across observations in event
        t_score = self.policy.time_risk_operating
        time_label = "operating_hours"
        if unique_obs:
            for obs in unique_obs:
                if self.schedule.is_restricted_hour(obs.timestamp):
                    t_score = self.policy.time_risk_restricted
                    time_label = "restricted_hours"
                    break
                if not self.schedule.is_operating_hour(obs.timestamp):
                    t_score = max(t_score, self.policy.time_risk_outside_operating)
                    time_label = "outside_operating_hours"
        elif self.schedule.is_restricted_hour(first_seen):
            t_score = self.policy.time_risk_restricted
            time_label = "restricted_hours"
        elif not self.schedule.is_operating_hour(first_seen):
            t_score = self.policy.time_risk_outside_operating
            time_label = "outside_operating_hours"

        t_score = _clamp_100(t_score)
        explanation.append(
            f"Time risk (T={t_score:.2f}): classified as '{time_label}' "
            f"(timezone={self.schedule.timezone_name})."
        )

        # 3.4 Repetition (R): unique observations within repetition window
        window_count = 0
        if unique_obs:
            anchor_end = unique_obs[-1].timestamp
            window_count = sum(
                1
                for obs in unique_obs
                if (anchor_end - obs.timestamp).total_seconds()
                <= self.policy.repetition_window_seconds
            )
        r_score = _clamp_100((window_count / self.policy.repetition_cap_count) * 100.0)
        explanation.append(
            f"Repetition (R={r_score:.2f}): {window_count} unique observation(s) "
            f"within {int(self.policy.repetition_window_seconds)}s "
            f"(cap={self.policy.repetition_cap_count})."
        )

        # 3.5 Movement anomaly (M): explicit deterministic rules; missing telemetry != anomaly
        movement_rules: list[str] = []
        m_raw = 0.0
        activities = {obs.activity.strip().lower() for obs in unique_obs}

        if zone_cfg.is_restricted and (activities & RESTRICTED_LINGERING_ACTIVITIES):
            m_raw += 40.0
            movement_rules.append("M1_restricted_zone_lingering")

        if time_label == "restricted_hours" and (
            activities & AFTER_HOURS_BOUNDARY_ACTIVITIES
        ):
            m_raw += 35.0
            movement_rules.append("M2_after_hours_boundary_activity")

        if activities & SLOW_APPROACH_ACTIVITIES:
            m_raw += 25.0
            movement_rules.append("M3_slow_approach_pattern")

        # Telemetry speed/altitude shift ONLY when >= 2 valid readings exist
        valid_speeds = [obs.speed_mps for obs in unique_obs if obs.speed_mps is not None]
        valid_alts = [obs.altitude_m for obs in unique_obs if obs.altitude_m is not None]
        speed_shift = (
            len(valid_speeds) >= 2
            and (max(valid_speeds) - min(valid_speeds))
            >= self.policy.speed_delta_threshold_mps
        )
        alt_shift = (
            len(valid_alts) >= 2
            and (max(valid_alts) - min(valid_alts))
            >= self.policy.altitude_delta_threshold_m
        )
        if speed_shift or alt_shift:
            m_raw += 25.0
            movement_rules.append("M4_telemetry_speed_altitude_shift")

        m_score = _clamp_100(m_raw)
        explanation.append(
            f"Movement anomaly (M={m_score:.2f}): deterministic rules triggered="
            f"{movement_rules or ['none']}. Missing telemetry is never treated as anomalous."
        )

        # Weighted combination
        contributions = {
            "persistence": round(self.policy.weight_persistence * p_score, 2),
            "zone_sensitivity": round(self.policy.weight_zone * z_score, 2),
            "time_risk": round(self.policy.weight_time_risk * t_score, 2),
            "repetition": round(self.policy.weight_repetition * r_score, 2),
            "movement_anomaly": round(self.policy.weight_movement * m_score, 2),
        }
        sps = _clamp_100(sum(contributions.values()))
        band = self.policy.classify_band(sps)

        return SPSResult(
            sps=sps,
            severity_band=band,
            persistence=p_score,
            zone_sensitivity=z_score,
            time_risk=t_score,
            repetition=r_score,
            movement_anomaly=m_score,
            movement_rules_triggered=movement_rules,
            contributions=contributions,
            explanation=explanation,
        )
