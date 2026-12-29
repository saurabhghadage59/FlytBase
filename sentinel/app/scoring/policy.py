"""Configurable policies for Stage 3 SPS, ECS, and alert evaluation.

All weights and thresholds are initial prototype hypotheses, NOT validated
universal security standards. No LLM, external API, or ML model is used.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, model_validator


class SeverityBand(str, Enum):
    """SPS severity bands (prototype hypotheses)."""

    NORMAL = "NORMAL"
    WATCH = "WATCH"
    ELEVATED = "ELEVATED"
    HIGH = "HIGH"


class SPSPolicy(BaseModel):
    """Weights and normalization constants for Security Pressure Score (SPS).

    Formula: ``SPS = 0.30*P + 0.25*Z + 0.20*T + 0.15*R + 0.10*M``
    """

    weight_persistence: float = Field(default=0.30, ge=0.0, le=1.0)
    weight_zone: float = Field(default=0.25, ge=0.0, le=1.0)
    weight_time_risk: float = Field(default=0.20, ge=0.0, le=1.0)
    weight_repetition: float = Field(default=0.15, ge=0.0, le=1.0)
    weight_movement: float = Field(default=0.10, ge=0.0, le=1.0)

    persistence_cap_seconds: float = Field(default=300.0, gt=0.0)
    repetition_window_seconds: float = Field(default=900.0, gt=0.0)
    repetition_cap_count: int = Field(default=5, ge=1)

    time_risk_operating: float = Field(default=10.0, ge=0.0, le=100.0)
    time_risk_outside_operating: float = Field(default=50.0, ge=0.0, le=100.0)
    time_risk_restricted: float = Field(default=100.0, ge=0.0, le=100.0)

    speed_delta_threshold_mps: float = Field(default=5.0, gt=0.0)
    altitude_delta_threshold_m: float = Field(default=15.0, gt=0.0)

    watch_min: float = Field(default=25.0, ge=0.0, le=100.0)
    elevated_min: float = Field(default=50.0, ge=0.0, le=100.0)
    high_min: float = Field(default=75.0, ge=0.0, le=100.0)

    @model_validator(mode="after")
    def validate_weights_and_bands(self) -> SPSPolicy:
        """Ensure weights sum to 1.0 and band thresholds are strictly ordered."""
        total = (
            self.weight_persistence
            + self.weight_zone
            + self.weight_time_risk
            + self.weight_repetition
            + self.weight_movement
        )
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"SPS weights must sum to 1.0 (got {total:.4f}).")
        if not (self.watch_min < self.elevated_min < self.high_min):
            raise ValueError("Severity thresholds must satisfy watch < elevated < high.")
        return self

    def classify_band(self, sps: float) -> SeverityBand:
        """Map an SPS score in ``[0, 100]`` to its configured severity band."""
        if sps >= self.high_min:
            return SeverityBand.HIGH
        if sps >= self.elevated_min:
            return SeverityBand.ELEVATED
        if sps >= self.watch_min:
            return SeverityBand.WATCH
        return SeverityBand.NORMAL


class ECSPolicy(BaseModel):
    """Weights and thresholds for Evidence Confidence Score (ECS).

    Formula: ``ECS = 0.40*V + 0.30*C + 0.20*T + 0.10*Q``
    """

    weight_observation_quality: float = Field(default=0.40, ge=0.0, le=1.0)
    weight_consistency: float = Field(default=0.30, ge=0.0, le=1.0)
    weight_timestamp_telemetry: float = Field(default=0.20, ge=0.0, le=1.0)
    weight_structured_evidence: float = Field(default=0.10, ge=0.0, le=1.0)

    quality_complete_score: float = Field(default=100.0, ge=0.0, le=100.0)
    quality_incomplete_score: float = Field(default=40.0, ge=0.0, le=100.0)
    quality_conflicting_score: float = Field(default=20.0, ge=0.0, le=100.0)

    single_observation_consistency_baseline: float = Field(default=75.0, ge=0.0, le=100.0)
    timestamp_weight_within_t: float = Field(default=40.0, ge=0.0, le=100.0)
    telemetry_weight_within_t: float = Field(default=60.0, ge=0.0, le=100.0)

    @model_validator(mode="after")
    def validate_weights(self) -> ECSPolicy:
        """Ensure ECS weights sum to 1.0."""
        total = (
            self.weight_observation_quality
            + self.weight_consistency
            + self.weight_timestamp_telemetry
            + self.weight_structured_evidence
        )
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"ECS weights must sum to 1.0 (got {total:.4f}).")
        return self


class AlertRulePolicy(BaseModel):
    """Thresholds and deduplication policy for evidence-backed alert rules."""

    elevated_sps_threshold: float = Field(default=50.0, ge=0.0, le=100.0)
    high_sps_threshold: float = Field(default=75.0, ge=0.0, le=100.0)
    strong_ecs_threshold: float = Field(default=70.0, ge=0.0, le=100.0)
    low_ecs_threshold: float = Field(default=50.0, ge=0.0, le=100.0)
    repeated_restricted_hours_min_obs: int = Field(default=2, ge=1)
    repeat_absence_gap_seconds: float = Field(default=5.0, ge=1.0, le=3600.0)
    repeat_min_visits: int = Field(default=2, ge=2)
    dedup_window_seconds: int = Field(default=3600, ge=60, le=86400)
