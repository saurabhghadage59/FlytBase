"""Normalized 0-1 scoring view and plain-code LOG / VERIFY / ALERT outcomes.

No LLM decides alerts. Builds directly on the existing SPS/ECS calculators
and Rules A-E without modifying any existing formula or weight.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from sentinel.app.scoring.alerts import RuleEvaluation
from sentinel.app.scoring.ecs import ECSResult
from sentinel.app.scoring.sps import SPSResult
from sentinel.app.yaml_config import load_yaml_policy


class SecurityOutcome(str, Enum):
    """Three deterministic operational outcomes from reasoning."""

    LOG = "LOG"
    VERIFY = "VERIFY"
    ALERT = "ALERT"


class OutcomeDecision(BaseModel):
    """Normalized 0-1 SPS/ECS summary paired with deterministic outcome."""

    outcome: SecurityOutcome
    sps_norm: float = Field(..., ge=0.0, le=1.0)
    ecs_norm: float = Field(..., ge=0.0, le=1.0)
    needs_human_review: bool = False
    triggered_rules: list[str] = Field(default_factory=list)
    recommended_action: str
    rationale: str


def _load_outcome_thresholds() -> dict[str, float]:
    defaults = {
        "alert_sps_min": 0.50,
        "alert_ecs_min": 0.70,
        "high_sps_min": 0.75,
        "low_ecs_max": 0.50,
        "verify_sps_min": 0.35,
    }
    raw = load_yaml_policy().get("outcomes", {})
    if isinstance(raw, dict):
        for k, v in raw.items():
            if k in defaults:
                defaults[k] = float(v)
    return defaults


def classify_outcome(
    sps_result: SPSResult,
    ecs_result: ECSResult,
    rule_evaluations: list[RuleEvaluation],
) -> OutcomeDecision:
    """Classify an event into ``LOG``, ``VERIFY``, or ``ALERT`` (plain code only)."""
    cfg = _load_outcome_thresholds()
    sps_norm = round(max(0.0, min(1.0, sps_result.sps / 100.0)), 4)
    ecs_norm = round(max(0.0, min(1.0, ecs_result.ecs / 100.0)), 4)
    triggered = [r.rule_id for r in rule_evaluations if r.triggered]

    high_sps_rules = {
        "RULE_A_HIGH_SPS_RESTRICTED_ZONE",
        "RULE_B_REPEATED_RESTRICTED_HOURS",
        "RULE_C_ELEVATED_SPS_STRONG_EVIDENCE",
    }
    review_rules = {
        "RULE_D_HIGH_SPS_LOW_ECS_REVIEW",
        "RULE_E_INCOMPLETE_EVIDENCE_LIMITATION",
    }

    # Weak evidence or explicit review-needed rule -> VERIFY (inspect extra frames)
    if (
        (sps_norm >= cfg["verify_sps_min"] and ecs_norm < cfg["alert_ecs_min"])
        or (set(triggered) & review_rules)
    ):
        return OutcomeDecision(
            outcome=SecurityOutcome.VERIFY,
            sps_norm=sps_norm,
            ecs_norm=ecs_norm,
            needs_human_review=True,
            triggered_rules=triggered,
            recommended_action=(
                "Inspect extra adjacent frames and flag weak evidence for human review."
            ),
            rationale=(
                f"SPS={sps_norm:.2f}, ECS={ecs_norm:.2f}: evidence is weak/incomplete or "
                f"pressure is borderline; routed to VERIFY ({triggered or 'threshold'})."
            ),
        )

    # Strong evidence + elevated/high SPS or actionable rule -> ALERT
    if (
        (sps_norm >= cfg["alert_sps_min"] and ecs_norm >= cfg["alert_ecs_min"])
        or (set(triggered) & high_sps_rules)
    ):
        return OutcomeDecision(
            outcome=SecurityOutcome.ALERT,
            sps_norm=sps_norm,
            ecs_norm=ecs_norm,
            needs_human_review=True,
            triggered_rules=triggered,
            recommended_action=(
                "Review evidence bundle, annotated frames, and zone context; confirm whether response is needed."
            ),
            rationale=(
                f"SPS={sps_norm:.2f}, ECS={ecs_norm:.2f}: deterministic rules {triggered} "
                "triggered with sufficient supporting evidence."
            ),
        )

    # Otherwise routine low-pressure activity -> LOG
    return OutcomeDecision(
        outcome=SecurityOutcome.LOG,
        sps_norm=sps_norm,
        ecs_norm=ecs_norm,
        needs_human_review=False,
        triggered_rules=triggered,
        recommended_action="Log for historical audit trail; no operator action required.",
        rationale=(
            f"SPS={sps_norm:.2f} below alert/verify thresholds with no actionable rule triggered."
        ),
    )
