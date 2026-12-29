"""Honest 25-scenario evaluation comparing:
1. Single-frame baseline proxy (no memory, no SPS/ECS rules; honestly labelled)
2. Rules + memory (outcome == ALERT)
3. Rules + memory + VERIFY (outcome in {ALERT, VERIFY})

Ground-truth labels are NEVER passed into the scoring engine.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

from sentinel.app.config import OperatingScheduleConfig, PROJECT_ROOT, ZoneId
from sentinel.app.intelligence import ObservationContext
from sentinel.app.schemas import (
    Event,
    EventStatus,
    ObjectCategory,
    ObservationQuality,
    TelemetryStatus,
)
from sentinel.app.scoring import AlertRuleEngine, ECSCalculator, SPSCalculator
from sentinel.app.scoring.outcomes import SecurityOutcome, classify_outcome


def _metrics(preds: list[bool], labels: list[bool]) -> dict[str, Any]:
    tp = sum(1 for p, y in zip(preds, labels) if p and y)
    fp = sum(1 for p, y in zip(preds, labels) if p and not y)
    fn = sum(1 for p, y in zip(preds, labels) if not p and y)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn_missed_alerts": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
    }


def main() -> None:
    scenarios = json.loads(
        (PROJECT_ROOT / "data" / "eval" / "scenarios_25.json").read_text(encoding="utf-8")
    )
    schedule = OperatingScheduleConfig()
    sps_calc = SPSCalculator(schedule=schedule)
    ecs_calc = ECSCalculator()
    alert_engine = AlertRuleEngine(schedule=schedule)

    labels: list[bool] = []
    baseline_preds: list[bool] = []
    rules_alert_only: list[bool] = []
    rules_with_verify: list[bool] = []

    details: list[dict[str, Any]] = []

    for sc in scenarios:
        ts = datetime.fromisoformat(sc["timestamp"].replace("Z", "+00:00")).astimezone(timezone.utc)
        zone = ZoneId(sc["zone"])
        cat = ObjectCategory(sc["category"]) if sc["category"] else None
        count = int(sc["count"])
        duration_s = int(sc["duration_s"])
        quality = ObservationQuality(sc["quality"])
        tel_status = TelemetryStatus(sc["telemetry"])
        step = duration_s / max(1, count - 1) if count > 1 else 0.0

        obs_list = [
            ObservationContext(
                observation_id=f"OBS-{sc['id']}-{i}",
                frame_id=f"FRM-{sc['id']}-{i}",
                timestamp=ts + timedelta(seconds=i * step),
                zone=zone,
                object_category=cat,
                activity=sc["activity"],
                quality=quality,
                telemetry_status=tel_status,
                telemetry_id=f"TEL-{sc['id']}-{i}" if tel_status == TelemetryStatus.PRESENT else None,
                frame_description=sc["description"],
                speed_mps=0.5 if tel_status == TelemetryStatus.PRESENT else None,
                altitude_m=25.0 if tel_status == TelemetryStatus.PRESENT else None,
            )
            for i in range(count)
        ]
        event = Event(
            event_id=f"EVT-{sc['id']}",
            start_timestamp=obs_list[0].timestamp,
            end_timestamp=obs_list[-1].timestamp,
            first_seen=obs_list[0].timestamp,
            last_seen=obs_list[-1].timestamp,
            zone=zone,
            object_category=cat,
            summary=sc["description"],
            status=EventStatus.MONITORING if count >= 2 else EventStatus.OBSERVED,
            observation_count=count,
            source_frame_ids=[o.frame_id for o in obs_list],
        )

        # 1. Single-frame naive baseline proxy (no temporal memory, no SPS/ECS rules):
        #    flags ANY non-empty single frame during restricted hours or restricted zone
        is_night = schedule.is_restricted_hour(obs_list[0].timestamp)
        is_restr_zone = zone in {ZoneId.RESTRICTED_GATE, ZoneId.CONTROL_ROOM_EXTERIOR}
        base_pred = (cat is not None) and (is_night or is_restr_zone)

        # 2 & 3. Actual Sentinel rules + memory (SPS/ECS + Rules A-E + Outcomes)
        sps_res = sps_calc.calculate(event, obs_list)
        ecs_res = ecs_calc.calculate(event, obs_list)
        evals = alert_engine.evaluate(event, obs_list, sps_res, ecs_res)
        outcome = classify_outcome(sps_res, ecs_res, evals)

        y_true = sc["label"] == "alert"
        labels.append(y_true)
        baseline_preds.append(base_pred)
        rules_alert_only.append(outcome.outcome == SecurityOutcome.ALERT)
        rules_with_verify.append(outcome.outcome in {SecurityOutcome.ALERT, SecurityOutcome.VERIFY})

        details.append(
            {
                "id": sc["id"],
                "label": sc["label"],
                "baseline": base_pred,
                "sps_0_1": outcome.sps_norm,
                "ecs_0_1": outcome.ecs_norm,
                "outcome": outcome.outcome.value,
                "triggered": outcome.triggered_rules,
            }
        )

    summary = {
        "scenario_count": len(scenarios),
        "positive_alerts": sum(labels),
        "tricky_negatives": len(labels) - sum(labels),
        "note": (
            "Single-frame baseline is a deterministic proxy (no API key required); "
            "it is NOT an external LLM call. Rules+Memory and Rules+Memory+VERIFY use "
            "Sentinel's exact production SPS/ECS and Rules A-E."
        ),
        "single_frame_baseline_proxy": _metrics(baseline_preds, labels),
        "rules_plus_memory_alert_only": _metrics(rules_alert_only, labels),
        "rules_plus_memory_plus_verify": _metrics(rules_with_verify, labels),
        "per_scenario": details,
    }
    out_path = PROJECT_ROOT / "data" / "eval" / "eval_25_results.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_scenario"}, indent=2))
    print("\nMissed / False-Positive breakdown:")
    for d in details:
        is_pos = d["label"] == "alert"
        if is_pos and d["outcome"] == "LOG":
            print("  MISSED (FN):", d)
        elif not is_pos and d["outcome"] != "LOG":
            print("  FLAGGED NEGATIVE (FP/VERIFY):", d)


if __name__ == "__main__":
    main()
