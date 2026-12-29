"""Separate held-out 10-scenario evaluation (kept strictly apart from original 25)."""

from __future__ import annotations

import json
import os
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
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    return {"tp": tp, "fp": fp, "fn_missed_alerts": fn, "precision": round(p, 4), "recall": round(r, 4)}


def main() -> None:
    scenarios = json.loads(
        (PROJECT_ROOT / "data" / "eval" / "scenarios_heldout_10.json").read_text(encoding="utf-8")
    )
    schedule = OperatingScheduleConfig()
    sps_calc = SPSCalculator(schedule=schedule)
    ecs_calc = ECSCalculator()
    alert_engine = AlertRuleEngine(schedule=schedule)

    labels, base_preds, alert_only, with_verify = [], [], [], []
    llm_mode = "real_llm" if os.getenv("SENTINEL_LLM_API_KEY", "").strip() else "deterministic_single_frame_proxy"

    for sc in scenarios:
        ts = datetime.fromisoformat(sc["timestamp"].replace("Z", "+00:00")).astimezone(timezone.utc)
        zone = ZoneId(sc["zone"])
        cat = ObjectCategory(sc["category"]) if sc["category"] else None
        count = int(sc["count"])
        duration_s = int(sc["duration_s"])
        step = duration_s / max(1, count - 1) if count > 1 else 0.0
        quality = ObservationQuality(sc["quality"])
        tel_status = TelemetryStatus(sc["telemetry"])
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
        sps_res = sps_calc.calculate(event, obs_list)
        ecs_res = ecs_calc.calculate(event, obs_list)
        evals = alert_engine.evaluate(event, obs_list, sps_res, ecs_res)
        outcome = classify_outcome(sps_res, ecs_res, evals)

        y = sc["label"] == "alert"
        labels.append(y)
        base_preds.append((cat is not None) and (schedule.is_restricted_hour(obs_list[0].timestamp) or zone in {ZoneId.RESTRICTED_GATE, ZoneId.CONTROL_ROOM_EXTERIOR}))
        alert_only.append(outcome.outcome == SecurityOutcome.ALERT)
        with_verify.append(outcome.outcome in {SecurityOutcome.ALERT, SecurityOutcome.VERIFY})

    out = {
        "dataset": "heldout_10",
        "baseline_mode": llm_mode,
        "scenario_count": len(scenarios),
        "positive_alerts": sum(labels),
        "tricky_negatives": len(labels) - sum(labels),
        "single_frame_baseline": _metrics(base_preds, labels),
        "rules_plus_memory_alert_only": _metrics(alert_only, labels),
        "rules_plus_memory_plus_verify": _metrics(with_verify, labels),
    }
    (PROJECT_ROOT / "data" / "eval" / "eval_heldout_10_results.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
