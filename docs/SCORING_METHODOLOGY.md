# Scoring Methodology (Stage 3)

All scores are deterministic, rule-based, normalized to `[0, 100]`, and computed without LLMs, external APIs, GPUs, or trained ML models. **All weights and thresholds are initial prototype hypotheses, not universal security standards.**

## 1. Security Pressure Score (SPS)

$$\text{SPS} = 0.30P + 0.25Z + 0.20T + 0.15R + 0.10M$$

Implemented in `sentinel/app/scoring/sps.py` (`SPSCalculator`).

| Factor | Weight | Normalization Rule |
| --- | ---: | --- |
| **P — Persistence** | `0.30` | Linear `0s → 0`, `≥ 300s → 100` using actual event `first_seen` and `last_seen`. |
| **Z — Zone sensitivity** | `0.25` | `sensitivity * 100` read directly from authoritative `ZONE_REGISTRY` in `config.py`. Never duplicated. |
| **T — Time risk** | `0.20` | Normal operating hours: `10`; outside operating hours: `50`; restricted hours: `100`. Uses timezone-aware timestamps and `OperatingScheduleConfig.timezone_name` (via `ZoneInfo`). |
| **R — Repetition** | `0.15` | Unique observation count within `900s` capped at `5` (`count / 5 * 100`). Duplicate IDs are deduplicated before counting. |
| **M — Movement anomaly** | `0.10` | Explicit deterministic rules (capped at `100`). Missing telemetry is **never** treated as anomalous. |

### Movement Anomaly Rules (`M`)

- `M1_restricted_zone_lingering` (`+40`): restricted zone + activity in `{standing_near_gate, pacing_outside_gate, lingering_near_doorway, stationary_observation}`.
- `M2_after_hours_boundary_activity` (`+35`): restricted hours + activity in `{walking_along_fence, stopped_after_hours, standing_after_hours, crossing_apron}`.
- `M3_slow_approach_pattern` (`+25`): activity in `{slow_approach, slow_transit, perimeter_pass, rear_lane_transit}`.
- `M4_telemetry_speed_altitude_shift` (`+25`): when `≥ 2` valid telemetry readings exist and `Δspeed ≥ 5.0 m/s` or `Δaltitude ≥ 15.0 m`.

### SPS Severity Bands (Configurable Hypotheses)

| SPS Range | Band | Meaning |
| --- | --- | --- |
| `0–24` | `NORMAL` | Routine activity |
| `25–49` | `WATCH` | Activity worth monitoring |
| `50–74` | `ELEVATED` | Operator notification recommended |
| `75–100` | `HIGH` | Immediate operator review recommended |

---

## 2. Evidence Confidence Score (ECS)

$$\text{ECS} = 0.40V + 0.30C + 0.20T + 0.10Q$$

Implemented in `sentinel/app/scoring/ecs.py` (`ECSCalculator`).

**ECS is completely independent of SPS.** It measures evidence quality and completeness — **never** the probability that a person is dangerous or that an incident occurred.

| Factor | Weight | Deterministic Rule |
| --- | ---: | --- |
| **V — Observation quality** | `0.40` | Mean across unique observations: `complete = 100`, `incomplete = 40`, `conflicting = 20`. |
| **C — Consistency** | `0.30` | Single-observation baseline: `75` (`complete`), `45` (`incomplete`), `20` (`conflicting`). Multi-observation starts at `100` and deducts for multi-zone (`-25`), category mismatch (`-30`), ambiguous activity (`-25`), conflicting quality (`-30`), or explicit descriptor disagreement (`-25`). |
| **T — Timestamp & telemetry** | `0.20` | `40%` valid timezone-aware timestamps + `60%` telemetry completeness (`present = 1.0`, `partial = 0.5`, `missing = 0.0`). Missing telemetry lowers `T` without invalidating the observation. |
| **Q — Structured evidence** | `0.10` | Fraction of 6 canonical fields present: `frame_id`, `observation_id`, event timestamps (`first_seen`/`last_seen`), `object_category`, `zone`, `activity`. |
