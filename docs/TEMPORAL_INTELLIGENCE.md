# Temporal Intelligence Engine (Stage 2)

## Purpose

The Stage 2 temporal intelligence layer (`sentinel/app/intelligence/`) reads normalized observations from SQLite, deterministically evaluates whether each observation correlates with an active event, updates persistent event memory, and records every decision and lifecycle transition for auditability.

No Security Pressure Score (SPS), Evidence Confidence Score (ECS), ML matching, or LLM reasoning is used in Stage 2.

## Modules

| Module | Responsibility |
| --- | --- |
| `policy.py` | Explicit configurable `CorrelationPolicy`, `LifecyclePolicy`, `ObservationContext`, and deterministic activity-group compatibility helpers. |
| `correlation.py` | `TemporalCorrelationEngine` — read-only evaluation returning explainable `CorrelationDecision` objects. |
| `lifecycle.py` | `EventLifecycleManager` — strict directed state machine, completely separated from correlation. |
| `memory.py` | `EventMemoryService` — transactional SQLite orchestrator enforcing 1-to-1 observation linkage, out-of-order `first_seen`/`last_seen` bounds, and idempotent processing. |

## Correlation Policy & Window Configuration

Default `CorrelationPolicy` values (all configurable):

| Parameter | Default | Rationale |
| --- | ---: | --- |
| `correlation_window_seconds` | `900` (15 min) | Captures short drone patrol revisits and lingering activity without merging sightings hours apart. |
| `tight_continuity_seconds` | `300` (5 min) | Shorter continuity window where same-drone/same-camera observations provide stronger contextual linkage. |
| `require_zone_match` | `True` | Prevents merging same-category observations across different zones on weak evidence. |
| `require_corroborating_cue` | `True` | Same category + same zone + within window still requires matching genuinely stated attributes **or** tight same-sensor continuity. |
| `max_telemetry_distance_m` | `250.0` | Rejects linkage when valid GPS telemetry on both records exceeds 250 meters. |

## Deterministic Decision Rules

When evaluating an observation against active events (`status` not in `{resolved, archived, closed}`):

1. **Incomplete / conflicting quality guard:** Observations with `quality` in `{incomplete, conflicting}` never force-link to an existing event (`decision = "uncertain_split"`).
2. **Missing category guard:** Observations with `object_category = None` create a separate event rather than correlating by zone/time alone.
3. **Hard mismatches:** Different `object_category`, different `zone` (when `require_zone_match = True`), or `time_gap_s > correlation_window_seconds` reject the candidate.
4. **Activity compatibility:** Incoming activity must match the event's existing activity group(s) or an explicitly allowed pair (e.g., `vehicle_patrol -> departure`, `restricted_presence -> departure`).
5. **Explicit attribute consistency:** Coarse descriptors (e.g., `"dark sedan"`, `"white utility van"`) are extracted **only** when explicitly present in factual frame text. Any conflict rejects the candidate; absent attributes are never invented.
6. **Telemetry proximity:** Evaluated only when both records have valid lat/lon coordinates. Missing or partial telemetry never crashes or blocks correlation.
7. **Corroboration requirement:** Same category + same zone + within window alone is **insufficient** to merge unless corroborated by matching explicit attributes **or** tight same-sensor continuity (`<= 300s`).
8. **Non-identity disclaimer:** Every `linked_existing` decision records `identity_claim: "none_contextual_correlation_only"`.

## Out-of-Order & Duplicate Handling

- Observations are queried ordered by `(timestamp ASC, observation_id ASC)` without mutating or deleting historical `frames` rows.
- `first_seen = min(existing_first_seen, obs.timestamp)` and `last_seen = max(existing_last_seen, obs.timestamp)` ensure exact temporal bounds regardless of upload order.
- `event_observations` uses `observation_id` as `PRIMARY KEY` and `correlation_decisions` enforces `UNIQUE (observation_id)`, preventing duplicate linkage or multi-event attachment.
- Re-running `EventMemoryService.process_uncorrelated()` on an already processed database processes `0` observations and creates `0` duplicates.
