# Sentinel — Stage 2 Implementation Report

**Stage:** 2 — Temporal Intelligence Engine, Observation Correlation, Event Memory, and Lifecycle  
**Status:** Complete (awaiting explicit approval before Stage 3)  
**Date:** 2026-12-28

---

## 1. Schema Changes & Backward-Compatible Migrations

Applied safely and idempotently in `sentinel/app/storage/database.py` without altering or deleting existing Stage 1 data:

1. **New optional/defaulted columns on `events`** (via `ALTER TABLE ... ADD COLUMN` only when absent):
   - `activity_summary`, `first_seen`, `last_seen`, `observation_count`, `telemetry_ids_json`, `correlation_rationale`, `created_at`, `updated_at`.
2. **Three new tables:**
   - `event_observations` (`observation_id` PK enforces strict 1-to-1 observation-to-event linkage; FKs to `observations`, `events`, `frames`).
   - `event_lifecycle_transitions` (immutable audit log of every lifecycle state transition with `from_status`, `to_status`, `trigger_rule`, `rationale`, `supporting_observation_id`, `transitioned_at`).
   - `correlation_decisions` (audit log per observation with `observation_id` UNIQUE FK, `event_id`, `decision`, optional `candidate_event_id`, `factors_json`, `rationale`, `decided_at`).
3. **New indexes:** `idx_event_observations_event_id`, `idx_event_observations_frame_id`, `idx_event_transitions_event_id`, `idx_event_transitions_to_status`, `idx_event_transitions_at`, `idx_correlation_decisions_event_id`, `idx_correlation_decisions_decision`.
4. **Backward-compatible `EventStatus` extension:** Added `OBSERVED` and `ARCHIVED` alongside existing `MONITORING`, `ESCALATED`, `RESOLVED`, and legacy Stage 1 aliases `OPEN`, `CLOSED`.

---

## 2. Actual Execution Output on Curated Synthetic Dataset

Executed `EventMemoryService(db).process_uncorrelated()` after Stage 1 ingestion (`128` unique observations, `118` telemetry records):

```json
{
  "observations_considered": 128,
  "events_created": 118,
  "events_updated": 0,
  "observations_linked_existing": 10,
  "observations_created_new": 106,
  "observations_uncertain_split": 12,
  "lifecycle_transitions_recorded": 158,
  "events_archived": 0
}
```

**Note on `events_updated: 0`:** In `EventMemoryService`, `events_updated` counts pre-existing events from *prior* runs that were updated; events created and updated within the same batch are counted in `events_created` (`10` of those `118` events received a second correlated observation within the same run).

**Final SQLite row counts:**
- `frames`: `128` | `telemetry`: `118` | `observations`: `128` | `ingestion_rejections`: `0`
- `events`: `118` (`observed`: `80`, `monitoring`: `36`, `resolved`: `2`)
- `event_observations`: `128`
- `correlation_decisions`: `128`
- `event_lifecycle_transitions`: `158`
- `alerts`: `0` (reserved for later stage)

**Idempotency re-run result:**
```json
{
  "observations_considered": 0,
  "events_created": 0,
  "events_updated": 0,
  "observations_linked_existing": 0,
  "observations_created_new": 0,
  "observations_uncertain_split": 0,
  "lifecycle_transitions_recorded": 0,
  "events_archived": 0
}
```

---

## 3. Concrete Event Walkthroughs (Actual Generated IDs)

### Walkthrough A — Repeated Vehicle Sightings with Explicit Departure
- **Event:** `EVT-0063` | **Zone:** `main_gate` | **Category:** `vehicle`
- **Frames:** `FRM-0077`, `FRM-0081` | **Telemetry:** `TEL-0077`, `TEL-0081`
- **Temporal Bounds:** `2026-12-15T13:00:00+00:00` → `2026-12-15T13:12:00+00:00` (gap `720s <= 900s`)
- **Explicit Attributes Matched:** `color_phrase="dark"`, `vehicle_type="sedan"` (present in both descriptions; no plate or vehicle ID invented).
- **Lifecycle Path:** `None → observed` (`initial_observation`) → `monitoring` (`repeated_observation_count`) → `resolved` (`explicit_departure_evidence`).
- A second matching sequence produced `EVT-0070` (`FRM-0085`, `FRM-0089`, `TEL-0085`, `TEL-0089`, `13:24:00Z → 13:36:00Z`, `status=resolved`).

### Walkthrough B — Person Observed Near Restricted Zone Across Multiple Frames
- **Event:** `EVT-0027` | **Zone:** `restricted_gate` | **Category:** `person`
- **Frames:** `FRM-0025`, `FRM-0026` | **Telemetry:** `TEL-0025`, `TEL-0026`
- **Temporal Bounds:** `2026-12-15T10:00:00+00:00` → `2026-12-15T10:02:00+00:00` (gap `120s <= 300s` tight continuity window).
- **Lifecycle Path:** `None → observed` (`initial_observation`) → `monitoring` (`restricted_zone_observation`).
- Correctly stayed in `monitoring` (did not jump to `escalated` because `escalation_min_observations_restricted_zone = 3` and `observation_count = 2`).
- Analogous `control_room_exterior` pair: `EVT-0029` (`FRM-0027`, `FRM-0028`, `10:04:00Z → 10:06:00Z`, `status=monitoring`).

### Walkthrough C — Similar Observations Kept Separate (Insufficient Identity Evidence)
1. **Cross-zone same category:** `OBS-FRM-0003` evaluated against candidate `EVT-0002` (`category_match=true`, `zone_match=false`, `time_gap_s=240.0`). Decision: **`created_new` (`EVT-0003`)**. Rationale: *"Same object category in different zone is insufficient without confirmed identity."*
2. **Same category & zone beyond window:** `OBS-FRM-0007` evaluated against candidate `EVT-0001` (`category_match=true`, `zone_match=true`, `time_gap_s=1440.0`, `window_s=900`). Decision: **`created_new` (`EVT-0007`)**. Rationale: *"Time gap (1440s) exceeds correlation window (900s)."*

---

## 4. Actual Pytest Output (Stage 1 Regression + Stage 2)

Command: `python -m pytest -v`

```text
============================= test session starts =============================
platform win32 -- Python 3.12.7, pytest-9.1.1, pluggy-1.6.0
collecting ... collected 37 items
...
tests/test_temporal_intelligence.py::test_first_observation_creates_new_event PASSED [ 70%]
tests/test_temporal_intelligence.py::test_sufficiently_matching_observations_link_and_escalate PASSED [ 72%]
tests/test_temporal_intelligence.py::test_same_category_and_zone_without_corroboration_stay_separate PASSED [ 75%]
tests/test_temporal_intelligence.py::test_same_category_different_zone_stays_separate PASSED [ 78%]
tests/test_temporal_intelligence.py::test_conflicting_descriptors_do_not_force_merge PASSED [ 81%]
tests/test_temporal_intelligence.py::test_extract_explicit_attributes_does_not_invent_absent_values PASSED [ 83%]
tests/test_temporal_intelligence.py::test_out_of_order_timestamps_compute_exact_first_and_last_seen PASSED [ 86%]
tests/test_temporal_intelligence.py::test_missing_and_partial_telemetry_do_not_break_correlation PASSED [ 89%]
tests/test_temporal_intelligence.py::test_conflicting_observation_creates_uncertain_split_event PASSED [ 91%]
tests/test_temporal_intelligence.py::test_lifecycle_valid_and_invalid_transitions PASSED [ 94%]
tests/test_temporal_intelligence.py::test_resolution_requires_explicit_departure_evidence PASSED [ 97%]
tests/test_temporal_intelligence.py::test_full_dataset_processing_is_idempotent_and_preserves_evidence PASSED [100%]

============================= 37 passed in 1.04s ==============================
```

All 25 Stage 1 tests and all 12 Stage 2 test functions passed with zero failures.

---

## 5. Errors Encountered and Fixes

- During manual CLI inspection, two inline `python -c` commands failed due to Windows PowerShell 5.1 quote stripping. Fixed by running a temporary scratch inspection script with `$env:PYTHONPATH="."`.
- No application runtime or test failures occurred.

---

## 6. Status Matrix

- **Implemented and verified:**
  - Backward-compatible SQLite migration & 3 new audit/association tables (`event_observations`, `event_lifecycle_transitions`, `correlation_decisions`).
  - Deterministic, explainable `TemporalCorrelationEngine` with non-identity guarantees.
  - Separate `EventLifecycleManager` enforcing `OBSERVED → MONITORING → ESCALATED → RESOLVED → ARCHIVED` with invalid-transition rejection.
  - Persistent idempotent `EventMemoryService` handling out-of-order timestamps, duplicates, missing/partial telemetry, and conflicting/incomplete observations.
  - 37 passing pytest tests (Stage 1 regression + Stage 2 suite).
- **Assumed or configured:**
  - `correlation_window_seconds = 900`, `tight_continuity_seconds = 300`, `archive_after_seconds = 3600`, and zone sensitivities from `ZONE_REGISTRY` are configurable prototype assumptions.
- **Not implemented (strictly excluded per Stage 2 scope):**
  - Security Pressure Score (SPS), Evidence Confidence Score (ECS), alert scoring/prioritization, LLM integration, natural-language analyst, Streamlit dashboard, real video processing, external drone APIs, identity recognition, autonomous security actions.

---

## 7. Known Limitations

- Coarse text-attribute extraction (`VEHICLE_DESCRIPTOR_RE`) matches only explicit color + vehicle-type phrases present in synthetic text; real video ingestion will need structured detector metadata.
- Strict same-zone policy intentionally favors false splits over false merges when cross-zone sightings lack confirmed identity.
- Standard `sqlite3` is used without SQLCipher native encryption at rest (same limitation documented in Stage 1).

**Stopping here and awaiting explicit approval before proceeding to Stage 3.**
