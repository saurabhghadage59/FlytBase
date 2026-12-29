# Sentinel — Stage 1 Implementation Report

**Stage:** 1 — Foundation, Data Contracts, Synthetic Dataset, and SQLite Persistence  
**Status:** Complete (awaiting explicit approval before Stage 2)  
**Date:** 2026-12-28

---

## 1. What Was Implemented

- **Centralized Configuration (`sentinel/app/config.py`):** Single authoritative `ZONE_REGISTRY` covering all six site zones (`main_gate`, `parking`, `warehouse`, `restricted_gate`, `perimeter`, `control_room_exterior`) with configurable prototype sensitivity values, `OperatingScheduleConfig` (operating hours `06:00–20:00 UTC`, restricted hours `20:00–06:00 UTC`), `IngestionConfig`, and environment-overridable portable `SentinelSettings`.
- **Logging (`sentinel/app/logging_config.py`):** Structured console logger using Python's `logging` module (no `print()` in application code).
- **Typed Data Contracts (`sentinel/app/schemas/`):** Pydantic v2 models for `Telemetry`, `Frame`, `Observation`, `Event`, and `Alert` with strict `extra="forbid"`, UTC timezone-aware timestamp normalization, safe identifier validation, numeric range checks, coordinate-pair validation, and explicit distinction between missing (`None`) and zero-valued (`0.0`) telemetry.
- **Curated Synthetic Dataset (`scripts/generate_dataset.py` & `data/`):** Deterministic dataset of `132` frame input records (`128` unique + `4` duplicate `frame_id` entries), `118` telemetry records, and strictly separated ground-truth scenario metadata covering all 9 required scenarios.
- **SQLite Persistence (`sentinel/app/storage/`):** `DatabaseManager` with idempotent schema creation, `PRAGMA foreign_keys = ON`, WAL mode, atomic transaction context manager, explicit `INSERT OR IGNORE` duplicate handling (`skip` policy), allow-listed row counting, and clean repository classes (`TelemetryRepository`, `FrameRepository`, `ObservationRepository`, `EventRepository`, `AlertRepository`, `IngestionRejectionRepository`).
- **Ingestion Pipeline (`sentinel/app/ingestion/`):** `DatasetLoader` and `IngestionPipeline` that load, validate, persist valid records, skip duplicates cleanly, record invalid payloads in `ingestion_rejections` without silent drops, derive normalized `Observation` records with accurate `telemetry_status` and `quality`, and return an `IngestionReport` with exact counts.
- **Tests (`tests/`):** 25 pytest tests using isolated temporary databases covering config, schemas, database constraints/indexes, dataset integrity/ground-truth separation, ingestion counts, invalid rejection auditing, and repeated-ingestion idempotency.
- **Documentation & Packaging:** `README.md`, `docs/DATA_CONTRACTS.md`, `docs/DATASET_DESIGN.md`, `docs/STAGE_1_REPORT.md`, `requirements.txt`, `pyproject.toml`, `.env.example`, `.gitignore`, and a non-root `Dockerfile`.

---

## 2. Final Folder Structure

```text
.
├── sentinel/
│   ├── __init__.py
│   └── app/
│       ├── __init__.py
│       ├── config.py
│       ├── logging_config.py
│       ├── schemas/
│       │   ├── __init__.py
│       │   ├── common.py
│       │   ├── telemetry.py
│       │   ├── frame.py
│       │   ├── observation.py
│       │   ├── event.py
│       │   └── alert.py
│       ├── ingestion/
│       │   ├── __init__.py
│       │   ├── loader.py
│       │   └── pipeline.py
│       ├── storage/
│       │   ├── __init__.py
│       │   ├── database.py
│       │   └── repositories.py
│       └── intelligence/
│           └── __init__.py
├── data/
│   ├── scenarios/
│   │   ├── frames.json
│   │   └── telemetry.json
│   └── ground_truth/
│       └── scenarios_ground_truth.json
├── scripts/
│   └── generate_dataset.py
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_config.py
│   ├── test_schemas.py
│   ├── test_database.py
│   ├── test_dataset.py
│   └── test_ingestion.py
├── docs/
│   ├── DATA_CONTRACTS.md
│   ├── DATASET_DESIGN.md
│   └── STAGE_1_REPORT.md
├── .env.example
├── .gitignore
├── Dockerfile
├── pyproject.toml
├── README.md
└── requirements.txt
```

**Note on workspace root:** All files were created directly in the opened workspace root with no nested project directory.

---

## 3. Data Model Summary

See [DATA_CONTRACTS.md](DATA_CONTRACTS.md) for full field tables.

- `Telemetry`: optional drone coordinates (paired lat/lon validation), altitude, heading, speed, battery, gimbal pitch; `None` = missing, `0.0` = valid measured zero.
- `Frame`: unique `frame_id`, UTC timestamp, factual description, optional `object_category`, activity, authoritative `zone`, optional `telemetry_id`, source metadata compatible with future video input.
- `Observation`: normalized 1:1 record per stored `Frame` with computed `telemetry_status` (`present`/`partial`/`missing`) and explicit `quality` (`complete`/`incomplete`/`conflicting`).
- `Event` & `Alert`: validated contracts ready for Stage 2; tables intentionally empty.

---

## 4. Dataset Counts and Scenario Distribution

| Scenario | Frame Records |
| --- | ---: |
| `normal_property_activity` | 24 |
| `person_near_restricted_zone` | 16 |
| `repeated_vehicle_sightings` | 18 |
| `restricted_hours_activity` | 18 |
| `person_or_vehicle_departure` | 14 |
| `missing_telemetry` | 14 |
| `out_of_order_timestamps` | 12 |
| `incomplete_or_conflicting_observations` | 12 |
| `duplicate_frames` | 4 |
| **Total frame input records** | **132** |

- Unique frame records: **128**
- Duplicate frame records: **4**
- Telemetry records: **118**
- Frames with `telemetry_id=null`: **10**
- Frames referencing partial telemetry (`altitude_m=null`, `heading_deg=null`): **4**

---

## 5. Database Tables and Indexes

**Tables (6):** `alerts`, `events`, `frames`, `ingestion_rejections`, `observations`, `telemetry`.

**Indexes (22):**
- `telemetry`: `idx_telemetry_timestamp`, `idx_telemetry_drone_id`
- `frames`: `idx_frames_timestamp`, `idx_frames_object_category`, `idx_frames_zone`, `idx_frames_telemetry_id`
- `observations`: `idx_observations_timestamp`, `idx_observations_object_category`, `idx_observations_zone`, `idx_observations_frame_id`, `idx_observations_telemetry_status`
- `events`: `idx_events_start_timestamp`, `idx_events_zone`, `idx_events_object_category`, `idx_events_status`
- `alerts`: `idx_alerts_created_at`, `idx_alerts_event_id`, `idx_alerts_zone`, `idx_alerts_severity`, `idx_alerts_status`
- `ingestion_rejections`: `idx_rejections_ingested_at`, `idx_rejections_record_type`

**Row counts after ingesting the curated dataset:**
- `telemetry`: `118`
- `frames`: `128`
- `observations`: `128`
- `events`: `0` (ready for Stage 2)
- `alerts`: `0` (ready for Stage 2)
- `ingestion_rejections`: `0` (tested with invalid records in `tests/test_ingestion.py`)

---

## 6. Ingestion Statistics (Actual Run)

```json
{
  "total_input_records": 132,
  "valid_records": 132,
  "stored_records": 128,
  "invalid_records": 0,
  "duplicate_records": 4,
  "missing_telemetry_records": 10,
  "partial_telemetry_records": 4,
  "observations_stored": 128,
  "telemetry_stats": {
    "total_input": 118,
    "valid": 118,
    "stored": 118,
    "invalid": 0,
    "duplicates": 0
  },
  "frame_stats": {
    "total_input": 132,
    "valid": 132,
    "stored": 128,
    "invalid": 0,
    "duplicates": 4
  },
  "invalid_entries": []
}
```

---

## 7. Exact Commands Executed & Actual Pytest Output

1. `python -m scripts.generate_dataset`
   - Output: `INFO | Generated 132 frame records (128 unique, 4 duplicates) and 118 telemetry records.`
2. `python -m pytest -v`
   - Output:
```text
============================= test session starts =============================
platform win32 -- Python 3.12.7, pytest-9.1.1, pluggy-1.6.0
cachedir: .pytest_cache
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.14.1, asyncio-1.4.0, cov-7.1.0
collecting ... collected 25 items

tests/test_config.py::test_zone_registry_contains_all_enum_zones PASSED  [  4%]
tests/test_config.py::test_restricted_zones_have_highest_sensitivities PASSED [  8%]
tests/test_config.py::test_operating_schedule_restricted_hours_wrap_around PASSED [ 12%]
tests/test_config.py::test_operating_schedule_rejects_naive_datetime PASSED [ 16%]
tests/test_config.py::test_settings_paths_are_portable_and_resolve PASSED [ 20%]
tests/test_database.py::test_initialize_is_idempotent_and_creates_expected_tables PASSED [ 24%]
tests/test_database.py::test_expected_indexes_exist PASSED               [ 28%]
tests/test_database.py::test_primary_key_duplicate_policy_skips_cleanly PASSED [ 32%]
tests/test_database.py::test_foreign_key_enforcement_rejects_orphan_frame_telemetry_ref PASSED [ 36%]
tests/test_database.py::test_events_and_alerts_tables_accept_future_records PASSED [ 40%]
tests/test_database.py::test_count_rows_rejects_unlisted_table PASSED    [ 44%]
tests/test_dataset.py::test_dataset_size_and_file_integrity PASSED       [ 48%]
tests/test_dataset.py::test_ground_truth_not_mixed_into_runtime_frames PASSED [ 52%]
tests/test_dataset.py::test_dataset_contains_duplicates_missing_zero_and_out_of_order PASSED [ 56%]
tests/test_ingestion.py::test_full_dataset_ingestion_counts_and_tables PASSED [ 60%]
tests/test_ingestion.py::test_repeated_ingestion_is_idempotent PASSED    [ 64%]
tests/test_ingestion.py::test_invalid_records_are_recorded_not_silently_dropped PASSED [ 68%]
tests/test_schemas.py::test_frame_valid_and_normalizes_timestamp_to_utc PASSED [ 72%]
tests/test_schemas.py::test_frame_rejects_naive_timestamp PASSED         [ 76%]
tests/test_schemas.py::test_frame_rejects_unknown_extra_fields PASSED    [ 80%]
tests/test_schemas.py::test_frame_rejects_unsafe_identifier PASSED       [ 84%]
tests/test_schemas.py::test_telemetry_distinguishes_zero_from_missing PASSED [ 88%]
tests/test_schemas.py::test_telemetry_rejects_half_coordinate_pair PASSED [ 92%]
tests/test_schemas.py::test_telemetry_numeric_range_validation PASSED    [ 96%]
tests/test_schemas.py::test_observation_event_and_alert_contracts PASSED [100%]

============================= 25 passed in 0.64s ==============================
```
3. SQLite ingestion verification script against `data/sentinel.db` — confirmed 6 tables, 22 indexes, exact row counts, and exact `IngestionReport` JSON shown above.

---

## 8. Errors Encountered and Fixes

No runtime errors or test failures were encountered during Stage 1 implementation and verification. All 25 tests passed on the initial run.

---

## 9. Known Limitations

- **Encryption at rest:** Stage 1 uses Python's standard `sqlite3` library to avoid heavy native dependencies. For production storage of sensitive surveillance data, OS-level full-disk encryption or SQLCipher (AES-256) should be configured.
- **Synthetic text-only frames:** Observations are textual simulations without actual image pixels, object detectors, or visual tracking.
- **Single-process SQLite:** Suitable for a local modular monolith prototype; concurrent multi-writer production ingestion would require PostgreSQL or a dedicated queue.
- **Prototype zone sensitivities:** Zone sensitivity numbers in `sentinel/app/config.py` are configurable assumptions, not universal physical-security standards.

---

## 10. Manual Verification Steps

1. Inspect `data/scenarios/frames.json` and confirm no ground-truth keys are present.
2. Run `python -m pytest -v` and verify all 25 tests pass.
3. Run the ingestion command from `README.md` twice and confirm the second run reports `"stored_records": 0` and `"duplicate_records": 132`.

---

## 11. Stage 1 Scope Compliance Confirmation

Confirmed: Stage 1 **does NOT** implement any of the excluded components:
- No Security Pressure Score (SPS).
- No Evidence Confidence Score (ECS).
- No temporal event correlation or lifecycle transitions.
- No alert evaluation engine.
- No LLM integration or natural-language analyst.
- No Streamlit dashboard.
- No real video processing, external drone integration, or identity recognition.

**Stopping here and awaiting explicit approval before proceeding to Stage 2.**
