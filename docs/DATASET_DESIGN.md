# Synthetic Dataset Design

## Overview

The curated Stage 1 dataset is generated deterministically by `scripts/generate_dataset.py` and stored in three strictly separated files:

- **`data/scenarios/frames.json`** — Runtime frame inputs (`132` total records: `128` unique frames + `4` intentional duplicate `frame_id` records). Contains **no** ground-truth labels or expected scores.
- **`data/scenarios/telemetry.json`** — Paired telemetry snapshots (`118` records), including normal readings, partial readings (`None` fields), and measured zero-valued readings (`altitude_m=0.0`, `speed_mps=0.0`).
- **`data/ground_truth/scenarios_ground_truth.json`** — Separate scenario metadata mapping scenario names to `frame_ids` and expected characteristics. Never read by the runtime ingestion pipeline.

## Scenario Distribution

| Scenario | Frame Records | Purpose / Characteristics |
| --- | ---: | --- |
| `normal_property_activity` | 24 | Routine daytime arrivals, parked vehicles, warehouse loading across non-restricted zones. Includes measured zero-altitude and zero-speed hover telemetry. |
| `person_near_restricted_zone` | 16 | Unidentified person observed near `restricted_gate` and `control_room_exterior`. No identity claims. |
| `repeated_vehicle_sightings` | 18 | Multiple sightings of visually similar vehicles (`dark sedan`, `white utility van`) across zones. Metadata explicitly marks category-only similarity (no confirmed vehicle identity). |
| `restricted_hours_activity` | 18 | Activity occurring within configured restricted hours (`20:00–06:00 UTC`) across `perimeter`, `warehouse`, `restricted_gate`, `control_room_exterior`, and `parking`. |
| `person_or_vehicle_departure` | 14 | Persons and vehicles exiting or moving away from monitored zones. |
| `missing_telemetry` | 14 | `10` frames with `telemetry_id=null` (link drop) and `4` frames referencing partial telemetry (`altitude_m=null`, `heading_deg=null`). |
| `out_of_order_timestamps` | 12 | Delayed-upload frames placed after later timestamps in file order to verify non-monotonic ingestion handling. |
| `incomplete_or_conflicting_observations` | 12 | Glare, occlusion, low contrast, missing `object_category`, or conflicting directional cues tagged with `metadata.quality_flag` (`incomplete` or `conflicting`). |
| `duplicate_frames` | 4 | Exact duplicate `frame_id` entries appended to verify idempotent `skip` duplicate handling. |
| **Total input frame records** | **132** | **128 unique + 4 duplicates** |

## Ground-Truth Separation

Runtime frame schemas enforce `extra="forbid"`. Keys such as `scenario_id`, `ground_truth`, `expected_alert`, `expected_sps`, and `expected_ecs` do not exist in `frames.json` and would be rejected if added. Automated tests in `tests/test_dataset.py` explicitly enforce this boundary.

## Non-Identity Guarantee

Descriptions rely strictly on observable categories and actions (e.g., `"Person standing approximately three meters outside the restricted gate"`, `"Dark sedan moving slowly along the north row"`). Repeated sightings across frames do **not** imply confirmed identity or tracking continuity.
