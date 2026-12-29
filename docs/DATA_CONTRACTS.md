# Data Contracts (`sentinel/app/schemas/`)

Sentinel uses **Pydantic v2** models with `extra="forbid"` and `str_strip_whitespace=True` to guarantee strict, self-documenting boundaries between ingestion, storage, and future reasoning stages.

## Shared Validation Rules (`common.py`)

- **Timezone-aware timestamps (`TimezoneAwareDatetime`):** Rejects naive timestamps (`tzinfo is None` or `utcoffset() is None`) and normalizes every accepted timestamp to **UTC**.
- **Safe identifiers (`SafeIdentifier`):** Restricts IDs to `2–128` characters matching `^[A-Za-z0-9][A-Za-z0-9._:-]{1,127}$` to prevent malformed keys or injection-style strings.
- **Authoritative zone enum (`ZoneId`):** Shared directly from `sentinel/app/config.py` so every module references a single source of truth:
  - `main_gate` (sensitivity `0.50`, non-restricted)
  - `parking` (sensitivity `0.35`, non-restricted)
  - `warehouse` (sensitivity `0.65`, non-restricted)
  - `restricted_gate` (sensitivity `0.90`, restricted)
  - `perimeter` (sensitivity `0.75`, non-restricted)
  - `control_room_exterior` (sensitivity `0.95`, restricted)

  > **Assumption:** Zone sensitivity values are configurable prototype assumptions for this assignment, not universal or regulatory security standards.

- **Enumerations:** `ObjectCategory` (`person`, `vehicle`, `drone`, `animal`, `unknown`), `SourceType` (`synthetic`, `video_frame`, `live_stream`), `TelemetryStatus` (`present`, `partial`, `missing`), `ObservationQuality` (`complete`, `incomplete`, `conflicting`), `EventStatus`, `AlertSeverity`, `AlertStatus`.

## Models

### 1. `Telemetry` (`telemetry.py`)

Captures drone flight and sensor state at a given instant.

| Field | Type | Validation / Notes |
| --- | --- | --- |
| `telemetry_id` | `SafeIdentifier` | Required primary key. |
| `timestamp` | `TimezoneAwareDatetime` | Required, normalized to UTC. |
| `drone_id` | `SafeIdentifier \| None` | Optional platform identifier. |
| `latitude` | `float \| None` | `[-90.0, 90.0]`; must be paired with `longitude`. |
| `longitude` | `float \| None` | `[-180.0, 180.0]`; must be paired with `latitude`. |
| `altitude_m` | `float \| None` | `[0.0, 5000.0]`; `0.0` is valid ground level. |
| `heading_deg` | `float \| None` | `[0.0, 360.0)`. |
| `speed_mps` | `float \| None` | `[0.0, 150.0]`; `0.0` is valid hover/stationary. |
| `battery_pct` | `float \| None` | `[0.0, 100.0]`. |
| `gimbal_pitch_deg` | `float \| None` | `[-90.0, 30.0]`. |
| `metadata` | `dict[str, Any]` | Extensible platform-specific metadata. |

**Missing vs. zero-valued telemetry:** Missing or unavailable readings are always represented as `None`. Measured zero values (`altitude_m=0.0`, `speed_mps=0.0`, `heading_deg=0.0`, `battery_pct=0.0`) are preserved as valid floats and are never treated as missing. The `is_partial` property returns `True` if any core field is `None`.

### 2. `Frame` (`frame.py`)

Represents a single observed video frame (synthetic today, extensible to extracted video frames or live streams).

| Field | Type | Validation / Notes |
| --- | --- | --- |
| `frame_id` | `SafeIdentifier` | Required primary key. |
| `timestamp` | `TimezoneAwareDatetime` | Required, normalized to UTC. |
| `description` | `str` | Required (`1..2000` chars). Factual scene description only. |
| `object_category` | `ObjectCategory \| None` | Optional; `None` when absent or undetermined. |
| `activity` | `str` | Required (`1..500` chars). Observed activity/state. |
| `zone` | `ZoneId` | Required authoritative zone ID. |
| `telemetry_id` | `SafeIdentifier \| None` | Optional FK to `Telemetry`. `None` means missing telemetry. |
| `source_type` | `SourceType` | Defaults to `synthetic`; supports `video_frame` and `live_stream`. |
| `source_ref` | `str \| None` | Optional source pointer (e.g., video filename + frame ref). |
| `camera_id` | `SafeIdentifier \| None` | Optional camera identifier. |
| `drone_id` | `SafeIdentifier \| None` | Optional drone identifier. |
| `sequence_index` | `int \| None` | Optional non-negative frame index (`>= 0`). |
| `metadata` | `dict[str, Any]` | Additional non-identity metadata (lighting, visibility, etc.). |

### 3. `Observation` (`observation.py`)

Normalized structured observation derived from a stored `Frame`.

- Links 1:1 with `frames.frame_id` via a unique foreign key.
- Carries `telemetry_status` (`present`, `partial`, or `missing`) computed strictly from linked telemetry availability.
- Carries `quality` (`complete`, `incomplete`, or `conflicting`) mapped from explicit frame metadata flags.
- Includes optional `detector_confidence` (`[0.0, 1.0]`) reserved for raw upstream detector scores in future video ingestion — **not** Sentinel's Stage 2 Evidence Confidence Score (ECS).

### 4. `Event` (`event.py`) — *Schema Ready (Stage 2)*

Defines a future temporally correlated event with `event_id`, `start_timestamp`, optional `end_timestamp` (validated `>= start_timestamp`), `zone`, `object_category`, `summary`, `status`, `source_frame_ids`, and `metadata`. The `events` table remains empty in Stage 1.

### 5. `Alert` (`alert.py`) — *Schema Ready (Stage 2)*

Defines a future evidence-backed operator alert with `alert_id`, optional `event_id` (FK to `events`), `created_at`, `zone`, `severity`, `status`, `title`, `rationale`, `evidence_frame_ids`, and `metadata`. The `alerts` table remains empty in Stage 1.

## Design Choice: No Identity Claims

Textual frame descriptions intentionally omit personal names, license plates, or fabricated biometric attributes. Repeated observations of a similar object category (e.g., `"dark sedan"`) must not be interpreted as confirmed identity matches.
