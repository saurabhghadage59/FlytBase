"""Deterministic generator for Sentinel Stage 1 synthetic dataset.

Produces:
- ``data/scenarios/frames.json`` (runtime frame input; NO ground-truth labels)
- ``data/scenarios/telemetry.json`` (paired telemetry with missing & zero cases)
- ``data/ground_truth/scenarios_ground_truth.json`` (separate scenario metadata)

Descriptions intentionally avoid asserting personal identity or inventing
unverified visual characteristics.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sentinel.app.config import PROJECT_ROOT, ZoneId

logger = logging.getLogger("sentinel.scripts.generate_dataset")

BASE_DAY_UTC = datetime(2026, 12, 15, 8, 0, 0, tzinfo=timezone.utc)
BASE_NIGHT_UTC = datetime(2026, 12, 15, 22, 15, 0, tzinfo=timezone.utc)

ZONE_COORDS: dict[ZoneId, tuple[float, float]] = {
    ZoneId.MAIN_GATE: (18.5204, 73.8567),
    ZoneId.PARKING: (18.5208, 73.8572),
    ZoneId.WAREHOUSE: (18.5213, 73.8579),
    ZoneId.RESTRICTED_GATE: (18.5219, 73.8564),
    ZoneId.PERIMETER: (18.5222, 73.8584),
    ZoneId.CONTROL_ROOM_EXTERIOR: (18.5216, 73.8569),
}


def _iso(dt: datetime) -> str:
    """Format a timezone-aware datetime as ISO-8601 UTC with ``Z`` suffix."""
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _make_telemetry(
    idx: int,
    ts: datetime,
    zone: ZoneId,
    drone_id: str,
    *,
    partial: bool = False,
    hovering_zero_speed: bool = False,
    grounded_zero_alt: bool = False,
) -> dict[str, Any]:
    """Build a synthetic telemetry snapshot dictionary."""
    base_lat, base_lon = ZONE_COORDS[zone]
    lat = round(base_lat + (idx % 5) * 0.00004, 6)
    lon = round(base_lon + (idx % 7) * 0.00003, 6)

    altitude: float | None = 0.0 if grounded_zero_alt else round(24.0 + (idx % 12) * 1.5, 1)
    speed: float | None = 0.0 if (hovering_zero_speed or grounded_zero_alt) else round(1.8 + (idx % 6) * 0.9, 1)
    heading: float | None = round((idx * 27.0) % 360.0, 1)
    battery: float | None = round(max(18.0, 96.0 - idx * 0.45), 1)
    gimbal: float | None = -35.0 if not grounded_zero_alt else 0.0

    metadata: dict[str, Any] = {"synthetic": True}
    if partial:
        # Deliberately omit altitude and heading to test partial telemetry vs zero values
        altitude = None
        heading = None
        metadata["note"] = "partial_telemetry_missing_altitude_and_heading"
    elif grounded_zero_alt:
        metadata["note"] = "measured_zero_altitude_and_speed_at_dock"
    elif hovering_zero_speed:
        metadata["note"] = "measured_zero_speed_hover"

    return {
        "telemetry_id": f"TEL-{idx:04d}",
        "timestamp": _iso(ts),
        "drone_id": drone_id,
        "latitude": lat,
        "longitude": lon,
        "altitude_m": altitude,
        "heading_deg": heading,
        "speed_mps": speed,
        "battery_pct": battery,
        "gimbal_pitch_deg": gimbal,
        "metadata": metadata,
    }


def build_dataset() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Generate the curated Stage 1 frames, telemetry, and separate ground truth.

    Returns:
        Tuple of ``(frames, telemetry_records, ground_truth)``.
    """
    frames: list[dict[str, Any]] = []
    telemetry: list[dict[str, Any]] = []
    gt_scenarios: dict[str, dict[str, Any]] = {}

    frame_counter = 1
    tel_counter = 1

    def add_record(
        scenario_id: str,
        ts: datetime,
        zone: ZoneId,
        description: str,
        object_category: str | None,
        activity: str,
        *,
        drone_id: str = "DRN-01",
        camera_id: str = "CAM-EO-01",
        include_telemetry: bool = True,
        partial_telemetry: bool = False,
        hovering_zero_speed: bool = False,
        grounded_zero_alt: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        nonlocal frame_counter, tel_counter
        fid = f"FRM-{frame_counter:04d}"
        tid: str | None = None

        if include_telemetry:
            tel = _make_telemetry(
                tel_counter,
                ts,
                zone,
                drone_id,
                partial=partial_telemetry,
                hovering_zero_speed=hovering_zero_speed,
                grounded_zero_alt=grounded_zero_alt,
            )
            telemetry.append(tel)
            tid = tel["telemetry_id"]
            tel_counter += 1

        frame_meta = {"visibility": "clear", "lighting": "daylight" if 6 <= ts.hour < 20 else "night_ir"}
        if metadata:
            frame_meta.update(metadata)

        frame = {
            "frame_id": fid,
            "timestamp": _iso(ts),
            "description": description,
            "object_category": object_category,
            "activity": activity,
            "zone": zone.value,
            "telemetry_id": tid,
            "source_type": "synthetic",
            "source_ref": f"synthetic://sortie-2026-12-15/{fid}",
            "camera_id": camera_id,
            "drone_id": drone_id,
            "sequence_index": frame_counter - 1,
            "metadata": frame_meta,
        }
        frames.append(frame)

        entry = gt_scenarios.setdefault(scenario_id, {"frame_ids": [], "description": ""})
        entry["frame_ids"].append(fid)
        frame_counter += 1
        return frame

    # 1. Normal property activity (24 frames)
    gt_scenarios["normal_property_activity"] = {
        "frame_ids": [],
        "description": "Routine daytime personnel and delivery activity in non-restricted zones.",
        "expected_characteristics": ["daytime_hours", "non_restricted_zones", "normal_baseline"],
    }
    normal_templates = [
        (ZoneId.MAIN_GATE, "person", "Single person walking through the open main gate walkway.", "entering_site"),
        (ZoneId.PARKING, "vehicle", "Light-colored hatchback parked within a marked visitor bay.", "parked_stationary"),
        (ZoneId.WAREHOUSE, "vehicle", "Box truck positioned adjacent to warehouse loading dock two.", "loading_unloading"),
        (ZoneId.MAIN_GATE, "vehicle", "Delivery van stopping briefly at the main gate barrier.", "gate_checkin"),
        (ZoneId.PARKING, "person", "One person walking along the marked pedestrian lane in parking.", "walking_across"),
        (ZoneId.WAREHOUSE, None, "Warehouse bay exterior clear with rolling door partially open.", "scene_clear"),
    ]
    for i in range(24):
        zone, cat, desc, act = normal_templates[i % len(normal_templates)]
        ts = BASE_DAY_UTC + timedelta(minutes=i * 4)
        add_record(
            "normal_property_activity",
            ts,
            zone,
            desc,
            cat,
            act,
            hovering_zero_speed=(i % 7 == 0),
            grounded_zero_alt=(i == 0),
        )

    # 2. Person near a restricted zone (16 frames)
    gt_scenarios["person_near_restricted_zone"] = {
        "frame_ids": [],
        "description": "Unidentified person observed near restricted gate and control-room exterior.",
        "expected_characteristics": ["restricted_zone", "person_category", "identity_not_confirmed"],
    }
    restricted_templates = [
        (ZoneId.RESTRICTED_GATE, "Person standing approximately three meters outside the restricted gate.", "standing_near_gate"),
        (ZoneId.RESTRICTED_GATE, "Person walking parallel to the fence line outside the restricted gate.", "pacing_outside_gate"),
        (ZoneId.CONTROL_ROOM_EXTERIOR, "Person positioned near the exterior service doorway of the control room.", "lingering_near_doorway"),
        (ZoneId.CONTROL_ROOM_EXTERIOR, "Person facing the control-room exterior wall panel from the walkway.", "stationary_observation"),
    ]
    for i in range(16):
        zone, desc, act = restricted_templates[i % len(restricted_templates)]
        ts = BASE_DAY_UTC + timedelta(hours=2, minutes=i * 2)
        add_record(
            "person_near_restricted_zone",
            ts,
            zone,
            desc,
            "person",
            act,
            metadata={"identity_claim": "none", "proximity_note": "near_restricted_boundary"},
            hovering_zero_speed=(i % 4 == 0),
        )

    # 3. Repeated vehicle sightings (18 frames)
    gt_scenarios["repeated_vehicle_sightings"] = {
        "frame_ids": [],
        "description": "Multiple sightings of visually similar vehicles across zones without asserting identity match.",
        "expected_characteristics": ["vehicle_category", "multi_zone", "no_confirmed_vehicle_identity"],
    }
    vehicle_sightings = [
        (ZoneId.MAIN_GATE, "Dark sedan slowing near the outer main gate approach lane.", "slow_approach"),
        (ZoneId.PARKING, "Dark sedan moving slowly along the north row of the parking lot.", "slow_transit"),
        (ZoneId.PERIMETER, "Dark sedan observed along the public road adjacent to the east perimeter fence.", "perimeter_pass"),
        (ZoneId.WAREHOUSE, "White utility van passing behind the warehouse loading ramp.", "rear_lane_transit"),
        (ZoneId.PARKING, "White utility van parked near the far exit edge of the parking area.", "parked_stationary"),
        (ZoneId.MAIN_GATE, "Dark sedan reversing away from the main gate apron.", "turning_away"),
    ]
    for i in range(18):
        zone, desc, act = vehicle_sightings[i % len(vehicle_sightings)]
        ts = BASE_DAY_UTC + timedelta(hours=3, minutes=i * 5)
        add_record(
            "repeated_vehicle_sightings",
            ts,
            zone,
            desc,
            "vehicle",
            act,
            metadata={"visual_similarity_note": "category_only_no_plate_or_id"},
        )

    # 4. Activity during restricted hours (18 frames)
    gt_scenarios["restricted_hours_activity"] = {
        "frame_ids": [],
        "description": "Observations captured during configured restricted hours (20:00-06:00 UTC).",
        "expected_characteristics": ["restricted_hours", "mixed_zones"],
    }
    night_templates = [
        (ZoneId.PERIMETER, "person", "Single thermal silhouette moving along the outer perimeter path.", "walking_along_fence"),
        (ZoneId.WAREHOUSE, "vehicle", "Vehicle with headlights illuminated stopped near the closed warehouse bay.", "stopped_after_hours"),
        (ZoneId.RESTRICTED_GATE, "person", "Figure detected standing beside the restricted gate bollard.", "standing_after_hours"),
        (ZoneId.CONTROL_ROOM_EXTERIOR, "person", "Person walking across the lit apron outside the control room.", "crossing_apron"),
        (ZoneId.PERIMETER, "animal", "Small four-legged animal moving near the southern perimeter hedge.", "wildlife_movement"),
        (ZoneId.PARKING, "vehicle", "Unoccupied parked sedan remaining in the east parking bay overnight.", "parked_after_hours"),
    ]
    for i in range(18):
        zone, cat, desc, act = night_templates[i % len(night_templates)]
        ts = BASE_NIGHT_UTC + timedelta(minutes=i * 4)
        add_record(
            "restricted_hours_activity",
            ts,
            zone,
            desc,
            cat,
            act,
            drone_id="DRN-02",
            camera_id="CAM-IR-02",
        )

    # 5. Person or vehicle departure (14 frames)
    gt_scenarios["person_or_vehicle_departure"] = {
        "frame_ids": [],
        "description": "Frames showing persons or vehicles moving away from or exiting monitored zones.",
        "expected_characteristics": ["exit_direction", "departure_sequence"],
    }
    departure_templates = [
        (ZoneId.MAIN_GATE, "vehicle", "Dark sedan exiting through the outbound lane of the main gate.", "departing_site"),
        (ZoneId.PARKING, "person", "Person walking away from parked vehicles toward the public sidewalk.", "exiting_parking"),
        (ZoneId.PERIMETER, "person", "Person moving away from the outer perimeter fence into adjacent road.", "moving_away"),
        (ZoneId.WAREHOUSE, "vehicle", "Delivery truck departing the warehouse bay toward the main exit.", "departing_dock"),
    ]
    for i in range(14):
        zone, cat, desc, act = departure_templates[i % len(departure_templates)]
        ts = BASE_DAY_UTC + timedelta(hours=5, minutes=i * 3)
        add_record("person_or_vehicle_departure", ts, zone, desc, cat, act)

    # 6. Missing telemetry (14 frames: 10 completely missing telemetry_id, 4 partial telemetry)
    gt_scenarios["missing_telemetry"] = {
        "frame_ids": [],
        "description": "Frames with missing telemetry_id references and frames with partial telemetry fields.",
        "expected_characteristics": ["null_telemetry_id", "partial_telemetry_distinct_from_zero"],
    }
    for i in range(14):
        zone = list(ZoneId)[i % len(ZoneId)]
        ts = BASE_DAY_UTC + timedelta(hours=6, minutes=i * 2)
        if i < 10:
            add_record(
                "missing_telemetry",
                ts,
                zone,
                f"Routine patrol frame captured over {zone.value} with telemetry link unavailable.",
                "person" if i % 3 == 0 else None,
                "patrol_observation_no_telemetry",
                include_telemetry=False,
                metadata={"telemetry_note": "link_drop_missing_telemetry"},
            )
        else:
            add_record(
                "missing_telemetry",
                ts,
                zone,
                f"Patrol frame captured over {zone.value} with partial telemetry snapshot.",
                "vehicle" if i % 2 == 0 else "person",
                "patrol_observation_partial_telemetry",
                include_telemetry=True,
                partial_telemetry=True,
                metadata={"telemetry_note": "partial_telemetry_fields_null"},
            )

    # 7. Out-of-order timestamps (12 frames placed after later timestamps in file order)
    gt_scenarios["out_of_order_timestamps"] = {
        "frame_ids": [],
        "description": "Frames appended out of chronological order relative to preceding records.",
        "expected_characteristics": ["non_monotonic_ingestion_order"],
    }
    out_of_order_offsets = [-180, -172, -165, -240, -150, -142, -310, -295, -210, -198, -120, -110]
    for i, offset_min in enumerate(out_of_order_offsets):
        zone = list(ZoneId)[i % len(ZoneId)]
        ts = BASE_DAY_UTC + timedelta(hours=6, minutes=offset_min)
        add_record(
            "out_of_order_timestamps",
            ts,
            zone,
            f"Delayed upload frame depicting scene state at {zone.value}.",
            "vehicle" if i % 2 == 0 else "person",
            "delayed_frame_upload",
            metadata={"upload_order_note": "out_of_order_timestamp"},
        )

    # 8. Incomplete or conflicting observations (12 frames)
    gt_scenarios["incomplete_or_conflicting_observations"] = {
        "frame_ids": [],
        "description": "Frames with glare, occlusion, missing object category, or conflicting directional cues.",
        "expected_characteristics": ["incomplete_or_conflicting", "low_visibility"],
    }
    ambiguous_templates = [
        (ZoneId.PERIMETER, None, "Partial silhouette partially occluded by foliage; object type undetermined.", "indeterminate_motion", "incomplete", "heavy_occlusion"),
        (ZoneId.MAIN_GATE, "vehicle", "Bright headlight glare obscures outline; direction notes conflict across frame edges.", "conflicting_direction", "conflicting", "glare"),
        (ZoneId.CONTROL_ROOM_EXTERIOR, None, "Low-contrast shadow near doorway; insufficient detail to confirm object presence.", "unverified_shadow", "incomplete", "low_contrast"),
        (ZoneId.PARKING, "person", "Motion blur near lane edge; position appears stationary in crop but shifted relative to curb.", "ambiguous_motion", "conflicting", "motion_blur"),
    ]
    for i in range(12):
        zone, cat, desc, act, quality_flag, visibility = ambiguous_templates[i % len(ambiguous_templates)]
        ts = BASE_NIGHT_UTC + timedelta(hours=1, minutes=i * 3)
        add_record(
            "incomplete_or_conflicting_observations",
            ts,
            zone,
            desc,
            cat,
            act,
            drone_id="DRN-02",
            camera_id="CAM-IR-02",
            metadata={"quality_flag": quality_flag, "visibility": visibility},
        )

    # 9. Duplicate frames (4 exact duplicate frame records appended to the input stream)
    duplicate_indices = [3, 28, 45, 72]
    duplicate_frame_ids: list[str] = []
    for idx in duplicate_indices:
        dup_copy = dict(frames[idx])
        dup_copy["metadata"] = dict(frames[idx]["metadata"])
        frames.append(dup_copy)
        duplicate_frame_ids.append(dup_copy["frame_id"])

    gt_scenarios["duplicate_frames"] = {
        "frame_ids": duplicate_frame_ids,
        "description": "Exact duplicate frame_id entries intentionally appended to test idempotent ingestion.",
        "expected_characteristics": ["duplicate_frame_id", "skip_on_ingest"],
    }

    ground_truth: dict[str, Any] = {
        "dataset_version": "1.0.0",
        "generated_for_stage": "stage_1",
        "notes": (
            "Ground-truth scenario metadata kept strictly separate from runtime frame inputs. "
            "Repeated sightings never imply confirmed personal or vehicle identity."
        ),
        "summary_counts": {
            "total_frame_input_records": len(frames),
            "unique_frame_records": len(frames) - len(duplicate_frame_ids),
            "duplicate_frame_records": len(duplicate_frame_ids),
            "telemetry_records": len(telemetry),
            "frames_with_missing_telemetry_id": sum(1 for f in frames if f["telemetry_id"] is None),
        },
        "scenarios": gt_scenarios,
    }

    return frames, telemetry, ground_truth


def write_dataset(root: Path = PROJECT_ROOT) -> None:
    """Write generated dataset files to ``data/scenarios`` and ``data/ground_truth``."""
    scenarios_dir = root / "data" / "scenarios"
    gt_dir = root / "data" / "ground_truth"
    scenarios_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    frames, telemetry, ground_truth = build_dataset()

    (scenarios_dir / "frames.json").write_text(
        json.dumps(frames, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (scenarios_dir / "telemetry.json").write_text(
        json.dumps(telemetry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (gt_dir / "scenarios_ground_truth.json").write_text(
        json.dumps(ground_truth, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    logger.info(
        "Generated %d frame records (%d unique, %d duplicates) and %d telemetry records.",
        ground_truth["summary_counts"]["total_frame_input_records"],
        ground_truth["summary_counts"]["unique_frame_records"],
        ground_truth["summary_counts"]["duplicate_frame_records"],
        ground_truth["summary_counts"]["telemetry_records"],
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    write_dataset()
