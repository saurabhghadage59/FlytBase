"""Expected-result scenario tests written first for activity classification & alerts:
1. Passing person (no alert)
2. Loiterer near restricted gate in restricted hours (alert + story)
3. Wanderer near restricted gate in restricted hours (alert + story)
4. Car returning twice (repeat_visit + likely same appearance match -> alert)
5. Restricted-zone entry (alert)
6. Normal daytime activity (no alert)
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from sentinel.app.config import ZoneId
from sentinel.app.intelligence import EventMemoryService
from sentinel.app.schemas import Frame, ObjectCategory, Observation, ObservationQuality, TelemetryStatus
from sentinel.app.scoring import ScoringAndAlertService
from sentinel.app.storage import DatabaseManager, FrameRepository, ObservationRepository


def _insert_track_observations(
    db: DatabaseManager,
    *,
    prefix: str,
    zone: ZoneId,
    category: ObjectCategory,
    start_ts: datetime,
    bboxes_and_offsets: list[tuple[int, list[float], int | None, dict[str, str] | None]],
) -> None:
    db.initialize()
    with db.transaction() as conn:
        for i, (offset_s, bbox, tid, vlm_attrs) in enumerate(bboxes_and_offsets, start=1):
            ts = start_ts + timedelta(seconds=offset_s)
            fid = f"{prefix}-F{i:03d}"
            oid = f"OBS-{fid}"
            meta = {
                "track_id": tid,
                "tracking_claim": "bytetrack" if tid is not None else "none",
                "bbox": bbox,
                "class_name": "person" if category == ObjectCategory.PERSON else "car",
            }
            if vlm_attrs:
                meta["vlm_appearance"] = vlm_attrs
            FrameRepository.insert_if_absent(
                conn,
                Frame(
                    frame_id=fid,
                    timestamp=ts,
                    description=f"Detected {meta['class_name']} in {zone.value}.",
                    object_category=category,
                    activity="visual_detection",
                    zone=zone,
                ),
            )
            ObservationRepository.insert_if_absent(
                conn,
                Observation(
                    observation_id=oid,
                    frame_id=fid,
                    timestamp=ts,
                    zone=zone,
                    object_category=category,
                    activity="visual_detection",
                    detector_confidence=0.90,
                    telemetry_status=TelemetryStatus.PRESENT,
                    quality=ObservationQuality.COMPLETE,
                    metadata=meta,
                ),
            )


def test_scenario_passing_person_no_alert(temp_db: DatabaseManager) -> None:
    """1. Passing person: short dwell, linear motion -> passing_by, 0 alerts."""
    t0 = datetime(2026, 12, 15, 22, 30, tzinfo=timezone.utc)
    _insert_track_observations(
        temp_db,
        prefix="PASS",
        zone=ZoneId.PARKING,
        category=ObjectCategory.PERSON,
        start_ts=t0,
        bboxes_and_offsets=[
            (0, [20.0, 100.0, 60.0, 220.0], 10, None),
            (2, [140.0, 100.0, 180.0, 220.0], 10, None),
        ],
    )
    EventMemoryService(temp_db).process_uncorrelated()
    res = ScoringAndAlertService(temp_db).run()
    assert res.alerts_created == 0
    with temp_db.transaction() as conn:
        ev = conn.execute("SELECT * FROM events;").fetchone()
        meta = json.loads(ev["metadata_json"])
        assert meta["classified_activity"] == "passing_by"


def test_scenario_loiterer_restricted_gate_alerts_with_story(temp_db: DatabaseManager) -> None:
    """2. Loiterer near restricted gate in restricted hours -> loitering, 1 alert + story."""
    t0 = datetime(2026, 12, 15, 0, 1, tzinfo=timezone.utc)
    pts = [(s, [100.0, 250.0, 145.0, 380.0], 21, None) for s in (0, 2, 5, 10, 15, 20, 25) if False]
    pts = [(s, [100.0, 250.0, 145.0, 380.0], 21, None) for s in [0, 3, 6, 9, 12, 15, 18, 21, 25]]
    _insert_track_observations(
        temp_db,
        prefix="LOIT",
        zone=ZoneId.RESTRICTED_GATE,
        category=ObjectCategory.PERSON,
        start_ts=t0,
        bboxes_and_offsets=pts,
    )
    EventMemoryService(temp_db).process_uncorrelated()
    res = ScoringAndAlertService(temp_db).run()
    assert res.alerts_created == 1
    with temp_db.transaction() as conn:
        ev = conn.execute("SELECT * FROM events;").fetchone()
        meta = json.loads(ev["metadata_json"])
        assert meta["classified_activity"] == "loitering"
        assert "loitered" in ev["summary"].lower()
        assert "25 s" in ev["summary"]


def test_scenario_wanderer_restricted_gate_alerts_with_story(temp_db: DatabaseManager) -> None:
    """3. Wanderer near restricted gate (repeated direction reversals) -> wandering, 1 alert + story."""
    t0 = datetime(2026, 12, 15, 0, 1, tzinfo=timezone.utc)
    # Repeated X reversals near gate: 100 -> 180 -> 90 -> 185 -> 95 -> 175
    xs = [100.0, 180.0, 90.0, 185.0, 95.0, 175.0, 100.0, 180.0, 95.0]
    ts = [0, 3, 6, 9, 12, 15, 18, 21, 25]
    pts = [(t, [x, 250.0, x + 40.0, 380.0], 22, None) for t, x in zip(ts, xs)]
    _insert_track_observations(
        temp_db,
        prefix="WAND",
        zone=ZoneId.RESTRICTED_GATE,
        category=ObjectCategory.PERSON,
        start_ts=t0,
        bboxes_and_offsets=pts,
    )
    EventMemoryService(temp_db).process_uncorrelated()
    res = ScoringAndAlertService(temp_db).run()
    assert res.alerts_created == 1
    with temp_db.transaction() as conn:
        ev = conn.execute("SELECT * FROM events;").fetchone()
        meta = json.loads(ev["metadata_json"])
        assert meta["classified_activity"] == "wandering"
        assert "wandered" in ev["summary"].lower()
        assert "25 s" in ev["summary"]


def test_scenario_car_returning_twice_likely_same_alerts(temp_db: DatabaseManager) -> None:
    """4. Car returning twice after gap with matching appearance -> repeat_visit + 'likely same' + alert."""
    t0 = datetime(2026, 12, 15, 22, 10, tzinfo=timezone.utc)
    vlm = {"colour": "blue", "vehicle_type": "pickup_truck", "make_or_model": "unknown"}
    _insert_track_observations(
        temp_db,
        prefix="CARRET",
        zone=ZoneId.MAIN_GATE,
        category=ObjectCategory.VEHICLE,
        start_ts=t0,
        bboxes_and_offsets=[
            (0, [100.0, 120.0, 220.0, 200.0], 31, vlm),
            (1, [110.0, 120.0, 230.0, 200.0], 31, vlm),
            # Leaves and returns 12s later (same track or appearance-matched return)
            (13, [105.0, 120.0, 225.0, 200.0], 31, vlm),
            (14, [112.0, 120.0, 232.0, 200.0], 31, vlm),
        ],
    )
    EventMemoryService(temp_db).process_uncorrelated()
    res = ScoringAndAlertService(temp_db).run()
    assert res.alerts_created == 1
    with temp_db.transaction() as conn:
        ev = conn.execute("SELECT * FROM events;").fetchone()
        meta = json.loads(ev["metadata_json"])
        assert meta["classified_activity"] == "repeat_visit"
        assert meta.get("appearance_match_label") == "likely same"
        assert "likely same" in ev["summary"].lower()


def test_scenario_restricted_entry_alerts(temp_db: DatabaseManager) -> None:
    """5. Restricted-zone entry -> restricted_zone_entry, 1 alert."""
    t0 = datetime(2026, 12, 15, 14, 0, tzinfo=timezone.utc)
    _insert_track_observations(
        temp_db,
        prefix="RESTENT",
        zone=ZoneId.RESTRICTED_GATE,
        category=ObjectCategory.PERSON,
        start_ts=t0,
        bboxes_and_offsets=[
            (0, [80.0, 260.0, 120.0, 380.0], 41, None),
            (2, [95.0, 270.0, 135.0, 390.0], 41, None),
        ],
    )
    EventMemoryService(temp_db).process_uncorrelated()
    res = ScoringAndAlertService(temp_db).run()
    assert res.alerts_created == 1
    with temp_db.transaction() as conn:
        ev = conn.execute("SELECT * FROM events;").fetchone()
        meta = json.loads(ev["metadata_json"])
        assert meta["classified_activity"] == "restricted_zone_entry"


def test_scenario_normal_daytime_activity_no_alert(temp_db: DatabaseManager) -> None:
    """6. Normal daytime stationary/brief activity in parking -> 0 alerts."""
    t0 = datetime(2026, 12, 15, 11, 30, tzinfo=timezone.utc)
    _insert_track_observations(
        temp_db,
        prefix="DAY",
        zone=ZoneId.PARKING,
        category=ObjectCategory.VEHICLE,
        start_ts=t0,
        bboxes_and_offsets=[
            (0, [300.0, 140.0, 420.0, 220.0], 51, None),
            (3, [302.0, 141.0, 422.0, 221.0], 51, None),
        ],
    )
    EventMemoryService(temp_db).process_uncorrelated()
    res = ScoringAndAlertService(temp_db).run()
    assert res.alerts_created == 0
