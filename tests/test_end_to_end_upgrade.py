"""End-to-end upgrade tests: YAML config, simulated telemetry, VLM fallback,
LOG/VERIFY/ALERT outcomes, agent citations, truck logging, and midnight alerts.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from sentinel.app.agent import SentinelAnalystAgent, summarize_video_one_sentence
from sentinel.app.config import ZoneId
from sentinel.app.dashboard.services.query_service import DashboardQueryService
from sentinel.app.ingestion import IngestionPipeline
from sentinel.app.ingestion.simulated_telemetry import build_text_frame_record
from sentinel.app.intelligence import EventMemoryService
from sentinel.app.perception.vlm_client import CachedVLMClient
from sentinel.app.scoring import ScoringAndAlertService
from sentinel.app.scoring.outcomes import SecurityOutcome, classify_outcome
from sentinel.app.storage import DatabaseManager, EventRepository
from sentinel.app.yaml_config import load_zones_from_yaml


def test_yaml_zones_load_authoritatively() -> None:
    zones = load_zones_from_yaml()
    assert ZoneId.RESTRICTED_GATE in zones
    assert zones[ZoneId.RESTRICTED_GATE].is_restricted is True
    assert zones[ZoneId.CONTROL_ROOM_EXTERIOR].sensitivity == 0.95


def test_vlm_client_no_key_fallback_never_guesses(tmp_path: Path) -> None:
    img = tmp_path / "dummy.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0dummy")
    client = CachedVLMClient(cache_path=tmp_path / "cache.json", api_key="")
    desc = client.describe_frame(img, detected_classes=["truck"])
    assert desc.source == "no_key_fallback"
    assert desc.make_or_model == "unknown"
    assert desc.colour is None


def test_truck_logged_correctly(temp_db: DatabaseManager) -> None:
    """Required proof test: daytime blue truck at main gate is logged (LOG, no false alert)."""
    t0 = datetime(2026, 12, 15, 10, 15, tzinfo=timezone.utc)
    f_dict, t_dict = build_text_frame_record(
        "FRM-TRUCK-001",
        t0,
        "Blue truck at main gate during daytime",
        ZoneId.MAIN_GATE,
        object_category="vehicle",
        activity="gate_checkin",
    )
    assert t_dict["metadata"]["simulated"] is True
    IngestionPipeline(temp_db).ingest_records([f_dict], [t_dict])
    EventMemoryService(temp_db).process_uncorrelated()
    scoring = ScoringAndAlertService(temp_db).run()

    assert temp_db.count_rows("frames") == 1
    assert temp_db.count_rows("events") == 1
    assert scoring.alerts_created == 0

    agent = SentinelAnalystAgent(temp_db.db_path)
    ans = agent.ask("Show truck sightings")
    assert "FRM-TRUCK-001" in ans.cited_frame_ids
    assert ans.data_available is True


def test_alert_raised_at_midnight(temp_db: DatabaseManager) -> None:
    """Required proof test: repeated person loitering at restricted_gate at midnight raises alert."""
    frames = []
    telemetry = []
    for i in range(4):
        ts = datetime(2026, 12, 15, 0, 5 + i * 2, tzinfo=timezone.utc)  # 00:05–00:11 UTC
        f_d, t_d = build_text_frame_record(
            f"FRM-MID-{i:03d}",
            ts,
            "Person lingering outside restricted gate after midnight",
            ZoneId.RESTRICTED_GATE,
            object_category="person",
            activity="standing_near_gate",
            step_index=i,
        )
        frames.append(f_d)
        telemetry.append(t_d)

    IngestionPipeline(temp_db).ingest_records(frames, telemetry)
    EventMemoryService(temp_db).process_uncorrelated()
    scoring = ScoringAndAlertService(temp_db).run()

    assert scoring.alerts_created >= 1
    with temp_db.transaction() as conn:
        ev = EventRepository.list_all(conn)[0]
        assert ev.observation_count == 4
        alerts = conn.execute("SELECT rule_id, sps, ecs FROM alerts;").fetchall()
        rule_ids = {r["rule_id"] for r in alerts}
        assert "RULE_A_HIGH_SPS_RESTRICTED_ZONE" in rule_ids or "RULE_B_REPEATED_RESTRICTED_HOURS" in rule_ids
        assert alerts[0]["sps"] >= 75.0
        assert alerts[0]["ecs"] >= 70.0

    # Check agent cites real frame IDs
    agent = SentinelAnalystAgent(temp_db.db_path)
    ans = agent.ask("Any alerts?")
    assert ans.cited_alert_ids
    assert ans.cited_frame_ids
    one_liner = summarize_video_one_sentence(DashboardQueryService(temp_db.db_path))
    assert "4 simulated frame" in one_liner


def test_agent_reports_missing_data_honestly(temp_db: DatabaseManager) -> None:
    agent = SentinelAnalystAgent(temp_db.db_path)
    ans = agent.ask("Show helicopter sightings")
    assert ans.data_available is False
    assert "could not answer" in ans.answer.lower() or "does not" in ans.answer.lower()


def test_agent_time_range_and_colour_queries(temp_db: DatabaseManager) -> None:
    f1, t1 = build_text_frame_record(
        "FRM-T1215",
        datetime(2026, 12, 15, 12, 15, tzinfo=timezone.utc),
        "Blue Ford F150 truck spotted at garage",
        ZoneId.WAREHOUSE,
        object_category="vehicle",
        activity="loading_unloading",
    )
    f2, t2 = build_text_frame_record(
        "FRM-T1400",
        datetime(2026, 12, 15, 14, 0, tzinfo=timezone.utc),
        "White truck departing warehouse",
        ZoneId.WAREHOUSE,
        object_category="vehicle",
        activity="departing_dock",
    )
    IngestionPipeline(temp_db).ingest_records([f1, f2], [t1, t2])
    EventMemoryService(temp_db).process_uncorrelated()
    ScoringAndAlertService(temp_db).run()

    agent = SentinelAnalystAgent(temp_db.db_path)
    win = agent.ask("Show me all trucks between 12:00 and 12:30")
    assert win.cited_frame_ids == ["FRM-T1215"]

    pm_summary = agent.ask("Give summary from 12:00 to 1:00 p.m.")
    assert pm_summary.cited_frame_ids == ["FRM-T1215"]

    colour_ans = agent.ask("Which colour truck was spotted?")
    assert "blue" in colour_ans.answer.lower()
    assert "FRM-T1215" in colour_ans.cited_frame_ids


def test_v2_three_page_dashboard_renders_cleanly() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("sentinel/app/dashboard/v2_app.py", default_timeout=20)
    at.run()
    for page in ("Overview", "Investigate", "Ask Sentinel"):
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"Error rendering v2 page '{page}': {at.exception}"
