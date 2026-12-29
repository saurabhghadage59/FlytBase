"""Tests for Stage 4 read-only DashboardQueryService and safety guarantees."""

from __future__ import annotations

from pathlib import Path

from sentinel.app.dashboard.services.query_service import DashboardQueryService
from sentinel.app.ingestion import IngestionPipeline
from sentinel.app.intelligence import EventMemoryService
from sentinel.app.scoring import ScoringAndAlertService
from sentinel.app.storage import DatabaseManager


def _populate_full_pipeline(db: DatabaseManager, settings) -> None:
    IngestionPipeline(db).run(
        frames_path=settings.frames_dataset_path,
        telemetry_path=settings.telemetry_dataset_path,
    )
    EventMemoryService(db).process_uncorrelated()
    ScoringAndAlertService(db).run()


def test_missing_database_handled_gracefully(tmp_path: Path) -> None:
    svc = DashboardQueryService(tmp_path / "does_not_exist.db")
    ok, msg = svc.health_check()
    assert ok is False
    assert "not found" in msg.lower()
    assert svc.get_kpis()["total_events"] == 0
    assert svc.list_alerts() == []
    assert svc.list_events() == []
    assert svc.list_frames() == []


def test_empty_database_returns_zero_kpis(temp_db: DatabaseManager) -> None:
    svc = DashboardQueryService(temp_db.db_path)
    ok, _ = svc.health_check()
    assert ok is True
    kpis = svc.get_kpis()
    assert all(v == 0 for v in kpis.values())
    assert svc.list_alerts() == []
    assert svc.list_events() == []
    assert svc.list_frames() == []


def test_dashboard_kpis_alerts_events_and_frames_integration(
    temp_db: DatabaseManager, settings
) -> None:
    _populate_full_pipeline(temp_db, settings)
    svc = DashboardQueryService(temp_db.db_path)

    kpis = svc.get_kpis()
    assert kpis["total_frames"] == 128
    assert kpis["total_observations"] == 128
    assert kpis["total_events"] == 118
    assert kpis["active_events"] == 116
    assert kpis["resolved_events"] == 2
    assert kpis["total_alerts"] == 22
    assert kpis["high_severity_alerts"] == 13
    assert kpis["review_required_events"] >= 6

    # Zone filter
    rg_events = svc.list_events(zones=["restricted_gate"])
    assert rg_events
    assert all(e["zone"] == "restricted_gate" for e in rg_events)

    # Severity filter
    elevated = svc.list_events(bands=["ELEVATED"])
    assert len(elevated) == 6
    assert all(e["severity_band"] == "ELEVATED" for e in elevated)

    # Date filter
    night_events = svc.list_events(start_after="2026-12-15T20:00:00+00:00")
    assert night_events
    assert all(e["first_seen"] >= "2026-12-15T20:00:00+00:00" for e in night_events)

    # Alert detail & evidence bundle
    alerts = svc.list_alerts()
    assert len(alerts) == 22
    detail = svc.get_alert_detail(alerts[0]["alert_id"])
    assert detail is not None
    assert detail["evidence_bundle"] is not None
    assert detail["evidence_bundle"]["frame_ids"]
    assert detail["evidence_bundle"]["observation_ids"]

    # Event detail & lifecycle history
    ev_detail = svc.get_event_detail("EVT-0063")
    assert ev_detail is not None
    assert ev_detail["score"] is not None
    assert ev_detail["evidence_bundle"] is not None
    assert [t["to_status"] for t in ev_detail["lifecycle_transitions"]] == [
        "observed",
        "monitoring",
        "resolved",
    ]
    assert ev_detail["correlation_decisions"]

    # Frame explorer filter & query safety (parameterized LIKE)
    sedan_frames = svc.list_frames(text_search="dark sedan")
    assert sedan_frames
    assert all("dark sedan" in f["description"].lower() for f in sedan_frames)

    unsafe = svc.list_events(event_id_search="EVT-0063' OR '1'='1")
    assert unsafe == []


def test_structured_analyst_queries(temp_db: DatabaseManager, settings) -> None:
    _populate_full_pipeline(temp_db, settings)
    svc = DashboardQueryService(temp_db.db_path)

    top_sps = svc.run_structured_analyst_query("highest_sps")
    assert len(top_sps["rows"]) == 15
    assert top_sps["rows"][0]["sps"] >= top_sps["rows"][-1]["sps"]

    rep_veh = svc.run_structured_analyst_query("repeated_vehicles")
    assert len(rep_veh["rows"]) >= 2

    unresolved_rg = svc.run_structured_analyst_query("unresolved_restricted_gate")
    assert unresolved_rg["rows"]
    assert all(r["status"] not in ("resolved", "archived", "closed") for r in unresolved_rg["rows"])

    after_mid = svc.run_structured_analyst_query("main_gate_after_midnight")
    assert "rows" in after_mid
