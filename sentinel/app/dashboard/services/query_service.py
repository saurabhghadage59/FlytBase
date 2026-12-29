"""Read-only SQLite query service powering all Sentinel dashboard pages.

Enforces strict separation: the dashboard never modifies database records and
never reimplements correlation, SPS/ECS scoring, or alert evaluation rules.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from sentinel.app.config import ZONE_REGISTRY, ZoneId


def _open_readonly(db_path: Path) -> sqlite3.Connection:
    """Open a read-only SQLite connection using URI mode when the file exists."""
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?;", (name,)
    ).fetchone()
    return row is not None


def _safe_json_loads(raw: str | None, fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return fallback


class DashboardQueryService:
    """Provides parameterized, read-only queries against Sentinel's SQLite DB."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)

    def health_check(self) -> tuple[bool, str]:
        """Verify that the SQLite database exists and contains core tables."""
        if not self.db_path.is_file():
            return False, f"Database file not found: {self.db_path.name}"
        try:
            conn = _open_readonly(self.db_path)
            try:
                required = ("frames", "observations", "events", "alerts")
                missing = [t for t in required if not _table_exists(conn, t)]
                if missing:
                    return False, f"Database is missing tables: {', '.join(missing)}"
                return True, "Connected (read-only)"
            finally:
                conn.close()
        except sqlite3.Error as exc:
            return False, f"Database connection error: {exc}"

    def get_kpis(self) -> dict[str, int]:
        """Aggregate real Command Center KPI counts from SQLite."""
        empty = {
            "total_frames": 0,
            "total_observations": 0,
            "total_events": 0,
            "active_events": 0,
            "resolved_events": 0,
            "total_alerts": 0,
            "high_severity_alerts": 0,
            "review_required_events": 0,
        }
        ok, _ = self.health_check()
        if not ok:
            return empty

        conn = _open_readonly(self.db_path)
        try:
            kpis = dict(empty)
            kpis["total_frames"] = int(
                conn.execute("SELECT COUNT(*) FROM frames;").fetchone()[0]
            )
            kpis["total_observations"] = int(
                conn.execute("SELECT COUNT(*) FROM observations;").fetchone()[0]
            )
            kpis["total_events"] = int(
                conn.execute("SELECT COUNT(*) FROM events;").fetchone()[0]
            )
            kpis["active_events"] = int(
                conn.execute(
                    "SELECT COUNT(*) FROM events WHERE status NOT IN ('resolved', 'archived', 'closed');"
                ).fetchone()[0]
            )
            kpis["resolved_events"] = int(
                conn.execute(
                    "SELECT COUNT(*) FROM events WHERE status IN ('resolved', 'archived', 'closed');"
                ).fetchone()[0]
            )
            kpis["total_alerts"] = int(
                conn.execute("SELECT COUNT(*) FROM alerts;").fetchone()[0]
            )
            kpis["high_severity_alerts"] = int(
                conn.execute(
                    "SELECT COUNT(*) FROM alerts WHERE LOWER(severity) IN ('high', 'critical');"
                ).fetchone()[0]
            )
            if _table_exists(conn, "event_scores"):
                kpis["review_required_events"] = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM event_scores "
                        "WHERE severity_band IN ('ELEVATED', 'HIGH') OR ecs < 50.0;"
                    ).fetchone()[0]
                )
            return kpis
        finally:
            conn.close()

    def get_zone_options(self) -> list[str]:
        """Return authoritative zone IDs from ``ZONE_REGISTRY``."""
        return [z.value for z in ZONE_REGISTRY.keys()]

    def list_alerts(
        self,
        *,
        zones: list[str] | None = None,
        severities: list[str] | None = None,
        rule_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """List stored alerts joined with event summary info."""
        ok, _ = self.health_check()
        if not ok:
            return []

        clauses: list[str] = []
        params: list[Any] = []
        if zones:
            placeholders = ",".join("?" for _ in zones)
            clauses.append(f"a.zone IN ({placeholders})")
            params.extend(zones)
        if severities:
            placeholders = ",".join("?" for _ in severities)
            clauses.append(f"LOWER(a.severity) IN ({placeholders})")
            params.extend(s.lower() for s in severities)
        if rule_ids:
            placeholders = ",".join("?" for _ in rule_ids)
            clauses.append(f"a.rule_id IN ({placeholders})")
            params.extend(rule_ids)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        conn = _open_readonly(self.db_path)
        try:
            rows = conn.execute(
                f"""
                SELECT
                    a.alert_id,
                    a.event_id,
                    a.created_at,
                    a.updated_at,
                    a.zone,
                    a.severity,
                    a.status,
                    a.title,
                    a.rationale,
                    a.rule_id,
                    a.sps,
                    a.ecs,
                    a.band,
                    a.recommended_action,
                    a.bundle_id,
                    a.evidence_frame_ids_json,
                    a.metadata_json,
                    e.object_category,
                    e.activity_summary,
                    e.first_seen,
                    e.last_seen,
                    e.status AS event_status
                FROM alerts a
                LEFT JOIN events e ON e.event_id = a.event_id
                {where_sql}
                ORDER BY COALESCE(a.sps, 0) DESC, a.created_at DESC;
                """,
                params,
            ).fetchall()
            results: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["evidence_frame_ids"] = _safe_json_loads(
                    item.pop("evidence_frame_ids_json", "[]"), []
                )
                item["metadata"] = _safe_json_loads(
                    item.pop("metadata_json", "{}"), {}
                )
                item["triggered_rules"] = item["metadata"].get("triggered_rules") or (
                    [item["rule_id"]] if item.get("rule_id") else []
                )
                dwell_s = 0.0
                if item.get("first_seen") and item.get("last_seen"):
                    try:
                        t1 = datetime.fromisoformat(str(item["first_seen"]))
                        t2 = datetime.fromisoformat(str(item["last_seen"]))
                        dwell_s = round(max(0.0, (t2 - t1).total_seconds()), 2)
                    except Exception:
                        dwell_s = 0.0
                item["dwell_time_seconds"] = dwell_s
                results.append(item)
            return results
        finally:
            conn.close()

    def get_alert_detail(self, alert_id: str) -> dict[str, Any] | None:
        """Retrieve complete alert investigation record including evidence bundle."""
        ok, _ = self.health_check()
        if not ok:
            return None

        conn = _open_readonly(self.db_path)
        try:
            row = conn.execute(
                """
                SELECT
                    a.*,
                    e.object_category,
                    e.activity_summary,
                    e.first_seen,
                    e.last_seen,
                    e.observation_count,
                    e.correlation_rationale,
                    e.status AS event_status
                FROM alerts a
                LEFT JOIN events e ON e.event_id = a.event_id
                WHERE a.alert_id = ?;
                """,
                (alert_id,),
            ).fetchone()
            if row is None:
                return None

            detail = dict(row)
            detail["evidence_frame_ids"] = _safe_json_loads(
                detail.pop("evidence_frame_ids_json", "[]"), []
            )
            detail["metadata"] = _safe_json_loads(
                detail.pop("metadata_json", "{}"), {}
            )
            detail["triggered_rules"] = detail["metadata"].get("triggered_rules") or (
                [detail["rule_id"]] if detail.get("rule_id") else []
            )
            detail["rule_reasons"] = detail["metadata"].get("rule_reasons") or {}
            dwell_s = 0.0
            if detail.get("first_seen") and detail.get("last_seen"):
                try:
                    t1 = datetime.fromisoformat(str(detail["first_seen"]))
                    t2 = datetime.fromisoformat(str(detail["last_seen"]))
                    dwell_s = round(max(0.0, (t2 - t1).total_seconds()), 2)
                except Exception:
                    dwell_s = 0.0
            detail["dwell_time_seconds"] = dwell_s

            bundle = None
            if _table_exists(conn, "evidence_bundles") and detail.get("event_id"):
                b_row = conn.execute(
                    "SELECT bundle_json FROM evidence_bundles WHERE event_id = ?;",
                    (detail["event_id"],),
                ).fetchone()
                if b_row is not None:
                    bundle = _safe_json_loads(b_row["bundle_json"], None)
            detail["evidence_bundle"] = bundle

            transitions: list[dict[str, Any]] = []
            if _table_exists(conn, "event_lifecycle_transitions") and detail.get("event_id"):
                t_rows = conn.execute(
                    "SELECT * FROM event_lifecycle_transitions "
                    "WHERE event_id = ? ORDER BY transition_id ASC;",
                    (detail["event_id"],),
                ).fetchall()
                transitions = [dict(r) for r in t_rows]
            detail["lifecycle_transitions"] = transitions
            return detail
        finally:
            conn.close()

    def list_events(
        self,
        *,
        event_id_search: str | None = None,
        zones: list[str] | None = None,
        categories: list[str] | None = None,
        statuses: list[str] | None = None,
        bands: list[str] | None = None,
        start_after: str | None = None,
        end_before: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query events joined with SPS/ECS scores using safe parameterized filters."""
        ok, _ = self.health_check()
        if not ok:
            return []

        clauses: list[str] = []
        params: list[Any] = []
        if event_id_search and event_id_search.strip():
            clauses.append("e.event_id LIKE ?")
            params.append(f"%{event_id_search.strip()}%")
        if zones:
            clauses.append(f"e.zone IN ({','.join('?' for _ in zones)})")
            params.extend(zones)
        if categories:
            if "unclassified" in categories:
                named = [c for c in categories if c != "unclassified"]
                if named:
                    clauses.append(
                        f"(e.object_category IS NULL OR e.object_category IN ({','.join('?' for _ in named)}))"
                    )
                    params.extend(named)
                else:
                    clauses.append("e.object_category IS NULL")
            else:
                clauses.append(f"e.object_category IN ({','.join('?' for _ in categories)})")
                params.extend(categories)
        if statuses:
            clauses.append(f"e.status IN ({','.join('?' for _ in statuses)})")
            params.extend(statuses)
        if bands:
            clauses.append(f"s.severity_band IN ({','.join('?' for _ in bands)})")
            params.extend(bands)
        if start_after:
            clauses.append("COALESCE(e.first_seen, e.start_timestamp) >= ?")
            params.append(start_after)
        if end_before:
            clauses.append("COALESCE(e.last_seen, e.end_timestamp, e.start_timestamp) <= ?")
            params.append(end_before)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        conn = _open_readonly(self.db_path)
        try:
            has_scores = _table_exists(conn, "event_scores")
            score_join = (
                "LEFT JOIN event_scores s ON s.event_id = e.event_id"
                if has_scores
                else ""
            )
            score_cols = (
                "s.sps, s.ecs, s.severity_band,"
                if has_scores
                else "NULL AS sps, NULL AS ecs, NULL AS severity_band,"
            )
            rows = conn.execute(
                f"""
                SELECT
                    e.event_id,
                    e.zone,
                    e.object_category,
                    e.status,
                    e.summary,
                    e.activity_summary,
                    COALESCE(e.first_seen, e.start_timestamp) AS first_seen,
                    COALESCE(e.last_seen, e.end_timestamp, e.start_timestamp) AS last_seen,
                    e.observation_count,
                    e.source_frame_ids_json,
                    e.telemetry_ids_json,
                    e.correlation_rationale,
                    e.metadata_json,
                    {score_cols}
                    (SELECT COUNT(*) FROM alerts a WHERE a.event_id = e.event_id) AS alert_count
                FROM events e
                {score_join}
                {where_sql}
                ORDER BY COALESCE(s.sps, 0) DESC, first_seen DESC;
                """,
                params,
            ).fetchall()
            out: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["source_frame_ids"] = _safe_json_loads(
                    item.pop("source_frame_ids_json", "[]"), []
                )
                item["telemetry_ids"] = _safe_json_loads(
                    item.pop("telemetry_ids_json", "[]"), []
                )
                ev_meta = _safe_json_loads(item.pop("metadata_json", "{}"), {})
                item["track_ids"] = ev_meta.get("track_ids", [])
                item["visit_status"] = ev_meta.get("visit_status", "confirmed_visit")
                item["uncertain_track_continuity"] = bool(
                    ev_meta.get("uncertain_track_continuity", False)
                )
                dwell = ev_meta.get("dwell_time_seconds")
                if dwell is None and item.get("first_seen") and item.get("last_seen"):
                    try:
                        t1 = datetime.fromisoformat(str(item["first_seen"]))
                        t2 = datetime.fromisoformat(str(item["last_seen"]))
                        dwell = round(max(0.0, (t2 - t1).total_seconds()), 2)
                    except Exception:
                        dwell = 0.0
                item["dwell_time_seconds"] = dwell if dwell is not None else 0.0
                out.append(item)
            return out
        finally:
            conn.close()

    def get_event_detail(self, event_id: str) -> dict[str, Any] | None:
        """Retrieve complete event record, scores, bundle, correlation & lifecycle history."""
        ok, _ = self.health_check()
        if not ok:
            return None

        conn = _open_readonly(self.db_path)
        try:
            row = conn.execute(
                "SELECT * FROM events WHERE event_id = ?;", (event_id,)
            ).fetchone()
            if row is None:
                return None

            detail = dict(row)
            detail["source_frame_ids"] = _safe_json_loads(
                detail.pop("source_frame_ids_json", "[]"), []
            )
            detail["telemetry_ids"] = _safe_json_loads(
                detail.pop("telemetry_ids_json", "[]"), []
            )
            detail["metadata"] = _safe_json_loads(
                detail.pop("metadata_json", "{}"), {}
            )
            detail["triggered_rules"] = detail["metadata"].get("triggered_rules") or (
                [detail["rule_id"]] if detail.get("rule_id") else []
            )
            detail["rule_reasons"] = detail["metadata"].get("rule_reasons") or {}
            dwell_s = 0.0
            if detail.get("first_seen") and detail.get("last_seen"):
                try:
                    t1 = datetime.fromisoformat(str(detail["first_seen"]))
                    t2 = datetime.fromisoformat(str(detail["last_seen"]))
                    dwell_s = round(max(0.0, (t2 - t1).total_seconds()), 2)
                except Exception:
                    dwell_s = 0.0
            detail["dwell_time_seconds"] = dwell_s

            detail["score"] = None
            if _table_exists(conn, "event_scores"):
                s_row = conn.execute(
                    "SELECT * FROM event_scores WHERE event_id = ?;", (event_id,)
                ).fetchone()
                if s_row is not None:
                    sc = dict(s_row)
                    sc["movement_rules"] = _safe_json_loads(
                        sc.pop("movement_rules_json", "[]"), []
                    )
                    sc["breakdown"] = _safe_json_loads(
                        sc.pop("breakdown_json", "{}"), {}
                    )
                    detail["score"] = sc

            detail["evidence_bundle"] = None
            if _table_exists(conn, "evidence_bundles"):
                b_row = conn.execute(
                    "SELECT bundle_json FROM evidence_bundles WHERE event_id = ?;",
                    (event_id,),
                ).fetchone()
                if b_row is not None:
                    detail["evidence_bundle"] = _safe_json_loads(
                        b_row["bundle_json"], None
                    )

            detail["lifecycle_transitions"] = (
                [
                    dict(r)
                    for r in conn.execute(
                        "SELECT * FROM event_lifecycle_transitions "
                        "WHERE event_id = ? ORDER BY transition_id ASC;",
                        (event_id,),
                    ).fetchall()
                ]
                if _table_exists(conn, "event_lifecycle_transitions")
                else []
            )

            detail["correlation_decisions"] = []
            if _table_exists(conn, "correlation_decisions"):
                for r in conn.execute(
                    "SELECT * FROM correlation_decisions "
                    "WHERE event_id = ? ORDER BY decision_id ASC;",
                    (event_id,),
                ).fetchall():
                    item = dict(r)
                    item["factors"] = _safe_json_loads(
                        item.pop("factors_json", "{}"), {}
                    )
                    detail["correlation_decisions"].append(item)

            detail["alerts"] = [
                dict(r)
                for r in conn.execute(
                    "SELECT alert_id, rule_id, severity, status, sps, ecs, title, rationale, created_at "
                    "FROM alerts WHERE event_id = ? ORDER BY created_at DESC;",
                    (event_id,),
                ).fetchall()
            ]
            return detail
        finally:
            conn.close()

    def list_frames(
        self,
        *,
        zones: list[str] | None = None,
        categories: list[str] | None = None,
        activities: list[str] | None = None,
        telemetry_statuses: list[str] | None = None,
        event_id_search: str | None = None,
        text_search: str | None = None,
        start_after: str | None = None,
        end_before: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query simulated textual frames joined with observation and linked event ID."""
        ok, _ = self.health_check()
        if not ok:
            return []

        clauses: list[str] = []
        params: list[Any] = []
        if zones:
            clauses.append(f"f.zone IN ({','.join('?' for _ in zones)})")
            params.extend(zones)
        if categories:
            if "unclassified" in categories:
                named = [c for c in categories if c != "unclassified"]
                if named:
                    clauses.append(
                        f"(f.object_category IS NULL OR f.object_category IN ({','.join('?' for _ in named)}))"
                    )
                    params.extend(named)
                else:
                    clauses.append("f.object_category IS NULL")
            else:
                clauses.append(f"f.object_category IN ({','.join('?' for _ in categories)})")
                params.extend(categories)
        if activities:
            clauses.append(f"f.activity IN ({','.join('?' for _ in activities)})")
            params.extend(activities)
        if telemetry_statuses:
            clauses.append(
                f"o.telemetry_status IN ({','.join('?' for _ in telemetry_statuses)})"
            )
            params.extend(telemetry_statuses)
        if event_id_search and event_id_search.strip():
            clauses.append("eo.event_id LIKE ?")
            params.append(f"%{event_id_search.strip()}%")
        if text_search and text_search.strip():
            clauses.append("(f.description LIKE ? OR f.frame_id LIKE ? OR f.activity LIKE ?)")
            term = f"%{text_search.strip()}%"
            params.extend([term, term, term])
        if start_after:
            clauses.append("f.timestamp >= ?")
            params.append(start_after)
        if end_before:
            clauses.append("f.timestamp <= ?")
            params.append(end_before)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        conn = _open_readonly(self.db_path)
        try:
            has_links = _table_exists(conn, "event_observations")
            link_join = (
                "LEFT JOIN event_observations eo ON eo.observation_id = o.observation_id"
                if has_links
                else ""
            )
            link_col = "eo.event_id" if has_links else "NULL AS event_id"
            rows = conn.execute(
                f"""
                SELECT
                    f.frame_id,
                    f.timestamp,
                    f.zone,
                    f.object_category,
                    f.activity,
                    f.description,
                    f.telemetry_id,
                    f.drone_id,
                    f.camera_id,
                    o.observation_id,
                    o.telemetry_status,
                    o.quality,
                    {link_col}
                FROM frames f
                LEFT JOIN observations o ON o.frame_id = f.frame_id
                {link_join}
                {where_sql}
                ORDER BY f.timestamp ASC, f.frame_id ASC;
                """,
                params,
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_distinct_activities(self) -> list[str]:
        ok, _ = self.health_check()
        if not ok:
            return []
        conn = _open_readonly(self.db_path)
        try:
            rows = conn.execute(
                "SELECT DISTINCT activity FROM frames ORDER BY activity ASC;"
            ).fetchall()
            return [str(r["activity"]) for r in rows]
        finally:
            conn.close()

    def run_structured_analyst_query(self, preset_id: str) -> dict[str, Any]:
        """Execute deterministic, evidence-grounded SQL analyst queries (no LLM)."""
        ok, msg = self.health_check()
        if not ok:
            return {"title": "Database unavailable", "summary": msg, "rows": []}

        conn = _open_readonly(self.db_path)
        try:
            if preset_id == "main_gate_after_midnight":
                rows = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT f.frame_id, f.timestamp, f.object_category, f.activity,
                               f.description, eo.event_id, o.telemetry_status
                        FROM frames f
                        LEFT JOIN observations o ON o.frame_id = f.frame_id
                        LEFT JOIN event_observations eo ON eo.observation_id = o.observation_id
                        WHERE f.zone = 'main_gate'
                          AND CAST(strftime('%H', f.timestamp) AS INTEGER) BETWEEN 0 AND 5
                        ORDER BY f.timestamp ASC;
                        """
                    ).fetchall()
                ]
                return {
                    "title": "Main gate observations after midnight (00:00–05:59 UTC)",
                    "summary": f"Found {len(rows)} stored frame observation(s) at main_gate between 00:00 and 05:59 UTC.",
                    "rows": rows,
                }

            if preset_id == "highest_sps":
                rows = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT e.event_id, e.zone, e.object_category, e.status,
                               e.observation_count, s.sps, s.ecs, s.severity_band
                        FROM events e
                        JOIN event_scores s ON s.event_id = e.event_id
                        ORDER BY s.sps DESC, s.ecs DESC
                        LIMIT 15;
                        """
                    ).fetchall()
                ]
                return {
                    "title": "Highest Security Pressure Score (SPS) events",
                    "summary": f"Showing top {len(rows)} event(s) ordered by stored SPS.",
                    "rows": rows,
                }

            if preset_id == "high_sps_low_ecs":
                rows = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT e.event_id, e.zone, e.object_category, e.status,
                               s.sps, s.ecs, s.severity_band
                        FROM events e
                        JOIN event_scores s ON s.event_id = e.event_id
                        WHERE s.sps >= 50.0 AND s.ecs < 50.0
                        ORDER BY s.sps DESC;
                        """
                    ).fetchall()
                ]
                return {
                    "title": "Elevated/High SPS events with Low ECS (< 50)",
                    "summary": (
                        f"Found {len(rows)} event(s) with SPS >= 50 and ECS < 50 "
                        "(check Stage 3 report for full threshold distribution)."
                    ),
                    "rows": rows,
                }

            if preset_id == "repeated_vehicles":
                rows = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT e.event_id, e.zone, e.activity_summary, e.observation_count,
                               e.status, COALESCE(e.first_seen, e.start_timestamp) AS first_seen,
                               COALESCE(e.last_seen, e.end_timestamp) AS last_seen,
                               s.sps, s.ecs
                        FROM events e
                        LEFT JOIN event_scores s ON s.event_id = e.event_id
                        WHERE e.object_category = 'vehicle' AND e.observation_count >= 2
                        ORDER BY e.observation_count DESC, first_seen ASC;
                        """
                    ).fetchall()
                ]
                return {
                    "title": "Repeated vehicle-category events (observation_count >= 2)",
                    "summary": (
                        f"Found {len(rows)} correlated vehicle-category event(s). "
                        "Note: repeated sightings do NOT confirm vehicle identity."
                    ),
                    "rows": rows,
                }

            if preset_id == "unresolved_restricted_gate":
                rows = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT e.event_id, e.object_category, e.status, e.observation_count,
                               e.activity_summary,
                               COALESCE(e.first_seen, e.start_timestamp) AS first_seen,
                               COALESCE(e.last_seen, e.end_timestamp) AS last_seen,
                               s.sps, s.ecs, s.severity_band
                        FROM events e
                        LEFT JOIN event_scores s ON s.event_id = e.event_id
                        WHERE e.zone = 'restricted_gate'
                          AND e.status NOT IN ('resolved', 'archived', 'closed')
                        ORDER BY COALESCE(s.sps, 0) DESC, first_seen ASC;
                        """
                    ).fetchall()
                ]
                return {
                    "title": "Unresolved events near restricted_gate",
                    "summary": f"Found {len(rows)} active/unresolved event(s) in zone restricted_gate.",
                    "rows": rows,
                }

            return {
                "title": "Unknown query preset",
                "summary": f"Unsupported preset_id: {preset_id}",
                "rows": [],
            }
        finally:
            conn.close()

    def get_video_summary_kpis(self) -> dict[str, Any]:
        """Return real video perception metrics when video tables are populated."""
        empty: dict[str, Any] = {
            "has_video_data": False,
            "videos_processed": 0,
            "frames_extracted": 0,
            "frames_processed": 0,
            "detection_instances": 0,
            "person_detections": 0,
            "vehicle_detections": 0,
            "other_detections": 0,
            "class_counts": {},
            "latest_run": None,
        }
        ok, _ = self.health_check()
        if not ok:
            return empty
        conn = _open_readonly(self.db_path)
        try:
            if not _table_exists(conn, "processing_runs"):
                return empty
            runs = conn.execute(
                "SELECT * FROM processing_runs ORDER BY started_at DESC;"
            ).fetchall()
            if not runs:
                return empty
            v_count = int(conn.execute("SELECT COUNT(*) FROM videos;").fetchone()[0])
            class_rows = conn.execute(
                "SELECT class_name, COUNT(*) AS cnt FROM detections GROUP BY class_name ORDER BY cnt DESC;"
            ).fetchall()
            class_counts = {str(r["class_name"]): int(r["cnt"]) for r in class_rows}
            latest = dict(runs[0])
            return {
                "has_video_data": True,
                "videos_processed": v_count,
                "frames_extracted": sum(int(r["total_extracted_frames"]) for r in runs),
                "frames_processed": sum(int(r["total_processed_frames"]) for r in runs),
                "detection_instances": sum(int(r["total_detection_instances"]) for r in runs),
                "person_detections": sum(int(r["person_detection_count"]) for r in runs),
                "vehicle_detections": sum(int(r["vehicle_detection_count"]) for r in runs),
                "other_detections": sum(int(r["other_detection_count"]) for r in runs),
                "class_counts": class_counts,
                "latest_run": latest,
            }
        finally:
            conn.close()

    def list_videos(self) -> list[dict[str, Any]]:
        """List stored real video metadata records."""
        ok, _ = self.health_check()
        if not ok:
            return []
        conn = _open_readonly(self.db_path)
        try:
            if not _table_exists(conn, "videos"):
                return []
            return [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM videos ORDER BY uploaded_at DESC;"
                ).fetchall()
            ]
        finally:
            conn.close()

    def list_processing_runs(self) -> list[dict[str, Any]]:
        """List real video processing runs."""
        ok, _ = self.health_check()
        if not ok:
            return []
        conn = _open_readonly(self.db_path)
        try:
            if not _table_exists(conn, "processing_runs"):
                return []
            return [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM processing_runs ORDER BY started_at DESC;"
                ).fetchall()
            ]
        finally:
            conn.close()

    def list_video_frames_with_detections(
        self, run_id: str | None = None, *, only_with_detections: bool = False
    ) -> list[dict[str, Any]]:
        """List extracted real video frames with linked detections and event IDs."""
        ok, _ = self.health_check()
        if not ok:
            return []
        conn = _open_readonly(self.db_path)
        try:
            if not _table_exists(conn, "video_frames"):
                return []
            has_eo = _table_exists(conn, "event_observations")
            eo_join = (
                "LEFT JOIN observations o ON o.frame_id = vf.frame_id "
                "LEFT JOIN event_observations eo ON eo.observation_id = o.observation_id"
                if has_eo
                else "LEFT JOIN observations o ON o.frame_id = vf.frame_id"
            )
            ev_col = "eo.event_id" if has_eo else "NULL AS event_id"
            where = "WHERE vf.processing_run_id = ?" if run_id else ""
            params = [run_id] if run_id else []
            rows = conn.execute(
                f"""
                SELECT
                    vf.*,
                    o.observation_id,
                    o.detector_confidence,
                    o.zone,
                    o.object_category,
                    o.activity,
                    o.telemetry_status,
                    o.quality,
                    f.description,
                    f.telemetry_id,
                    f.timestamp AS frame_timestamp,
                    f.metadata_json AS frame_metadata_json,
                    {ev_col}
                FROM video_frames vf
                LEFT JOIN frames f ON f.frame_id = vf.frame_id
                {eo_join}
                {where}
                ORDER BY vf.original_frame_index ASC;
                """,
                params,
            ).fetchall()
            out: list[dict[str, Any]] = []
            seen_frames: set[str] = set()
            has_track_col = any(
                str(c["name"]) == "track_id"
                for c in conn.execute("PRAGMA table_info(detections);").fetchall()
            )
            det_cols = (
                "detection_id, class_name, confidence, x_min, y_min, x_max, y_max, track_id"
                if has_track_col
                else "detection_id, class_name, confidence, x_min, y_min, x_max, y_max"
            )
            for r in rows:
                item = dict(r)
                fid = item["frame_id"]
                if fid in seen_frames:
                    continue
                seen_frames.add(fid)
                dets = [
                    dict(d)
                    for d in conn.execute(
                        f"SELECT {det_cols} "
                        "FROM detections WHERE frame_id = ? ORDER BY confidence DESC;",
                        (fid,),
                    ).fetchall()
                ]
                item["detections"] = dets
                item["detection_count"] = len(dets)
                if only_with_detections and not dets:
                    continue
                out.append(item)
            return out
        finally:
            conn.close()

    def get_detection_class_counts(self) -> dict[str, int]:
        """Return detection instance counts grouped by class name."""
        ok, _ = self.health_check()
        if not ok:
            return {}
        conn = _open_readonly(self.db_path)
        try:
            if not _table_exists(conn, "detections"):
                return {}
            rows = conn.execute(
                "SELECT class_name, COUNT(*) AS cnt FROM detections GROUP BY class_name ORDER BY cnt DESC;"
            ).fetchall()
            return {str(r["class_name"]): int(r["cnt"]) for r in rows}
        finally:
            conn.close()

    def get_frame_visual_paths(self, frame_ids: list[str]) -> list[dict[str, Any]]:
        """Return original & annotated image paths for a list of frame IDs."""
        if not frame_ids:
            return []
        ok, _ = self.health_check()
        if not ok:
            return []
        conn = _open_readonly(self.db_path)
        try:
            if not _table_exists(conn, "video_frames"):
                return []
            placeholders = ",".join("?" for _ in frame_ids)
            rows = conn.execute(
                f"SELECT frame_id, source_timestamp_ms, original_path, annotated_path "
                f"FROM video_frames WHERE frame_id IN ({placeholders}) "
                f"ORDER BY original_frame_index ASC;",
                frame_ids,
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def run_video_analyst_query(self, preset_id: str) -> dict[str, Any]:
        """Additional deterministic video-aware analyst query presets."""
        ok, msg = self.health_check()
        if not ok:
            return {"title": "Database unavailable", "summary": msg, "rows": []}
        conn = _open_readonly(self.db_path)
        try:
            if preset_id == "video_all_detections":
                if not _table_exists(conn, "detections"):
                    return {"title": "No video detections table", "summary": "Run video processing first.", "rows": []}
                rows = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT d.detection_id, d.frame_id, vf.source_timestamp_ms,
                               d.class_name, d.confidence, d.x_min, d.y_min, d.x_max, d.y_max,
                               eo.event_id
                        FROM detections d
                        JOIN video_frames vf ON vf.frame_id = d.frame_id
                        LEFT JOIN observations o ON o.frame_id = d.frame_id
                        LEFT JOIN event_observations eo ON eo.observation_id = o.observation_id
                        ORDER BY vf.source_timestamp_ms ASC, d.confidence DESC;
                        """
                    ).fetchall()
                ]
                return {
                    "title": "All Real-Video Object Detections",
                    "summary": f"Found {len(rows)} detection instance(s) across extracted frames (no cross-frame identity implied).",
                    "rows": rows,
                }
            if preset_id == "video_person_detections":
                if not _table_exists(conn, "detections"):
                    return {"title": "No video detections", "summary": "No detections available in this dataset.", "rows": []}
                rows = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT d.detection_id, d.frame_id, vf.source_timestamp_ms,
                               d.confidence, d.x_min, d.y_min, d.x_max, d.y_max
                        FROM detections d
                        JOIN video_frames vf ON vf.frame_id = d.frame_id
                        WHERE d.class_name = 'person'
                        ORDER BY vf.source_timestamp_ms ASC;
                        """
                    ).fetchall()
                ]
                return {
                    "title": "Person Detection Instances",
                    "summary": f"Found {len(rows)} person detection instance(s) (NOT unique tracked individuals).",
                    "rows": rows,
                }
            if preset_id == "video_vehicle_detections":
                if not _table_exists(conn, "detections"):
                    return {"title": "No video detections", "summary": "No detections available in this dataset.", "rows": []}
                rows = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT d.detection_id, d.frame_id, vf.source_timestamp_ms,
                               d.class_name, d.confidence, d.x_min, d.y_min, d.x_max, d.y_max
                        FROM detections d
                        JOIN video_frames vf ON vf.frame_id = d.frame_id
                        WHERE d.class_name IN ('bicycle', 'car', 'motorcycle', 'bus', 'truck')
                        ORDER BY vf.source_timestamp_ms ASC;
                        """
                    ).fetchall()
                ]
                return {
                    "title": "Vehicle Detection Instances",
                    "summary": f"Found {len(rows)} vehicle detection instance(s) (NOT unique tracked vehicles).",
                    "rows": rows,
                }
            return self.run_structured_analyst_query(preset_id)
        finally:
            conn.close()
