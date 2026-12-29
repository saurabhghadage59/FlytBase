"""Repository classes isolating SQLite persistence from business logic."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

from sentinel.app.schemas import (
    Alert,
    Event,
    Frame,
    Observation,
    Telemetry,
)


def _to_iso_utc(value: datetime | None) -> str | None:
    """Serialize a timezone-aware datetime to ISO-8601 UTC string."""
    if value is None:
        return None
    return value.astimezone(timezone.utc).isoformat()


def _dumps_json(value: Any) -> str:
    """Serialize a Python object deterministically as JSON."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


class TelemetryRepository:
    """Data access methods for the ``telemetry`` table."""

    @staticmethod
    def insert_if_absent(conn: sqlite3.Connection, record: Telemetry) -> bool:
        """Insert a telemetry record using the explicit ``skip`` duplicate policy.

        Args:
            conn: Active transactional SQLite connection.
            record: Validated ``Telemetry`` model.

        Returns:
            ``True`` if inserted; ``False`` if skipped as a duplicate primary key.
        """
        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO telemetry (
                telemetry_id, timestamp, drone_id, latitude, longitude,
                altitude_m, heading_deg, speed_mps, battery_pct,
                gimbal_pitch_deg, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                record.telemetry_id,
                _to_iso_utc(record.timestamp),
                record.drone_id,
                record.latitude,
                record.longitude,
                record.altitude_m,
                record.heading_deg,
                record.speed_mps,
                record.battery_pct,
                record.gimbal_pitch_deg,
                _dumps_json(record.metadata),
            ),
        )
        return cursor.rowcount == 1

    @staticmethod
    def get_by_id(
        conn: sqlite3.Connection, telemetry_id: str
    ) -> Telemetry | None:
        """Fetch a telemetry record by primary key.

        Args:
            conn: Active SQLite connection.
            telemetry_id: Primary key identifier.

        Returns:
            ``Telemetry`` model if found, otherwise ``None``.
        """
        row = conn.execute(
            "SELECT * FROM telemetry WHERE telemetry_id = ?;",
            (telemetry_id,),
        ).fetchone()
        if row is None:
            return None
        return Telemetry(
            telemetry_id=row["telemetry_id"],
            timestamp=datetime.fromisoformat(row["timestamp"]),
            drone_id=row["drone_id"],
            latitude=row["latitude"],
            longitude=row["longitude"],
            altitude_m=row["altitude_m"],
            heading_deg=row["heading_deg"],
            speed_mps=row["speed_mps"],
            battery_pct=row["battery_pct"],
            gimbal_pitch_deg=row["gimbal_pitch_deg"],
            metadata=json.loads(row["metadata_json"]),
        )


class FrameRepository:
    """Data access methods for the ``frames`` table."""

    @staticmethod
    def insert_if_absent(conn: sqlite3.Connection, record: Frame) -> bool:
        """Insert a frame record using the explicit ``skip`` duplicate policy.

        Args:
            conn: Active transactional SQLite connection.
            record: Validated ``Frame`` model.

        Returns:
            ``True`` if inserted; ``False`` if skipped as a duplicate primary key.
        """
        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO frames (
                frame_id, timestamp, description, object_category, activity,
                zone, telemetry_id, source_type, source_ref, camera_id,
                drone_id, sequence_index, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                record.frame_id,
                _to_iso_utc(record.timestamp),
                record.description,
                record.object_category.value if record.object_category else None,
                record.activity,
                record.zone.value,
                record.telemetry_id,
                record.source_type.value,
                record.source_ref,
                record.camera_id,
                record.drone_id,
                record.sequence_index,
                _dumps_json(record.metadata),
            ),
        )
        return cursor.rowcount == 1

    @staticmethod
    def get_by_id(conn: sqlite3.Connection, frame_id: str) -> Frame | None:
        """Fetch a frame record by primary key."""
        row = conn.execute(
            "SELECT * FROM frames WHERE frame_id = ?;",
            (frame_id,),
        ).fetchone()
        if row is None:
            return None
        return Frame(
            frame_id=row["frame_id"],
            timestamp=datetime.fromisoformat(row["timestamp"]),
            description=row["description"],
            object_category=row["object_category"],
            activity=row["activity"],
            zone=row["zone"],
            telemetry_id=row["telemetry_id"],
            source_type=row["source_type"],
            source_ref=row["source_ref"],
            camera_id=row["camera_id"],
            drone_id=row["drone_id"],
            sequence_index=row["sequence_index"],
            metadata=json.loads(row["metadata_json"]),
        )


class ObservationRepository:
    """Data access methods for the ``observations`` table."""

    @staticmethod
    def insert_if_absent(conn: sqlite3.Connection, record: Observation) -> bool:
        """Insert an observation record using the explicit ``skip`` duplicate policy.

        Args:
            conn: Active transactional SQLite connection.
            record: Validated ``Observation`` model.

        Returns:
            ``True`` if inserted; ``False`` if skipped due to duplicate key.
        """
        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO observations (
                observation_id, frame_id, timestamp, zone, object_category,
                activity, detector_confidence, telemetry_status, quality,
                source_ref, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                record.observation_id,
                record.frame_id,
                _to_iso_utc(record.timestamp),
                record.zone.value,
                record.object_category.value if record.object_category else None,
                record.activity,
                record.detector_confidence,
                record.telemetry_status.value,
                record.quality.value,
                record.source_ref,
                _dumps_json(record.metadata),
            ),
        )
        return cursor.rowcount == 1

    @staticmethod
    def list_uncorrelated_with_context(conn: sqlite3.Connection) -> list[dict[str, Any]]:
        """Return observations not yet linked in ``event_observations`` with frame/telemetry context.

        Ordered deterministically by ``(timestamp ASC, observation_id ASC)`` while
        never modifying or discarding historical frame records.
        """
        rows = conn.execute(
            """
            SELECT
                o.observation_id,
                o.frame_id,
                o.timestamp AS obs_timestamp,
                o.zone,
                o.object_category,
                o.activity,
                o.detector_confidence,
                o.telemetry_status,
                o.quality,
                o.source_ref,
                o.metadata_json AS obs_metadata_json,
                f.description AS frame_description,
                f.telemetry_id,
                f.drone_id,
                f.camera_id,
                f.sequence_index,
                f.metadata_json AS frame_metadata_json,
                t.latitude AS tel_latitude,
                t.longitude AS tel_longitude,
                t.altitude_m AS tel_altitude_m,
                t.heading_deg AS tel_heading_deg,
                t.speed_mps AS tel_speed_mps,
                t.battery_pct AS tel_battery_pct
            FROM observations o
            JOIN frames f ON f.frame_id = o.frame_id
            LEFT JOIN telemetry t ON t.telemetry_id = f.telemetry_id
            LEFT JOIN event_observations eo ON eo.observation_id = o.observation_id
            WHERE eo.observation_id IS NULL
            ORDER BY o.timestamp ASC, o.observation_id ASC;
            """
        ).fetchall()
        return [dict(row) for row in rows]


def _row_to_event(row: sqlite3.Row) -> Event:
    """Convert a SQLite row from ``events`` into a validated ``Event`` model."""
    return Event(
        event_id=row["event_id"],
        start_timestamp=datetime.fromisoformat(row["start_timestamp"]),
        end_timestamp=datetime.fromisoformat(row["end_timestamp"]) if row["end_timestamp"] else None,
        zone=row["zone"],
        object_category=row["object_category"],
        summary=row["summary"],
        status=row["status"],
        source_frame_ids=json.loads(row["source_frame_ids_json"]),
        activity_summary=row["activity_summary"] or "",
        first_seen=datetime.fromisoformat(row["first_seen"]) if row["first_seen"] else None,
        last_seen=datetime.fromisoformat(row["last_seen"]) if row["last_seen"] else None,
        observation_count=int(row["observation_count"] or 0),
        telemetry_ids=json.loads(row["telemetry_ids_json"] or "[]"),
        correlation_rationale=row["correlation_rationale"] or "",
        created_at=datetime.fromisoformat(row["created_at"]) if row["created_at"] else None,
        updated_at=datetime.fromisoformat(row["updated_at"]) if row["updated_at"] else None,
        metadata=json.loads(row["metadata_json"]),
    )


class EventRepository:
    """Data access methods for the ``events`` table."""

    @staticmethod
    def insert_if_absent(conn: sqlite3.Connection, record: Event) -> bool:
        """Insert an event record if its primary key does not already exist."""
        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO events (
                event_id, start_timestamp, end_timestamp, zone,
                object_category, summary, status, source_frame_ids_json,
                metadata_json, activity_summary, first_seen, last_seen,
                observation_count, telemetry_ids_json, correlation_rationale,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                record.event_id,
                _to_iso_utc(record.start_timestamp),
                _to_iso_utc(record.end_timestamp),
                record.zone.value,
                record.object_category.value if record.object_category else None,
                record.summary,
                record.status.value,
                _dumps_json(record.source_frame_ids),
                _dumps_json(record.metadata),
                record.activity_summary,
                _to_iso_utc(record.first_seen or record.start_timestamp),
                _to_iso_utc(record.last_seen or record.end_timestamp or record.start_timestamp),
                record.observation_count,
                _dumps_json(record.telemetry_ids),
                record.correlation_rationale,
                _to_iso_utc(record.created_at),
                _to_iso_utc(record.updated_at),
            ),
        )
        return cursor.rowcount == 1

    @staticmethod
    def update(conn: sqlite3.Connection, record: Event) -> None:
        """Persist updated fields of an existing event record."""
        conn.execute(
            """
            UPDATE events
            SET start_timestamp = ?,
                end_timestamp = ?,
                zone = ?,
                object_category = ?,
                summary = ?,
                status = ?,
                source_frame_ids_json = ?,
                metadata_json = ?,
                activity_summary = ?,
                first_seen = ?,
                last_seen = ?,
                observation_count = ?,
                telemetry_ids_json = ?,
                correlation_rationale = ?,
                updated_at = ?
            WHERE event_id = ?;
            """,
            (
                _to_iso_utc(record.start_timestamp),
                _to_iso_utc(record.end_timestamp),
                record.zone.value,
                record.object_category.value if record.object_category else None,
                record.summary,
                record.status.value,
                _dumps_json(record.source_frame_ids),
                _dumps_json(record.metadata),
                record.activity_summary,
                _to_iso_utc(record.first_seen or record.start_timestamp),
                _to_iso_utc(record.last_seen or record.end_timestamp or record.start_timestamp),
                record.observation_count,
                _dumps_json(record.telemetry_ids),
                record.correlation_rationale,
                _to_iso_utc(record.updated_at),
                record.event_id,
            ),
        )

    @staticmethod
    def get_by_id(conn: sqlite3.Connection, event_id: str) -> Event | None:
        """Fetch an event record by primary key."""
        row = conn.execute(
            "SELECT * FROM events WHERE event_id = ?;", (event_id,)
        ).fetchone()
        return _row_to_event(row) if row is not None else None

    @staticmethod
    def list_all(conn: sqlite3.Connection) -> list[Event]:
        """Return all events ordered by start timestamp and event ID."""
        rows = conn.execute(
            "SELECT * FROM events ORDER BY start_timestamp ASC, event_id ASC;"
        ).fetchall()
        return [_row_to_event(row) for row in rows]

    @staticmethod
    def list_active(conn: sqlite3.Connection) -> list[Event]:
        """Return events that are neither ``resolved`` nor ``archived`` nor ``closed``."""
        rows = conn.execute(
            """
            SELECT * FROM events
            WHERE status NOT IN ('resolved', 'archived', 'closed')
            ORDER BY last_seen DESC, event_id ASC;
            """
        ).fetchall()
        return [_row_to_event(row) for row in rows]


class EventObservationRepository:
    """Data access methods for the ``event_observations`` junction table."""

    @staticmethod
    def link_if_absent(
        conn: sqlite3.Connection,
        observation_id: str,
        event_id: str,
        frame_id: str,
        link_type: str,
        rationale: str,
        match_strength: float | None = None,
        linked_at: datetime | None = None,
    ) -> bool:
        """Associate an observation with a single event (idempotent PK guard)."""
        ts = linked_at or datetime.now(timezone.utc)
        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO event_observations (
                observation_id, event_id, frame_id, link_type,
                match_strength, rationale, linked_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (
                observation_id,
                event_id,
                frame_id,
                link_type,
                match_strength,
                rationale[:2000],
                _to_iso_utc(ts),
            ),
        )
        return cursor.rowcount == 1

    @staticmethod
    def list_for_event(conn: sqlite3.Connection, event_id: str) -> list[dict[str, Any]]:
        """Return all observation links for a given event."""
        rows = conn.execute(
            """
            SELECT * FROM event_observations
            WHERE event_id = ?
            ORDER BY linked_at ASC, observation_id ASC;
            """,
            (event_id,),
        ).fetchall()
        return [dict(row) for row in rows]


class EventLifecycleTransitionRepository:
    """Immutable audit log repository for event lifecycle transitions."""

    @staticmethod
    def record(
        conn: sqlite3.Connection,
        event_id: str,
        from_status: str | None,
        to_status: str,
        trigger_rule: str,
        rationale: str,
        supporting_observation_id: str | None = None,
        transitioned_at: datetime | None = None,
    ) -> int:
        """Record a validated lifecycle transition."""
        ts = transitioned_at or datetime.now(timezone.utc)
        cursor = conn.execute(
            """
            INSERT INTO event_lifecycle_transitions (
                event_id, from_status, to_status, trigger_rule,
                rationale, supporting_observation_id, transitioned_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (
                event_id,
                from_status,
                to_status,
                trigger_rule,
                rationale[:2000],
                supporting_observation_id,
                _to_iso_utc(ts),
            ),
        )
        return int(cursor.lastrowid)

    @staticmethod
    def list_for_event(conn: sqlite3.Connection, event_id: str) -> list[dict[str, Any]]:
        """Return ordered transition history for a given event."""
        rows = conn.execute(
            """
            SELECT * FROM event_lifecycle_transitions
            WHERE event_id = ?
            ORDER BY transition_id ASC;
            """,
            (event_id,),
        ).fetchall()
        return [dict(row) for row in rows]


class CorrelationDecisionRepository:
    """Audit repository recording why each observation created or joined an event."""

    @staticmethod
    def record_if_absent(
        conn: sqlite3.Connection,
        observation_id: str,
        event_id: str,
        decision: str,
        rationale: str,
        factors: dict[str, Any],
        candidate_event_id: str | None = None,
        decided_at: datetime | None = None,
    ) -> bool:
        """Persist a correlation decision audit row (unique per observation)."""
        ts = decided_at or datetime.now(timezone.utc)
        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO correlation_decisions (
                observation_id, event_id, decision, candidate_event_id,
                factors_json, rationale, decided_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (
                observation_id,
                event_id,
                decision,
                candidate_event_id,
                _dumps_json(factors),
                rationale[:2000],
                _to_iso_utc(ts),
            ),
        )
        return cursor.rowcount == 1

    @staticmethod
    def list_for_event(conn: sqlite3.Connection, event_id: str) -> list[dict[str, Any]]:
        """Return all correlation decisions pointing to ``event_id``."""
        rows = conn.execute(
            """
            SELECT * FROM correlation_decisions
            WHERE event_id = ?
            ORDER BY decision_id ASC;
            """,
            (event_id,),
        ).fetchall()
        return [dict(row) for row in rows]


class AlertRepository:
    """Data access methods for the ``alerts`` table (ready for Stage 2)."""

    @staticmethod
    def insert_if_absent(conn: sqlite3.Connection, record: Alert) -> bool:
        """Insert an alert record if its primary key does not already exist."""
        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO alerts (
                alert_id, event_id, created_at, zone, severity, status,
                title, rationale, evidence_frame_ids_json, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                record.alert_id,
                record.event_id,
                _to_iso_utc(record.created_at),
                record.zone.value,
                record.severity.value,
                record.status.value,
                record.title,
                record.rationale,
                _dumps_json(record.evidence_frame_ids),
                _dumps_json(record.metadata),
            ),
        )
        return cursor.rowcount == 1


class IngestionRejectionRepository:
    """Audit repository storing invalid ingestion payloads without silent drops."""

    @staticmethod
    def record(
        conn: sqlite3.Connection,
        record_type: str,
        raw_identifier: str | None,
        reason: str,
        raw_payload: Any,
    ) -> int:
        """Persist an invalid record along with the validation failure reason.

        Args:
            conn: Active transactional SQLite connection.
            record_type: Logical record type (e.g., ``frame``, ``telemetry``).
            raw_identifier: Optional extracted identifier string if available.
            reason: Validation or ingestion failure summary.
            raw_payload: Original raw record object.

        Returns:
            Auto-incremented ``rejection_id``.
        """
        cursor = conn.execute(
            """
            INSERT INTO ingestion_rejections (
                record_type, raw_identifier, reason, raw_payload_json, ingested_at
            ) VALUES (?, ?, ?, ?, ?);
            """,
            (
                record_type,
                raw_identifier,
                reason[:2000],
                _dumps_json(raw_payload),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        return int(cursor.lastrowid)
