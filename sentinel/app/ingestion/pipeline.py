"""Validated, idempotent ingestion pipeline for Sentinel Stage 1."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from sentinel.app.ingestion.loader import DatasetLoader
from sentinel.app.schemas import (
    Frame,
    Observation,
    ObservationQuality,
    Telemetry,
    TelemetryStatus,
)
from sentinel.app.storage import (
    DatabaseManager,
    FrameRepository,
    IngestionRejectionRepository,
    ObservationRepository,
    TelemetryRepository,
)

logger = logging.getLogger("sentinel.ingestion.pipeline")


class EntityIngestionStats(BaseModel):
    """Per-entity ingestion counters."""

    total_input: int = 0
    valid: int = 0
    stored: int = 0
    invalid: int = 0
    duplicates: int = 0


class IngestionReport(BaseModel):
    """Summary report returned by ``IngestionPipeline.run``."""

    # Primary frame-focused metrics required by Stage 1 contract
    total_input_records: int = 0
    valid_records: int = 0
    stored_records: int = 0
    invalid_records: int = 0
    duplicate_records: int = 0
    missing_telemetry_records: int = 0

    # Additional observability breakdowns
    partial_telemetry_records: int = 0
    observations_stored: int = 0
    telemetry_stats: EntityIngestionStats = Field(default_factory=EntityIngestionStats)
    frame_stats: EntityIngestionStats = Field(default_factory=EntityIngestionStats)
    invalid_entries: list[dict[str, Any]] = Field(default_factory=list)


def _extract_raw_id(record: Any, key: str) -> str | None:
    """Safely extract an identifier string from an unvalidated record."""
    if isinstance(record, dict) and key in record and record[key] is not None:
        return str(record[key])[:128]
    return None


def _derive_observation_quality(frame: Frame) -> ObservationQuality:
    """Map explicit frame metadata flags to ``ObservationQuality``.

    Does not infer identity or run any Stage 2 intelligence logic.
    """
    raw_flag = frame.metadata.get("quality_flag")
    if raw_flag == ObservationQuality.CONFLICTING.value:
        return ObservationQuality.CONFLICTING
    if raw_flag == ObservationQuality.INCOMPLETE.value:
        return ObservationQuality.INCOMPLETE
    return ObservationQuality.COMPLETE


class IngestionPipeline:
    """Reads, validates, stores, and audits telemetry and frame records."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        """Initialize the pipeline with a configured ``DatabaseManager``.

        Args:
            db_manager: Database manager used for persistence and audit logs.
        """
        self.db_manager = db_manager

    def ingest_records(
        self,
        raw_frames: list[Any],
        raw_telemetry: list[Any] | None = None,
    ) -> IngestionReport:
        """Validate and persist in-memory raw frame and telemetry records.

        Telemetry records are ingested first so foreign-key links from frames
        resolve deterministically. Invalid entries are recorded in the
        ``ingestion_rejections`` table rather than silently discarded.

        Args:
            raw_frames: Sequence of unvalidated frame payloads.
            raw_telemetry: Optional sequence of unvalidated telemetry payloads.

        Returns:
            Populated ``IngestionReport`` with exact ingestion statistics.
        """
        self.db_manager.initialize()
        report = IngestionReport()
        telemetry_payloads = raw_telemetry or []

        with self.db_manager.transaction() as conn:
            telemetry_index: dict[str, Telemetry] = {}

            # 1. Ingest telemetry records first
            for raw in telemetry_payloads:
                report.telemetry_stats.total_input += 1
                try:
                    tel = Telemetry.model_validate(raw)
                except ValidationError as exc:
                    reason = "; ".join(err["msg"] for err in exc.errors())
                    raw_id = _extract_raw_id(raw, "telemetry_id")
                    report.telemetry_stats.invalid += 1
                    IngestionRejectionRepository.record(
                        conn,
                        record_type="telemetry",
                        raw_identifier=raw_id,
                        reason=reason,
                        raw_payload=raw,
                    )
                    report.invalid_entries.append(
                        {
                            "record_type": "telemetry",
                            "raw_identifier": raw_id,
                            "reason": reason,
                        }
                    )
                    continue

                report.telemetry_stats.valid += 1
                telemetry_index[tel.telemetry_id] = tel

                inserted = TelemetryRepository.insert_if_absent(conn, tel)
                if inserted:
                    report.telemetry_stats.stored += 1
                else:
                    report.telemetry_stats.duplicates += 1

            # 2. Ingest frame records and derive normalized observations
            for raw in raw_frames:
                report.frame_stats.total_input += 1
                try:
                    frame = Frame.model_validate(raw)
                except ValidationError as exc:
                    reason = "; ".join(err["msg"] for err in exc.errors())
                    raw_id = _extract_raw_id(raw, "frame_id")
                    report.frame_stats.invalid += 1
                    IngestionRejectionRepository.record(
                        conn,
                        record_type="frame",
                        raw_identifier=raw_id,
                        reason=reason,
                        raw_payload=raw,
                    )
                    report.invalid_entries.append(
                        {
                            "record_type": "frame",
                            "raw_identifier": raw_id,
                            "reason": reason,
                        }
                    )
                    continue

                report.frame_stats.valid += 1

                # Determine telemetry link status without failing valid frames
                # whose telemetry snapshot is absent.
                linked_tel: Telemetry | None = None
                if frame.telemetry_id is not None:
                    linked_tel = telemetry_index.get(frame.telemetry_id)
                    if linked_tel is None:
                        linked_tel = TelemetryRepository.get_by_id(
                            conn, frame.telemetry_id
                        )

                if frame.telemetry_id is None or linked_tel is None:
                    tel_status = TelemetryStatus.MISSING
                    report.missing_telemetry_records += 1
                    if frame.telemetry_id is not None and linked_tel is None:
                        reason = f"Referenced telemetry_id '{frame.telemetry_id}' not found."
                        report.frame_stats.invalid += 1
                        report.frame_stats.valid -= 1
                        IngestionRejectionRepository.record(
                            conn,
                            record_type="frame",
                            raw_identifier=frame.frame_id,
                            reason=reason,
                            raw_payload=raw,
                        )
                        report.invalid_entries.append(
                            {
                                "record_type": "frame",
                                "raw_identifier": frame.frame_id,
                                "reason": reason,
                            }
                        )
                        continue
                elif linked_tel.is_partial:
                    tel_status = TelemetryStatus.PARTIAL
                    report.partial_telemetry_records += 1
                else:
                    tel_status = TelemetryStatus.PRESENT

                inserted = FrameRepository.insert_if_absent(conn, frame)
                if not inserted:
                    report.frame_stats.duplicates += 1
                    continue

                report.frame_stats.stored += 1

                observation = Observation(
                    observation_id=f"OBS-{frame.frame_id}",
                    frame_id=frame.frame_id,
                    timestamp=frame.timestamp,
                    zone=frame.zone,
                    object_category=frame.object_category,
                    activity=frame.activity,
                    detector_confidence=None,
                    telemetry_status=tel_status,
                    quality=_derive_observation_quality(frame),
                    source_ref=frame.source_ref,
                    metadata={
                        key: val
                        for key, val in frame.metadata.items()
                        if key in {"visibility", "lighting", "quality_flag", "telemetry_note"}
                    },
                )
                if ObservationRepository.insert_if_absent(conn, observation):
                    report.observations_stored += 1

        report.total_input_records = report.frame_stats.total_input
        report.valid_records = report.frame_stats.valid
        report.stored_records = report.frame_stats.stored
        report.invalid_records = report.frame_stats.invalid
        report.duplicate_records = report.frame_stats.duplicates

        logger.info(
            "Ingestion complete: input=%d valid=%d stored=%d duplicates=%d "
            "invalid=%d missing_telemetry=%d partial_telemetry=%d",
            report.total_input_records,
            report.valid_records,
            report.stored_records,
            report.duplicate_records,
            report.invalid_records,
            report.missing_telemetry_records,
            report.partial_telemetry_records,
        )
        return report

    def run(
        self,
        frames_path: Path | str,
        telemetry_path: Path | str | None = None,
    ) -> IngestionReport:
        """Load JSON datasets from disk and run the ingestion pipeline.

        Args:
            frames_path: Path to the frames JSON array file.
            telemetry_path: Optional path to the telemetry JSON array file.

        Returns:
            ``IngestionReport`` summarizing the completed run.
        """
        raw_frames = DatasetLoader.load_json_array(frames_path)
        raw_telemetry = (
            DatasetLoader.load_json_array(telemetry_path)
            if telemetry_path is not None
            else []
        )
        return self.ingest_records(raw_frames=raw_frames, raw_telemetry=raw_telemetry)
