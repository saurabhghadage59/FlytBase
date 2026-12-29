"""Stage 6 end-to-end integration: real video perception -> existing Sentinel intelligence.

Preserves all Stage 2 correlation rules, Stage 3 SPS/ECS formulas, evidence
bundle logic, and deterministic alert rules completely unchanged.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from sentinel.app.config import PROJECT_ROOT
from sentinel.app.intelligence import EventMemoryService, TemporalProcessingReport
from sentinel.app.perception.detector import DetectorConfig, DetectorProtocol
from sentinel.app.perception.frame_extractor import FrameExtractionConfig
from sentinel.app.perception.processing_service import (
    ProcessingResult,
    VideoProcessingService,
)
from sentinel.app.schemas import ZoneId
from sentinel.app.scoring import ScoringAndAlertService, ScoringRunReport
from sentinel.app.storage import DatabaseManager

logger = logging.getLogger("sentinel.perception.integration")


class VideoIntelligenceReport(BaseModel):
    """Combined result from running perception + unchanged Stage 2/3 intelligence."""

    processing: ProcessingResult
    temporal: TemporalProcessingReport | None = None
    scoring: ScoringRunReport | None = None


class VideoIntelligencePipeline:
    """Connects Stage 5 video perception directly into unchanged Stage 2/3 services."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        *,
        data_root: Path | None = None,
        detector: DetectorProtocol | None = None,
        detector_config: DetectorConfig | None = None,
        extraction_config: FrameExtractionConfig | None = None,
    ) -> None:
        self.db_manager = db_manager
        self.video_service = VideoProcessingService(
            db_manager,
            data_root=data_root or (PROJECT_ROOT / "data"),
            detector=detector,
            detector_config=detector_config,
            extraction_config=extraction_config,
        )
        self.event_memory = EventMemoryService(db_manager)
        self.scoring_service = ScoringAndAlertService(db_manager)

    def run_intelligence_on_existing_observations(
        self,
    ) -> tuple[TemporalProcessingReport, ScoringRunReport]:
        """Execute unchanged Stage 2 temporal correlation and Stage 3 SPS/ECS/alerts."""
        temporal_report = self.event_memory.process_uncorrelated()
        scoring_report = self.scoring_service.run()
        return temporal_report, scoring_report

    def process_video_end_to_end(
        self,
        source_video_path: Path | str,
        *,
        original_filename: str | None = None,
        zone: ZoneId = ZoneId.PARKING,
        copy_to_storage: bool = True,
        run_id: str | None = None,
    ) -> VideoIntelligenceReport:
        """Run complete chain: Video -> Frames -> Detections -> Observations -> Events -> SPS/ECS -> Alerts."""
        proc_res = self.video_service.process_video(
            source_video_path,
            original_filename=original_filename,
            zone=zone,
            copy_to_storage=copy_to_storage,
            run_id=run_id,
            persist_to_core_tables=True,
        )
        if proc_res.status == "failed":
            return VideoIntelligenceReport(processing=proc_res)

        temporal_res, scoring_res = self.run_intelligence_on_existing_observations()
        logger.info(
            "Stage 6 E2E complete for %s: dets=%d events_created=%d alerts_created=%d",
            proc_res.video_id,
            proc_res.total_detection_instances,
            temporal_res.events_created,
            scoring_res.alerts_created,
        )
        return VideoIntelligenceReport(
            processing=proc_res,
            temporal=temporal_res,
            scoring=scoring_res,
        )


def build_video_traceability_report(
    db_manager: DatabaseManager, video_id: str
) -> list[dict[str, Any]]:
    """Trace every frame of ``video_id`` through Detection -> Observation -> Event -> Score -> Alert."""
    with db_manager.transaction() as conn:
        rows = conn.execute(
            """
            SELECT
                vf.video_id,
                vf.frame_id,
                vf.original_frame_index,
                vf.source_timestamp_ms,
                vf.original_path,
                vf.annotated_path,
                o.observation_id,
                o.object_category,
                o.detector_confidence,
                o.telemetry_status,
                o.quality,
                eo.event_id,
                e.status AS event_status,
                s.sps,
                s.ecs,
                s.severity_band,
                eb.bundle_id,
                (SELECT COUNT(*) FROM detections d WHERE d.frame_id = vf.frame_id) AS detection_count,
                (SELECT COUNT(*) FROM alerts a WHERE a.event_id = eo.event_id) AS alert_count
            FROM video_frames vf
            LEFT JOIN observations o ON o.frame_id = vf.frame_id
            LEFT JOIN event_observations eo ON eo.observation_id = o.observation_id
            LEFT JOIN events e ON e.event_id = eo.event_id
            LEFT JOIN event_scores s ON s.event_id = e.event_id
            LEFT JOIN evidence_bundles eb ON eb.event_id = e.event_id
            WHERE vf.video_id = ?
            ORDER BY vf.original_frame_index ASC;
            """,
            (video_id,),
        ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            dets = conn.execute(
                "SELECT detection_id, class_name, confidence, x_min, y_min, x_max, y_max "
                "FROM detections WHERE frame_id = ? ORDER BY confidence DESC;",
                (item["frame_id"],),
            ).fetchall()
            item["detections"] = [dict(d) for d in dets]
            results.append(item)
        return results
