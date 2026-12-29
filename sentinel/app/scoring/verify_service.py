"""Real VERIFY stage: samples extra frames at a higher rate, reruns perception,
rescores with unchanged SPS/ECS, and resolves to ALERT, LOG, or HUMAN_REVIEW.

Stores before and after values in SQLite ``verify_records``. Never counts
VERIFY itself as an alert.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from sentinel.app.intelligence.policy import ObservationContext
from sentinel.app.perception.detector import DetectorProtocol
from sentinel.app.perception.video_reader import VideoReader
from sentinel.app.schemas.common import ObservationQuality, TelemetryStatus
from sentinel.app.scoring.alerts import AlertRuleEngine
from sentinel.app.scoring.ecs import ECSCalculator
from sentinel.app.scoring.outcomes import SecurityOutcome, classify_outcome
from sentinel.app.scoring.sps import SPSCalculator
from sentinel.app.storage import DatabaseManager

logger = logging.getLogger("sentinel.scoring.verify")


class VerifyResult(BaseModel):
    """Before/after audit record produced by real VERIFY extra-frame inspection."""

    verify_id: str
    event_id: str
    video_id: str | None = None
    before_sps: float = Field(..., ge=0.0, le=100.0)
    before_ecs: float = Field(..., ge=0.0, le=100.0)
    before_outcome: str = SecurityOutcome.VERIFY.value
    extra_frames_sampled: int = 0
    extra_detections_found: int = 0
    after_sps: float = Field(..., ge=0.0, le=100.0)
    after_ecs: float = Field(..., ge=0.0, le=100.0)
    final_outcome: str  # "ALERT" | "LOG" | "HUMAN_REVIEW"
    rationale: str
    verified_at: datetime


class VerifyService:
    """Performs targeted higher-rate re-sampling when an event enters VERIFY."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        *,
        window_pad_ms: float = 2000.0,
        high_rate_interval_ms: float = 500.0,
        max_extra_frames: int = 6,
    ) -> None:
        self.db_manager = db_manager
        self.window_pad_ms = window_pad_ms
        self.high_rate_interval_ms = high_rate_interval_ms
        self.max_extra_frames = max_extra_frames
        self.sps_calc = SPSCalculator()
        self.ecs_calc = ECSCalculator()
        self.alert_engine = AlertRuleEngine()

    def verify_event(
        self,
        event: Any,
        base_observations: list[ObservationContext],
        *,
        video_path: Path | str | None = None,
        video_id: str | None = None,
        center_timestamp_ms: float | None = None,
        detector: DetectorProtocol | None = None,
        output_dir: Path | None = None,
    ) -> VerifyResult:
        """Sample extra frames around the event window, rescore, and persist before/after."""
        self.db_manager.initialize()
        before_sps = self.sps_calc.calculate(event, base_observations)
        before_ecs = self.ecs_calc.calculate(event, base_observations)

        extra_obs: list[ObservationContext] = []
        extra_dets = 0

        if (
            video_path is not None
            and detector is not None
            and center_timestamp_ms is not None
            and Path(video_path).is_file()
        ):
            import cv2

            detector.initialize()
            target_dir = output_dir or (Path(video_path).parent / "_verify_frames")
            target_dir.mkdir(parents=True, exist_ok=True)
            low_ms = max(0.0, center_timestamp_ms - self.window_pad_ms)
            high_ms = center_timestamp_ms + self.window_pad_ms
            last_ms: float | None = None

            with VideoReader(video_path) as reader:
                for raw in reader.iter_frames():
                    if len(extra_obs) >= self.max_extra_frames:
                        break
                    if raw.source_timestamp_ms is None:
                        continue
                    if raw.source_timestamp_ms < low_ms:
                        continue
                    if raw.source_timestamp_ms > high_ms:
                        break
                    if last_ms is not None and (raw.source_timestamp_ms - last_ms) < self.high_rate_interval_ms:
                        continue

                    last_ms = raw.source_timestamp_ms
                    fid = f"VRF-{event.event_id}-{len(extra_obs)+1:02d}"
                    img_path = target_dir / f"{fid}.jpg"
                    cv2.imwrite(str(img_path), raw.image)
                    det_res = detector.detect(img_path, fid)
                    extra_dets += len(det_res.detections)
                    ts = (event.first_seen or event.start_timestamp) + timedelta(
                        milliseconds=(raw.source_timestamp_ms - center_timestamp_ms)
                    )
                    extra_obs.append(
                        ObservationContext(
                            observation_id=f"OBS-{fid}",
                            frame_id=fid,
                            timestamp=ts.astimezone(timezone.utc),
                            zone=event.zone,
                            object_category=event.object_category if det_res.detections else None,
                            activity="verify_resample" if det_res.detections else "scene_clear",
                            quality=ObservationQuality.COMPLETE,
                            telemetry_status=TelemetryStatus.MISSING,
                            frame_description=f"VERIFY extra frame {fid}: {len(det_res.detections)} detection(s).",
                        )
                    )

        combined_obs = base_observations + extra_obs
        after_sps = self.sps_calc.calculate(event, combined_obs)
        after_ecs = self.ecs_calc.calculate(event, combined_obs)
        evals = self.alert_engine.evaluate(event, combined_obs, after_sps, after_ecs)
        decision = classify_outcome(after_sps, after_ecs, evals)

        if decision.outcome == SecurityOutcome.ALERT:
            final_outcome = "ALERT"
            rationale = (
                f"After sampling {len(extra_obs)} extra frame(s) ({extra_dets} detection(s)), "
                f"SPS {before_sps.sps:.2f}->{after_sps.sps:.2f}, ECS {before_ecs.ecs:.2f}->{after_ecs.ecs:.2f}; "
                "resolved to ALERT."
            )
        elif decision.outcome == SecurityOutcome.LOG and (extra_dets == 0 and len(extra_obs) > 0):
            final_outcome = "LOG"
            rationale = (
                f"Extra frames ({len(extra_obs)}) showed 0 confirming detections; resolved to LOG."
            )
        else:
            final_outcome = "HUMAN_REVIEW"
            rationale = (
                f"Evidence remained insufficient after VERIFY ({len(extra_obs)} extra frame(s), "
                f"ECS={after_ecs.ecs:.2f}); routed to HUMAN_REVIEW (never counted as an alert)."
            )

        now_utc = datetime.now(timezone.utc)
        result = VerifyResult(
            verify_id=f"VRF-{event.event_id}",
            event_id=event.event_id,
            video_id=video_id,
            before_sps=before_sps.sps,
            before_ecs=before_ecs.ecs,
            before_outcome=SecurityOutcome.VERIFY.value,
            extra_frames_sampled=len(extra_obs),
            extra_detections_found=extra_dets,
            after_sps=after_sps.sps,
            after_ecs=after_ecs.ecs,
            final_outcome=final_outcome,
            rationale=rationale,
            verified_at=now_utc,
        )

        with self.db_manager.transaction() as conn:
            conn.execute(
                """
                INSERT INTO verify_records (
                    verify_id, event_id, video_id,
                    before_sps, before_ecs, before_outcome,
                    extra_frames_sampled, extra_detections_found,
                    after_sps, after_ecs, final_outcome,
                    rationale, verified_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(verify_id) DO UPDATE SET
                    extra_frames_sampled = excluded.extra_frames_sampled,
                    extra_detections_found = excluded.extra_detections_found,
                    after_sps = excluded.after_sps,
                    after_ecs = excluded.after_ecs,
                    final_outcome = excluded.final_outcome,
                    rationale = excluded.rationale,
                    verified_at = excluded.verified_at;
                """,
                (
                    result.verify_id,
                    result.event_id,
                    result.video_id,
                    result.before_sps,
                    result.before_ecs,
                    result.before_outcome,
                    result.extra_frames_sampled,
                    result.extra_detections_found,
                    result.after_sps,
                    result.after_ecs,
                    result.final_outcome,
                    result.rationale,
                    result.verified_at.isoformat(),
                ),
            )
        logger.info(
            "VERIFY %s resolved %s -> %s (extra_frames=%d, extra_dets=%d)",
            event.event_id,
            result.before_outcome,
            result.final_outcome,
            result.extra_frames_sampled,
            result.extra_detections_found,
        )
        return result
