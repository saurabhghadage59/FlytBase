"""Adapter converting visual detections into Sentinel Frame/Observation contracts."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone

from sentinel.app.perception.detection_models import VEHICLE_CLASSES, Detection
from sentinel.app.perception.frame_extractor import ExtractedFrame
from sentinel.app.yaml_config import assign_zone_from_bbox_bottom_center, load_zones_from_yaml
from sentinel.app.schemas import (
    Frame,
    ObjectCategory,
    Observation,
    ObservationQuality,
    SourceType,
    TelemetryStatus,
    ZoneId,
)


def _map_primary_category(detections: list[Detection]) -> ObjectCategory | None:
    """Choose the highest-confidence supported category without inventing identity."""
    if not detections:
        return None
    best = max(detections, key=lambda d: d.confidence)
    if best.class_name == "person":
        return ObjectCategory.PERSON
    if best.class_name in VEHICLE_CLASSES:
        return ObjectCategory.VEHICLE
    return ObjectCategory.UNKNOWN


class PerceptionAdapter:
    """Maps real video frames + validated detections to existing Sentinel schemas.

    Never invents object identity, drone GPS coordinates, or unverified movement.
    """

    def to_frame_and_observation(
        self,
        extracted_frame: ExtractedFrame,
        detections: list[Detection],
        *,
        annotated_image_path: str | None = None,
        zone: ZoneId = ZoneId.PERIMETER,
        video_base_time_utc: datetime | None = None,
        telemetry_id: str | None = None,
        model_name: str = "",
        processing_run_id: str = "",
    ) -> tuple[Frame, Observation]:
        """Produce validated ``Frame`` and ``Observation`` objects for one video frame."""
        # Validate every detection strictly before mapping
        validated = [Detection.model_validate(d) for d in detections]

        base_ts = (video_base_time_utc or extracted_frame.extracted_at).astimezone(
            timezone.utc
        )
        if extracted_frame.source_timestamp_ms is not None:
            frame_ts = base_ts + timedelta(milliseconds=extracted_frame.source_timestamp_ms)
        else:
            frame_ts = base_ts

        class_counts = dict(sorted(Counter(d.class_name for d in validated).items()))
        primary_cat = _map_primary_category(validated)
        max_conf = max((d.confidence for d in validated), default=None)

        if validated:
            summary_parts = [f"{cnt} {name}" for name, cnt in class_counts.items()]
            description = (
                f"Video frame {extracted_frame.frame_id} detected: "
                + ", ".join(summary_parts)
                + " (visual detection instances; no identity or tracking claimed)."
            )
            activity = "visual_detection"
        else:
            description = (
                f"Video frame {extracted_frame.frame_id}: zero supported objects detected."
            )
            activity = "scene_clear"

        detection_payload = [
            {
                "detection_id": d.detection_id,
                "class_id": d.class_id,
                "class_name": d.class_name,
                "confidence": d.confidence,
                "bbox": [d.x_min, d.y_min, d.x_max, d.y_max],
                "track_id": d.track_id,
            }
            for d in validated
        ]
        has_tracks = any(d.track_id is not None for d in validated)

        shared_meta = {
            "video_id": extracted_frame.video_id,
            "processing_run_id": processing_run_id or extracted_frame.processing_run_id,
            "original_frame_index": extracted_frame.original_frame_index,
            "source_timestamp_ms": extracted_frame.source_timestamp_ms,
            "timestamp_reliable": extracted_frame.timestamp_reliable,
            "original_image_path": extracted_frame.original_image_path,
            "annotated_image_path": annotated_image_path,
            "detection_count": len(validated),
            "class_counts": class_counts,
            "detections": detection_payload,
            "model_name": model_name,
            "identity_claim": "none",
            "tracking_claim": "bytetrack" if has_tracks else "none",
        }

        frame = Frame(
            frame_id=extracted_frame.frame_id,
            timestamp=frame_ts,
            description=description,
            object_category=primary_cat,
            activity=activity,
            zone=zone,
            telemetry_id=telemetry_id,
            source_type=SourceType.VIDEO_FRAME,
            source_ref=f"video://{extracted_frame.video_id}#frame={extracted_frame.original_frame_index}",
            sequence_index=extracted_frame.original_frame_index,
            metadata=shared_meta,
        )

        tel_status = TelemetryStatus.PRESENT if telemetry_id else TelemetryStatus.MISSING
        quality = (
            ObservationQuality.COMPLETE
            if extracted_frame.timestamp_reliable
            else ObservationQuality.INCOMPLETE
        )

        observation = Observation(
            observation_id=f"OBS-{extracted_frame.frame_id}",
            frame_id=extracted_frame.frame_id,
            timestamp=frame_ts,
            zone=zone,
            object_category=primary_cat,
            activity=activity,
            detector_confidence=max_conf,
            telemetry_status=tel_status,
            quality=quality,
            source_ref=frame.source_ref,
            metadata=shared_meta,
        )
        return frame, observation

    def to_frame_and_observations(
        self,
        extracted_frame: ExtractedFrame,
        detections: list[Detection],
        *,
        annotated_image_path: str | None = None,
        zone: ZoneId = ZoneId.PERIMETER,
        video_base_time_utc: datetime | None = None,
        telemetry_id: str | None = None,
        model_name: str = "",
        processing_run_id: str = "",
    ) -> tuple[Frame, list[Observation]]:
        """Produce a validated ``Frame`` and one ``Observation`` per detection (or scene_clear)."""
        frame, base_obs = self.to_frame_and_observation(
            extracted_frame,
            detections,
            annotated_image_path=annotated_image_path,
            zone=zone,
            video_base_time_utc=video_base_time_utc,
            telemetry_id=telemetry_id,
            model_name=model_name,
            processing_run_id=processing_run_id,
        )
        validated = [Detection.model_validate(d) for d in detections]
        if not validated:
            return frame, [base_obs]

        zone_configs = load_zones_from_yaml()
        observations: list[Observation] = []
        for det in validated:
            cat = _map_primary_category([det])
            det_zone, (bx, by) = assign_zone_from_bbox_bottom_center(
                det.x_min,
                det.y_min,
                det.x_max,
                det.y_max,
                det.image_width,
                det.image_height,
                zones=zone_configs,
                default_zone=zone,
            )
            obs_meta = dict(base_obs.metadata)
            obs_meta["detection_id"] = det.detection_id
            obs_meta["class_name"] = det.class_name
            obs_meta["track_id"] = det.track_id
            obs_meta["bbox"] = [det.x_min, det.y_min, det.x_max, det.y_max]
            obs_meta["bottom_center_px"] = [round(bx, 2), round(by, 2)]
            obs_meta["zone_assignment"] = "polygon_bottom_center"
            obs_meta["tracking_claim"] = "bytetrack" if det.track_id is not None else "none"
            observations.append(
                Observation(
                    observation_id=f"OBS-{det.detection_id}",
                    frame_id=frame.frame_id,
                    timestamp=frame.timestamp,
                    zone=det_zone,
                    object_category=cat,
                    activity="visual_detection",
                    detector_confidence=det.confidence,
                    telemetry_status=base_obs.telemetry_status,
                    quality=base_obs.quality,
                    source_ref=frame.source_ref,
                    metadata=obs_meta,
                )
            )
        return frame, observations
