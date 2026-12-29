"""Execute genuine Stage 5 video-perception experiment on a real sample video."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from sentinel.app.config import PROJECT_ROOT
from sentinel.app.perception import (
    DetectorConfig,
    FrameExtractionConfig,
    VideoProcessingService,
)
from sentinel.app.schemas import ZoneId
from sentinel.app.storage import DatabaseManager

logger = logging.getLogger("sentinel.scripts.real_video_experiment")


def main() -> None:
    sample_video = PROJECT_ROOT / "data" / "videos" / "samples" / "person-bicycle-car-detection.mp4"
    experiment_db = PROJECT_ROOT / "data" / "processing" / "real_video_experiment.db"
    if experiment_db.exists():
        experiment_db.unlink()

    db = DatabaseManager(experiment_db)
    service = VideoProcessingService(
        db,
        data_root=PROJECT_ROOT / "data",
        detector_config=DetectorConfig(
            model_weights="yolo11n.pt",
            confidence_threshold=0.25,
            img_size=640,
            device="auto",
        ),
        extraction_config=FrameExtractionConfig(
            sampling_interval_seconds=2.0,
            max_frames=30,
            output_format="jpg",
            jpeg_quality=92,
        ),
    )

    result = service.process_video(
        sample_video,
        original_filename=sample_video.name,
        zone=ZoneId.PARKING,
        copy_to_storage=True,
        persist_to_core_tables=True,
    )

    print("EXPERIMENT_RESULT:", json.dumps(result.model_dump(mode="json"), indent=2))

    with db.transaction() as conn:
        for table in ("videos", "processing_runs", "video_frames", "detections", "frames", "observations"):
            print(f"DB_COUNT {table}: {db.count_rows(table)}")

        sample_dets = conn.execute(
            """
            SELECT d.detection_id, d.frame_id, d.class_name, d.confidence,
                   d.x_min, d.y_min, d.x_max, d.y_max,
                   vf.source_timestamp_ms, vf.original_path, vf.annotated_path
            FROM detections d
            JOIN video_frames vf ON vf.frame_id = d.frame_id
            ORDER BY d.confidence DESC
            LIMIT 12;
            """
        ).fetchall()
        print("REPRESENTATIVE_DETECTIONS:", json.dumps([dict(r) for r in sample_dets], indent=2))

        empty_frames = conn.execute(
            """
            SELECT COUNT(*) FROM video_frames vf
            LEFT JOIN detections d ON d.frame_id = vf.frame_id
            WHERE d.detection_id IS NULL;
            """
        ).fetchone()[0]
        print("FRAMES_WITH_ZERO_DETECTIONS:", int(empty_frames))

    # Persist machine-readable summary separately under data/processing/
    summary_path = PROJECT_ROOT / "data" / "processing" / "real_video_experiment_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(result.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8"
    )
    print(f"SAVED_SUMMARY: {summary_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    main()
