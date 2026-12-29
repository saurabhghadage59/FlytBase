"""Run Stage 6 end-to-end intelligence integration on the real video DB."""

from __future__ import annotations

import json
import logging

from sentinel.app.config import PROJECT_ROOT
from sentinel.app.perception.integration import (
    VideoIntelligencePipeline,
    build_video_traceability_report,
)
from sentinel.app.storage import DatabaseManager


def main() -> None:
    db_path = PROJECT_ROOT / "data" / "processing" / "real_video_experiment.db"
    db = DatabaseManager(db_path)
    pipe = VideoIntelligencePipeline(db)
    temporal, scoring = pipe.run_intelligence_on_existing_observations()

    print("TEMPORAL_REPORT:", json.dumps(temporal.model_dump(), indent=2))
    print("SCORING_REPORT:", json.dumps(scoring.model_dump(), indent=2))

    trace = build_video_traceability_report(db, "VID-452B11B7E0EF")
    print(f"TRACE_TOTAL_FRAMES: {len(trace)}")
    print(f"TRACE_WITH_DETECTIONS: {sum(1 for t in trace if t['detection_count'] > 0)}")
    print("TRACE_DETECTION_FRAMES:")
    for t in trace:
        if t["detection_count"] > 0:
            classes = [f"{d['class_name']}({d['confidence']:.2f})" for d in t["detections"]]
            print(
                f"  {t['frame_id']} | {t['source_timestamp_ms']}ms | "
                f"{', '.join(classes)} | obs={t['observation_id']} | "
                f"ev={t['event_id']} | status={t['event_status']} | "
                f"SPS={t['sps']} ({t['severity_band']}) | ECS={t['ecs']} | "
                f"alerts={t['alert_count']} | bundle={t['bundle_id']}"
            )

    with db.transaction() as conn:
        for table in (
            "videos",
            "processing_runs",
            "video_frames",
            "detections",
            "frames",
            "observations",
            "events",
            "event_observations",
            "event_lifecycle_transitions",
            "correlation_decisions",
            "event_scores",
            "evidence_bundles",
            "alert_rule_evaluations",
            "alerts",
        ):
            print(f"DB_COUNT {table}: {db.count_rows(table)}")

    # Save summary artifact
    out_path = PROJECT_ROOT / "data" / "processing" / "stage6_real_video_integration_summary.json"
    out_path.write_text(
        json.dumps(
            {
                "temporal": temporal.model_dump(mode="json"),
                "scoring": scoring.model_dump(mode="json"),
                "trace_total_frames": len(trace),
                "trace_with_detections": sum(1 for t in trace if t["detection_count"] > 0),
                "detection_frames": [t for t in trace if t["detection_count"] > 0],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"SAVED_SUMMARY: {out_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    main()
