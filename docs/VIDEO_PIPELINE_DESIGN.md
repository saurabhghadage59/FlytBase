# Video Pipeline Design (Stage 5)

Stage 5 introduces a modular, video-first computer vision perception pipeline under `sentinel/app/perception/` without altering any Stage 2 correlation logic or Stage 3 SPS/ECS formulas.

## Module Architecture

| Module | Responsibility |
| --- | --- |
| `video_validator.py` | Validates file existence, non-zero size, extension allowlist, and actual OpenCV `VideoCapture` decoding; extracts metadata and safe `VID-<SHA12>` IDs. |
| `video_reader.py` | Context-managed incremental OpenCV frame reader with timestamp reliability tracking and clean resource release. |
| `frame_extractor.py` | Configurable sampling (`sampling_interval_seconds`, `max_frames`, `output_format`, `jpeg_quality`, optional `resize_max_width`); writes real images to disk under `data/frames/original/<run_id>/`. |
| `detection_models.py` | Pydantic `Detection` and `FrameDetectionResult` contracts enforcing `confidence in [0, 1]` and valid bounding boxes within image dimensions. Supported COCO classes: `person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`. |
| `detector.py` | Lazy-loaded `YoloObjectDetector` (`yolo11n.pt`, Ultralytics) with `resolve_execution_device()` CPU fallback and `DetectorProtocol` for deterministic mocked tests. |
| `annotation.py` | Renders bounding box, class label, and confidence % onto separate copies under `data/frames/annotated/<run_id>/`; never overwrites original frames. |
| `perception_adapter.py` | Maps `ExtractedFrame` + validated `Detection` list into existing Stage 1 `Frame` and `Observation` contracts without inventing identities, GPS coordinates, or unverified movement. |
| `processing_service.py` | Orchestrates validation, storage, extraction, inference, annotation, DB persistence, and `ProcessingResult` reporting (distinct detection instances vs unique objects). |

## Storage Layout

- `data/videos/` — Safe stored video copies (`<video_id>.<ext>`).
- `data/frames/original/<processing_run_id>/` — Extracted original images (never overwritten).
- `data/frames/annotated/<processing_run_id>/` — Annotated preview images.
- `data/processing/` — Isolated real-video experiment database (`real_video_experiment.db`) and summary JSON (`real_video_experiment_summary.json`).
- SQLite tables added (zero destructive changes): `videos`, `processing_runs`, `video_frames`, `detections`.
