"""FastAPI backend wrapping Sentinel's existing SQLite DB and perception/scoring services.

Never rewrites SPS, ECS, correlation rules, or alert logic.
Serves the built React frontend from ``frontend/dist`` when present.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import sqlite3
import tempfile
import threading
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import base64

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from sentinel.app.agent import (
    SentinelAnalystAgent,
    recommend_action_for_alert,
    summarize_video_one_sentence,
)
from sentinel.app.api.stage_tracker import StageTracker
from sentinel.app.api.watcher import SampleFolderWatcher
from sentinel.app.config import PROJECT_ROOT

load_dotenv(PROJECT_ROOT / ".env", override=False)
from sentinel.app.dashboard.services.query_service import DashboardQueryService
from sentinel.app.ingestion.simulated_telemetry import generate_simulated_telemetry
from sentinel.app.intelligence import EventMemoryService
from sentinel.app.perception import (
    DetectorConfig,
    FrameAnnotator,
    FrameExtractionConfig,
    PerceptionAdapter,
    VideoValidationError,
    VideoValidator,
    YoloObjectDetector,
)
from sentinel.app.perception.detector import default_model_weights
from sentinel.app.perception.detection_models import SUPPORTED_COCO_CLASSES
from sentinel.app.perception.frame_extractor import ExtractedFrame, FrameExtractor
from sentinel.app.perception.integration import VideoIntelligencePipeline
from sentinel.app.perception.video_validator import (
    SUPPORTED_VIDEO_EXTENSIONS,
    sanitize_filename,
)
from sentinel.app.perception.vlm_client import CachedVLMClient
from sentinel.app.perception.visdrone_upload import analyze_uploaded_drone_video
from sentinel.app.perception.frame_search import search_video_frames_fts
from sentinel.app.schemas import Telemetry, ZoneId
from sentinel.app.scoring import ScoringAndAlertService
from sentinel.app.scoring.policy import ECSPolicy, SPSPolicy
from sentinel.app.storage import (
    DatabaseManager,
    FrameRepository,
    ObservationRepository,
    TelemetryRepository,
)
from sentinel.app.yaml_config import load_yaml_policy, load_zones_from_yaml

logger = logging.getLogger("sentinel.api")

MAX_UPLOAD_BYTES = int(os.getenv("SENTINEL_MAX_UPLOAD_MB", "50")) * 1024 * 1024
MAX_VIDEO_DURATION_SECONDS = float(os.getenv("SENTINEL_MAX_VIDEO_DURATION_S", "300"))
DEFAULT_REAL_DB = PROJECT_ROOT / "data" / "processing" / "real_video_experiment.db"
USER_VIDEO_DIR = PROJECT_ROOT / "Video"
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


class StartRunRequest(BaseModel):
    """Payload starting a unified pipeline run on a sample or uploaded video."""

    source_kind: str = Field(..., pattern="^(sample|uploaded)$")
    source_name: str
    zone: str = "unknown"
    sampling_interval_seconds: float = Field(default=1.0, ge=0.25, le=30.0)
    max_frames: int = Field(default=30, ge=1, le=200)
    confidence_threshold: float = Field(default=0.35, ge=0.05, le=0.95)
    enable_tracking: bool = True
    live_replay_delay_seconds: float = Field(default=0.0, ge=0.0, le=2.0)
    simulated_telemetry: dict[str, Any] | None = None


class OperatorActionRequest(BaseModel):
    """Operator escalation action on an alert."""

    action: str = Field(..., pattern="^(acknowledged|escalated|dismissed)$")
    note: str = Field(default="", max_length=500)


class ChatRequest(BaseModel):
    """Read-only analyst chat prompt."""

    question: str = Field(..., min_length=1, max_length=1000)


def _active_db_path(dataset: str = "real") -> Path:
    if dataset == "synthetic":
        return PROJECT_ROOT / "data" / "sentinel.db"
    env_override = os.getenv("SENTINEL_API_DB_PATH")
    if env_override:
        return Path(env_override)
    return DEFAULT_REAL_DB


def _safe_child_path(base_dir: Path, filename: str) -> Path:
    cleaned = sanitize_filename(filename)
    candidate = (base_dir / cleaned).resolve()
    if base_dir.resolve() not in candidate.parents and candidate != base_dir.resolve():
        raise HTTPException(status_code=400, detail="Unsafe file path.")
    return candidate


def _open_ro(db_path: Path) -> sqlite3.Connection:
    if not db_path.is_file():
        raise HTTPException(status_code=404, detail=f"Database not found: {db_path.name}")
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?;", (name,)
        ).fetchone()
        is not None
    )


def create_app(*, db_path: Path | None = None, enable_watcher: bool = False) -> FastAPI:
    """Create and configure the Sentinel FastAPI application."""
    app = FastAPI(title="Sentinel Drone Security API", version="2.0.0")
    tracker = StageTracker()
    uploaded_registry: dict[str, Path] = {}

    allowed_origins = os.getenv(
        "SENTINEL_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000"
    ).split(",")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in allowed_origins if o.strip()],
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    def resolve_db(dataset: str = "real") -> Path:
        if db_path is not None:
            return db_path
        return _active_db_path(dataset)

    def execute_pipeline_job(
        run_id: str,
        source_path: Path,
        original_name: str,
        req: StartRunRequest,
        target_db: Path,
    ) -> None:
        try:
            tracker.set_stage(run_id, "ingest", "running", f"Validating {original_name}")
            meta = VideoValidator().validate(source_path, original_filename=original_name)
            if (
                meta.duration_seconds is not None
                and meta.duration_seconds > MAX_VIDEO_DURATION_SECONDS
            ):
                raise VideoValidationError(
                    f"Video duration ({meta.duration_seconds:.1f}s) exceeds cap ({MAX_VIDEO_DURATION_SECONDS:.0f}s)."
                )
            tracker.set_stage(
                run_id, "ingest", "done", f"{meta.width}x{meta.height}, {meta.duration_seconds}s"
            )

            videos_dir = PROJECT_ROOT / "data" / "videos"
            videos_dir.mkdir(parents=True, exist_ok=True)
            ext = Path(original_name).suffix.lower() or f".{meta.video_format}"
            dest_vid = videos_dir / f"{meta.video_id}{ext}"
            if source_path.resolve() != dest_vid.resolve() and not dest_vid.exists():
                shutil.copy2(source_path, dest_vid)
            meta.stored_path = str(dest_vid)

            db = DatabaseManager(target_db)
            db.initialize()

            # Register video & running processing_run row immediately
            started_at = datetime.now(timezone.utc)
            t0 = time.perf_counter()
            zone_enum = ZoneId(req.zone)

            tracker.set_stage(run_id, "frames", "running", f"Sampling every {req.sampling_interval_seconds}s")
            orig_dir = PROJECT_ROOT / "data" / "frames" / "original" / run_id
            ann_dir = PROJECT_ROOT / "data" / "frames" / "annotated" / run_id
            extractor = FrameExtractor(
                FrameExtractionConfig(
                    sampling_interval_seconds=req.sampling_interval_seconds,
                    max_frames=req.max_frames,
                )
            )
            extracted = extractor.extract(
                meta,
                processing_run_id=run_id,
                output_dir=orig_dir,
                frame_id_prefix=f"{meta.video_id}-{run_id[-6:]}",
            )
            tracker.set_stage(run_id, "frames", "done", f"{len(extracted)} sampled frames")

            tracker.set_stage(run_id, "detection", "running", "Initializing YOLO11n")
            detector = YoloObjectDetector(
                DetectorConfig(
                    confidence_threshold=req.confidence_threshold,
                    enable_tracking=req.enable_tracking,
                )
            )
            detector.initialize()

            with db.transaction() as conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO videos (
                        video_id, original_filename, stored_path, file_size_bytes,
                        duration_seconds, width, height, fps, total_frame_count,
                        video_format, status, uploaded_at, sha256_prefix, limitations_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        meta.video_id,
                        meta.original_filename,
                        meta.stored_path,
                        meta.file_size_bytes,
                        meta.duration_seconds,
                        meta.width,
                        meta.height,
                        meta.fps,
                        meta.total_frame_count,
                        meta.video_format,
                        meta.status,
                        meta.uploaded_at.isoformat(),
                        meta.sha256_prefix,
                        json.dumps(meta.limitations),
                    ),
                )
                conn.execute(
                    """
                    INSERT OR REPLACE INTO processing_runs (
                        processing_id, video_id, model_name, confidence_threshold,
                        img_size, sampling_interval_seconds, execution_device,
                        status, started_at, completed_at,
                        total_extracted_frames, total_processed_frames,
                        total_detection_instances, person_detection_count,
                        vehicle_detection_count, other_detection_count,
                        processing_duration_seconds, errors_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        run_id,
                        meta.video_id,
                        detector.model_name,
                        req.confidence_threshold,
                        640,
                        req.sampling_interval_seconds,
                        detector.active_device,
                        "running",
                        started_at.isoformat(),
                        None,
                        len(extracted),
                        0,
                        0,
                        0,
                        0,
                        0,
                        0.0,
                        "[]",
                    ),
                )

            annotator = FrameAnnotator()
            adapter = PerceptionAdapter()
            event_memory = EventMemoryService(db)
            scoring_svc = ScoringAndAlertService(db)
            vlm_client = CachedVLMClient()
            vlm_threads: list[threading.Thread] = []

            total_dets = 0
            person_cnt = 0
            vehicle_cnt = 0
            other_cnt = 0
            seen_categories: set[str] = set()

            tracker.set_stage(run_id, "memory", "running", "Correlating live stream")
            tracker.set_stage(run_id, "scoring", "running", "Evaluating SPS & ECS")
            tracker.set_stage(run_id, "alert", "running", "Checking Rules A-E")
            tracker.set_stage(run_id, "description", "running", "Queued for key events")

            for idx, ef in enumerate(extracted):
                det_res = detector.detect(ef.original_image_path, ef.frame_id)
                ann_path = annotator.annotate(
                    ef.original_image_path,
                    det_res.detections,
                    ann_dir / f"{ef.frame_id}_annotated.jpg",
                )

                # Generate & persist simulated telemetry for this frame
                frame_ts = meta.uploaded_at + timedelta(
                    milliseconds=ef.source_timestamp_ms or 0.0
                )
                sim_tel = generate_simulated_telemetry(
                    frame_ts,
                    zone_enum,
                    step_index=idx,
                    altitude=float(
                        (req.simulated_telemetry or {}).get("altitude_m", 28.0)
                    ),
                )
                tel_id = f"TEL-SIM-{ef.frame_id}"
                tel_obj = Telemetry(
                    telemetry_id=tel_id,
                    timestamp=sim_tel.timestamp,
                    drone_id="DRN-SIM-01",
                    altitude_m=sim_tel.altitude,
                    speed_mps=0.0,
                    metadata={
                        "simulated": True,
                        "label": sim_tel.label,
                        "x": sim_tel.x,
                        "y": sim_tel.y,
                    },
                )
                frame_obj, obs_list = adapter.to_frame_and_observations(
                    ef,
                    det_res.detections,
                    annotated_image_path=ann_path,
                    zone=zone_enum,
                    video_base_time_utc=meta.uploaded_at,
                    telemetry_id=tel_id,
                    model_name=detector.model_name,
                    processing_run_id=run_id,
                )

                with db.transaction() as conn:
                    TelemetryRepository.insert_if_absent(conn, tel_obj)
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO video_frames (
                            frame_id, video_id, processing_run_id,
                            original_frame_index, source_timestamp_ms,
                            timestamp_reliable, width, height,
                            original_path, annotated_path, extracted_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            ef.frame_id,
                            ef.video_id,
                            run_id,
                            ef.original_frame_index,
                            ef.source_timestamp_ms,
                            1 if ef.timestamp_reliable else 0,
                            ef.width,
                            ef.height,
                            ef.original_image_path,
                            ann_path,
                            ef.extracted_at.isoformat(),
                        ),
                    )
                    for d in det_res.detections:
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO detections (
                                detection_id, frame_id, processing_run_id,
                                class_id, class_name, confidence,
                                x_min, y_min, x_max, y_max,
                                image_width, image_height, track_id
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                            """,
                            (
                                d.detection_id,
                                d.frame_id,
                                run_id,
                                d.class_id,
                                d.class_name,
                                d.confidence,
                                d.x_min,
                                d.y_min,
                                d.x_max,
                                d.y_max,
                                d.image_width,
                                d.image_height,
                                d.track_id,
                            ),
                        )
                        total_dets += 1
                        if d.class_name == "person":
                            person_cnt += 1
                        elif d.class_name in {"bicycle", "car", "motorcycle", "bus", "truck"}:
                            vehicle_cnt += 1
                        else:
                            other_cnt += 1
                    FrameRepository.insert_if_absent(conn, frame_obj)
                    for obs_obj in obs_list:
                        ObservationRepository.insert_if_absent(conn, obs_obj)

                # Incremental Stage 2 & Stage 3 after each frame
                event_memory.process_uncorrelated()
                scoring_svc.run()

                # Fetch the resulting event/score for this frame to stream over WS
                with db.transaction() as conn:
                    row = conn.execute(
                        """
                        SELECT eo.event_id, e.status, s.sps, s.ecs, s.severity_band
                        FROM event_observations eo
                        JOIN events e ON e.event_id = eo.event_id
                        LEFT JOIN event_scores s ON s.event_id = eo.event_id
                        WHERE eo.frame_id = ?;
                        """,
                        (ef.frame_id,),
                    ).fetchone()
                    ev_info = dict(row) if row else None

                tracker.push_event(
                    run_id,
                    {
                        "type": "frame",
                        "run_id": run_id,
                        "frame_index": idx + 1,
                        "total_frames": len(extracted),
                        "frame_id": ef.frame_id,
                        "video_id": ef.video_id,
                        "source_timestamp_ms": ef.source_timestamp_ms,
                        "original_url": f"/api/frames/{ef.frame_id}/image/original",
                        "annotated_url": f"/api/frames/{ef.frame_id}/image/annotated",
                        "detections": [d.model_dump(mode="json") for d in det_res.detections],
                        "simulated_telemetry": sim_tel.model_dump(mode="json"),
                        "observation": {
                            "observation_id": obs_obj.observation_id,
                            "zone": obs_obj.zone.value,
                            "object_category": obs_obj.object_category.value
                            if obs_obj.object_category
                            else None,
                            "activity": obs_obj.activity,
                            "description": frame_obj.description,
                        },
                        "event": ev_info,
                    },
                )

                # Non-blocking VLM description ONLY on key events (never blocks detection)
                det_classes = [d.class_name for d in det_res.detections]
                new_cat = any(c not in seen_categories for c in det_classes)
                seen_categories.update(det_classes)
                is_key = bool(det_classes) and (
                    new_cat or (ev_info and float(ev_info.get("sps") or 0.0) >= 25.0)
                )
                if is_key:
                    def _run_vlm(
                        fid: str = ef.frame_id,
                        img_p: str = ef.original_image_path,
                        classes: list[str] = list(det_classes),
                    ) -> None:
                        desc = vlm_client.describe_frame(img_p, detected_classes=classes)
                        tracker.push_event(
                            run_id,
                            {
                                "type": "vlm_update",
                                "run_id": run_id,
                                "frame_id": fid,
                                "vlm": desc.model_dump(mode="json"),
                            },
                        )

                    vt = threading.Thread(target=_run_vlm, daemon=True)
                    vt.start()
                    vlm_threads.append(vt)

                if req.live_replay_delay_seconds > 0.0:
                    time.sleep(req.live_replay_delay_seconds)

            for vt in vlm_threads:
                vt.join(timeout=5.0)

            duration_s = round(time.perf_counter() - t0, 3)
            completed_at = datetime.now(timezone.utc)
            with db.transaction() as conn:
                conn.execute(
                    """
                    UPDATE processing_runs
                    SET status = 'completed',
                        completed_at = ?,
                        total_processed_frames = ?,
                        total_detection_instances = ?,
                        person_detection_count = ?,
                        vehicle_detection_count = ?,
                        other_detection_count = ?,
                        processing_duration_seconds = ?
                    WHERE processing_id = ?;
                    """,
                    (
                        completed_at.isoformat(),
                        len(extracted),
                        total_dets,
                        person_cnt,
                        vehicle_cnt,
                        other_cnt,
                        duration_s,
                        run_id,
                    ),
                )

            tracker.set_stage(run_id, "detection", "done", f"{total_dets} instances ({detector.active_device})")
            tracker.set_stage(run_id, "description", "done", "api/cached" if vlm_client.api_key else "no_key_fallback")
            tracker.set_stage(run_id, "memory", "done", f"{len(extracted)} observations correlated")
            tracker.set_stage(run_id, "scoring", "done", "SPS & ECS updated")
            tracker.set_stage(run_id, "alert", "done", f"Run complete in {duration_s}s")
            tracker.push_event(run_id, {"type": "completed", "run_id": run_id, "duration_seconds": duration_s})
            tracker.finish_run(
                run_id,
                "completed",
                result={
                    "processing_id": run_id,
                    "video_id": meta.video_id,
                    "total_processed_frames": len(extracted),
                    "total_detection_instances": total_dets,
                    "duration_seconds": duration_s,
                },
            )
        except Exception as exc:
            logger.exception("Pipeline run %s failed", run_id)
            tracker.push_event(run_id, {"type": "error", "run_id": run_id, "error": str(exc)})
            tracker.finish_run(run_id, "failed", error=str(exc))

    # Optional folder watcher
    watcher: SampleFolderWatcher | None = None
    if enable_watcher or os.getenv("SENTINEL_ENABLE_WATCHER", "").lower() in {"1", "true"}:
        def _on_new_sample(path: Path) -> None:
            rid = f"RUN-WATCH-{uuid.uuid4().hex[:8].upper()}"
            tracker.start_run(rid, path.name)
            execute_pipeline_job(
                rid,
                path,
                path.name,
                StartRunRequest(source_kind="sample", source_name=path.name),
                resolve_db("real"),
            )

        watcher = SampleFolderWatcher(SAMPLES_DIR, _on_new_sample)
        watcher.start()

    @app.get("/api/health")
    def health(dataset: str = Query("real")) -> dict[str, Any]:
        target = resolve_db(dataset)
        svc = DashboardQueryService(target)
        ok, msg = svc.health_check()
        return {
            "status": "ok" if ok else "degraded",
            "database": target.name,
            "message": msg,
            "simulated_telemetry_label": "SIMULATED TELEMETRY — NOT REAL FLIGHT DATA",
            "vlm_key_configured": bool(os.getenv("SENTINEL_VLM_API_KEY", "").strip()),
            "llm_key_configured": bool(os.getenv("SENTINEL_LLM_API_KEY", "").strip()),
        }

    @app.get("/api/camera-evidence/{session_id}/{filename}")
    def get_camera_evidence_image(session_id: str, filename: str) -> FileResponse:
        root = (PROJECT_ROOT / "data" / "frames" / "camera_evidence").resolve()
        safe_sid = sanitize_filename(session_id)
        safe_file = sanitize_filename(filename)
        cand = (root / safe_sid / safe_file).resolve()
        if root not in cand.parents or not cand.is_file():
            raise HTTPException(status_code=404, detail="Saved evidence frame not found.")
        return FileResponse(str(cand))

    @app.get("/api/zones")
    def list_zones() -> list[dict[str, Any]]:
        zones = load_zones_from_yaml()
        return [
            {
                "zone_id": zid.value,
                "display_name": cfg.display_name,
                "sensitivity": cfg.sensitivity,
                "is_restricted": cfg.is_restricted,
                "polygon": cfg.polygon,
            }
            for zid, cfg in zones.items()
        ]

    @app.get("/api/samples")
    def list_samples() -> list[dict[str, Any]]:
        found: dict[str, dict[str, Any]] = {}
        for folder in (USER_VIDEO_DIR, SAMPLES_DIR):
            if not folder.is_dir():
                continue
            for entry in sorted(folder.iterdir()):
                if entry.is_file() and entry.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS:
                    found[entry.name] = {
                        "name": entry.name,
                        "size_bytes": entry.stat().st_size,
                        "format": entry.suffix.lstrip(".").lower(),
                        "folder": folder.name,
                    }
        return list(found.values())

    @app.post("/api/videos/upload")
    async def upload_video(
        file: UploadFile = File(...),
        telemetry_json: str | None = Form(default=None),
    ) -> dict[str, Any]:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Missing filename.")
        safe_name = sanitize_filename(file.filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_VIDEO_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported format '{ext}'. Allowed: {sorted(SUPPORTED_VIDEO_EXTENSIONS)}",
            )

        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.",
            )

        parsed_tel: dict[str, Any] | None = None
        if telemetry_json:
            try:
                parsed_tel = json.loads(telemetry_json)
                if not isinstance(parsed_tel, dict):
                    raise ValueError("Telemetry JSON must be an object.")
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid telemetry_json: {exc}") from exc

        upload_dir = PROJECT_ROOT / "data" / "videos" / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        token = uuid.uuid4().hex[:10].upper()
        dest = upload_dir / f"UPL-{token}{ext}"
        dest.write_bytes(data)

        try:
            meta = VideoValidator().validate(dest, original_filename=safe_name)
            if (
                meta.duration_seconds is not None
                and meta.duration_seconds > MAX_VIDEO_DURATION_SECONDS
            ):
                dest.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=400,
                    detail=f"Video duration {meta.duration_seconds:.1f}s exceeds cap {MAX_VIDEO_DURATION_SECONDS:.0f}s.",
                )
        except HTTPException:
            raise
        except VideoValidationError as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        uploaded_registry[dest.name] = dest
        return {
            "upload_name": dest.name,
            "metadata": meta.model_dump(mode="json"),
            "simulated_telemetry": parsed_tel,
            "telemetry_label": "SIMULATED TELEMETRY — NOT REAL FLIGHT DATA",
        }

    upload_runs_dir = PROJECT_ROOT / "data" / "processing" / "upload_runs"

    @app.post("/api/upload-analyze")
    async def upload_and_analyze_real(
        file: UploadFile = File(...),
        location: str = Form(""),
        start_time: str = Form(""),
        altitude: str = Form(""),
        zone_polygon: str = Form(""),
        run_vlm: bool = Query(True),
    ) -> dict[str, Any]:
        """Process an uploaded drone video using VisDrone YOLO11m + ByteTrack only."""
        raw_name = file.filename or "upload.mp4"
        ext = Path(raw_name).suffix.lower()
        if ext not in SUPPORTED_VIDEO_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported video format '{ext}'. Allowed: {sorted(SUPPORTED_VIDEO_EXTENSIONS)}",
            )
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.",
            )

        parsed_poly: list[list[float]] | None = None
        if zone_polygon.strip():
            try:
                raw_poly = json.loads(zone_polygon)
                if not isinstance(raw_poly, list):
                    raise ValueError("zone_polygon must be a JSON list")
                parsed_poly = [
                    [float(pt[0]), float(pt[1])]
                    for pt in raw_poly
                    if isinstance(pt, (list, tuple)) and len(pt) >= 2
                ]
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid zone_polygon: {exc}") from exc

        run_id = f"UPL-{uuid.uuid4().hex[:8].upper()}"
        upload_dir = PROJECT_ROOT / "data" / "videos" / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest = upload_dir / f"{run_id}{ext}"
        dest.write_bytes(data)

        try:
            meta = VideoValidator().validate(dest)
            if meta.duration_seconds is not None and meta.duration_seconds > MAX_VIDEO_DURATION_SECONDS:
                dest.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=400,
                    detail=f"Video duration {meta.duration_seconds:.1f}s exceeds cap {MAX_VIDEO_DURATION_SECONDS:.0f}s.",
                )
        except HTTPException:
            raise
        except VideoValidationError as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            result = await asyncio.to_thread(
                analyze_uploaded_drone_video,
                dest,
                run_id,
                location=location,
                start_time_hhmm=start_time,
                altitude=altitude,
                user_polygon=parsed_poly,
                run_vlm=run_vlm,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        upload_runs_dir.mkdir(parents=True, exist_ok=True)
        vid_id = result.get("video_id", "")
        if vid_id:
            for old_json in upload_runs_dir.glob("*.json"):
                try:
                    old_data = json.loads(old_json.read_text(encoding="utf-8"))
                    if old_data.get("video_id") == vid_id and old_json.stem != run_id:
                        old_json.unlink(missing_ok=True)
                except Exception:
                    pass
        (upload_runs_dir / f"{run_id}.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        return result

    @app.get("/api/upload-runs/{run_id}")
    def get_upload_run(run_id: str) -> dict[str, Any]:
        safe_id = sanitize_filename(run_id)
        p = upload_runs_dir / f"{safe_id}.json"
        if not p.is_file():
            raise HTTPException(status_code=404, detail="Upload run not found.")
        return json.loads(p.read_text(encoding="utf-8"))

    @app.get("/api/upload-runs/{run_id}/annotated-video")
    def stream_upload_annotated_video(run_id: str) -> FileResponse:
        safe_id = sanitize_filename(run_id)
        p = upload_runs_dir / f"{safe_id}.json"
        if not p.is_file():
            raise HTTPException(status_code=404, detail="Upload run not found.")
        info = json.loads(p.read_text(encoding="utf-8"))
        vpath = Path(info["annotated_video_path"])
        if not vpath.is_file():
            raise HTTPException(status_code=404, detail="Annotated video not found.")
        return FileResponse(vpath, media_type="video/mp4")

    @app.get("/api/upload-runs/{run_id}/first-frame")
    def get_upload_first_frame(run_id: str) -> FileResponse:
        safe_id = sanitize_filename(run_id)
        p = upload_runs_dir / f"{safe_id}.json"
        if not p.is_file():
            raise HTTPException(status_code=404, detail="Upload run not found.")
        info = json.loads(p.read_text(encoding="utf-8"))
        fpath = info.get("first_frame_path")
        if not fpath or not Path(fpath).is_file():
            raise HTTPException(status_code=404, detail="First frame preview not found.")
        return FileResponse(Path(fpath), media_type="image/jpeg")

    @app.get("/api/upload-runs/{run_id}/track-snapshot/{track_id}")
    def get_upload_track_snapshot(run_id: str, track_id: str) -> FileResponse:
        safe_id = sanitize_filename(run_id)
        safe_tid = sanitize_filename(track_id)
        p = upload_runs_dir / f"{safe_id}.json"
        if not p.is_file():
            raise HTTPException(status_code=404, detail="Upload run not found.")
        info = json.loads(p.read_text(encoding="utf-8"))
        for rec in info.get("activity_log", []):
            if str(rec.get("track_id")) == safe_tid and rec.get("best_frame_path"):
                sp = Path(rec["best_frame_path"])
                if sp.is_file():
                    return FileResponse(sp, media_type="image/jpeg")
        raise HTTPException(status_code=404, detail="Track snapshot not found.")

    @app.get("/api/upload-runs/{run_id}/frame-thumb/{frame_id}")
    def get_upload_frame_thumb(run_id: str, frame_id: str) -> FileResponse:
        safe_id = sanitize_filename(run_id)
        safe_fid = sanitize_filename(frame_id)
        p = upload_runs_dir / f"{safe_id}.json"
        if not p.is_file():
            raise HTTPException(status_code=404, detail="Upload run not found.")
        info = json.loads(p.read_text(encoding="utf-8"))
        for fitem in info.get("frame_index", []):
            if str(fitem.get("frame_id")) == safe_fid and fitem.get("thumbnail_path"):
                tp = Path(fitem["thumbnail_path"])
                if tp.is_file():
                    return FileResponse(tp, media_type="image/jpeg")
        raise HTTPException(status_code=404, detail="Indexed frame thumbnail not found.")

    @app.get("/api/upload-runs/{run_id}/search")
    def search_upload_run_frames(run_id: str, q: str = Query("")) -> dict[str, Any]:
        safe_id = sanitize_filename(run_id)
        p = upload_runs_dir / f"{safe_id}.json"
        if not p.is_file():
            raise HTTPException(status_code=404, detail="Upload run not found.")
        info = json.loads(p.read_text(encoding="utf-8"))
        return search_video_frames_fts(info["video_id"], q)

    @app.post("/api/runs/start")
    def start_run(req: StartRunRequest, dataset: str = Query("real")) -> dict[str, Any]:
        if req.source_kind == "sample":
            source_path: Path | None = None
            raw_name = Path(req.source_name).name
            for folder in (USER_VIDEO_DIR, SAMPLES_DIR):
                raw_cand = (folder / raw_name).resolve()
                if folder.resolve() in raw_cand.parents and raw_cand.is_file():
                    source_path = raw_cand
                    break
                cand = _safe_child_path(folder, req.source_name)
                if cand.is_file():
                    source_path = cand
                    break
            if source_path is None:
                raise HTTPException(status_code=404, detail=f"Video not found: {req.source_name}")
        else:
            source_path = uploaded_registry.get(req.source_name)
            if source_path is None or not source_path.is_file():
                upload_dir = PROJECT_ROOT / "data" / "videos" / "uploads"
                cand = _safe_child_path(upload_dir, req.source_name)
                if not cand.is_file():
                    raise HTTPException(status_code=404, detail="Uploaded video not found.")
                source_path = cand

        run_id = f"RUN-API-{uuid.uuid4().hex[:8].upper()}"
        tracker.start_run(run_id, req.source_name)
        target_db = resolve_db(dataset)

        thread = threading.Thread(
            target=execute_pipeline_job,
            args=(run_id, source_path, req.source_name, req, target_db),
            daemon=True,
        )
        thread.start()
        return {"run_id": run_id, "status": "running"}

    @app.get("/api/runs/{run_id}/progress")
    def run_progress(run_id: str) -> dict[str, Any]:
        state = tracker.get(run_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found in tracker.")
        return state

    @app.get("/api/runs")
    def list_runs(dataset: str = Query("real")) -> dict[str, Any]:
        svc = DashboardQueryService(resolve_db(dataset))
        return {
            "persisted_runs": svc.list_processing_runs(),
            "live_runs": tracker.list_runs(),
        }

    @app.get("/api/overview")
    def overview(dataset: str = Query("real")) -> dict[str, Any]:
        svc = DashboardQueryService(resolve_db(dataset))
        kpis = svc.get_kpis()
        vkpis = svc.get_video_summary_kpis()
        alerts = svc.list_alerts()
        events = svc.list_events()
        sev_counts: dict[str, int] = {}
        for a in alerts:
            key = str(a.get("severity") or "info").upper()
            sev_counts[key] = sev_counts.get(key, 0) + 1
        band_counts: dict[str, int] = {}
        for e in events:
            key = str(e.get("severity_band") or "NORMAL").upper()
            band_counts[key] = band_counts.get(key, 0) + 1
        return {
            "dataset": dataset,
            "summary": summarize_video_one_sentence(svc),
            "kpis": kpis,
            "video_kpis": vkpis,
            "alerts_by_severity": sev_counts,
            "events_by_band": band_counts,
            "recent_alerts": alerts[:8],
            "timeline_frames": svc.list_video_frames_with_detections(),
        }

    @app.get("/api/frames")
    def list_frames(
        dataset: str = Query("real"),
        run_id: str | None = Query(None),
        zone: str | None = Query(None),
        object_category: str | None = Query(None),
        start_after: str | None = Query(None),
        end_before: str | None = Query(None),
        q: str | None = Query(None),
        only_detections: bool = Query(False),
    ) -> list[dict[str, Any]]:
        svc = DashboardQueryService(resolve_db(dataset))
        if dataset == "real" and not q and not zone and not object_category and not start_after and not end_before:
            vf = svc.list_video_frames_with_detections(
                run_id=run_id, only_with_detections=only_detections
            )
            if vf:
                return vf
        return svc.list_frames(
            zones=[zone] if zone else None,
            categories=[object_category] if object_category else None,
            start_after=start_after,
            end_before=end_before,
            text_search=q,
        )

    @app.get("/api/observations")
    def list_observations(
        dataset: str = Query("real"),
        run_id: str | None = Query(None),
    ) -> list[dict[str, Any]]:
        conn = _open_ro(resolve_db(dataset))
        try:
            if not _table_exists(conn, "observations"):
                return []
            if run_id and _table_exists(conn, "video_frames"):
                rows = conn.execute(
                    """
                    SELECT o.*, f.description, eo.event_id, s.sps, s.ecs, s.severity_band
                    FROM observations o
                    JOIN video_frames vf ON vf.frame_id = o.frame_id
                    LEFT JOIN frames f ON f.frame_id = o.frame_id
                    LEFT JOIN event_observations eo ON eo.observation_id = o.observation_id
                    LEFT JOIN event_scores s ON s.event_id = eo.event_id
                    WHERE vf.processing_run_id = ?
                    ORDER BY o.timestamp ASC, o.observation_id ASC;
                    """,
                    (run_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT o.*, f.description, eo.event_id, s.sps, s.ecs, s.severity_band
                    FROM observations o
                    LEFT JOIN frames f ON f.frame_id = o.frame_id
                    LEFT JOIN event_observations eo ON eo.observation_id = o.observation_id
                    LEFT JOIN event_scores s ON s.event_id = eo.event_id
                    ORDER BY o.timestamp ASC, o.observation_id ASC
                    LIMIT 200;
                    """
                ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                try:
                    meta = json.loads(item.get("metadata_json") or "{}")
                except Exception:
                    meta = {}
                item["track_id"] = meta.get("track_id")
                item["class_name"] = meta.get("class_name")
                item["detection_id"] = meta.get("detection_id")
                out.append(item)
            return out
        finally:
            conn.close()

    @app.post("/api/alerts/{alert_id}/action")
    def alert_operator_action(
        alert_id: str,
        req: OperatorActionRequest,
        dataset: str = Query("real"),
    ) -> dict[str, Any]:
        target = resolve_db(dataset)
        db = DatabaseManager(target)
        db.initialize()
        now_iso = datetime.now(timezone.utc).isoformat()
        with db.transaction() as conn:
            row = conn.execute(
                "SELECT alert_id FROM alerts WHERE alert_id = ?;", (alert_id,)
            ).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail=f"Alert '{alert_id}' not found.")
            conn.execute(
                "UPDATE alerts SET status = ?, updated_at = ? WHERE alert_id = ?;",
                (req.action, now_iso, alert_id),
            )
            conn.execute(
                "INSERT INTO operator_actions (alert_id, action_status, operator_note, acted_at) "
                "VALUES (?, ?, ?, ?);",
                (alert_id, req.action, req.note, now_iso),
            )
            history = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM operator_actions WHERE alert_id = ? ORDER BY action_id ASC;",
                    (alert_id,),
                ).fetchall()
            ]
        return {"alert_id": alert_id, "status": req.action, "acted_at": now_iso, "history": history}

    @app.websocket("/api/ws/runs/{run_id}")
    async def ws_run_stream(websocket: WebSocket, run_id: str) -> None:
        await websocket.accept()
        offset = 0
        try:
            while True:
                events, offset = tracker.get_events_since(run_id, offset)
                for ev in events:
                    await websocket.send_json(ev)
                state = tracker.get(run_id)
                if state is not None and state["status"] != "running" and not events:
                    await websocket.send_json({"type": "state", "run": state})
                    break
                await asyncio.sleep(0.25)
        except WebSocketDisconnect:
            return

    @app.get("/api/frames/{frame_id}/image/{kind}")
    def frame_image(frame_id: str, kind: str, dataset: str = Query("real")) -> FileResponse:
        if kind not in {"original", "annotated"}:
            raise HTTPException(status_code=400, detail="kind must be 'original' or 'annotated'.")
        conn = _open_ro(resolve_db(dataset))
        try:
            if not _table_exists(conn, "video_frames"):
                raise HTTPException(status_code=404, detail="No video frames in this dataset.")
            col = "original_path" if kind == "original" else "annotated_path"
            row = conn.execute(
                f"SELECT {col} FROM video_frames WHERE frame_id = ?;", (frame_id,)
            ).fetchone()
            if row is None or not row[0]:
                raise HTTPException(status_code=404, detail="Frame image not found.")
            img_path = Path(row[0]).resolve()
            allowed_root = (PROJECT_ROOT / "data" / "frames").resolve()
            if allowed_root not in img_path.parents or not img_path.is_file():
                raise HTTPException(status_code=404, detail="Image file unavailable on disk.")
            return FileResponse(str(img_path))
        finally:
            conn.close()

    @app.get("/api/videos/{video_id}/stream")
    def stream_video(video_id: str, dataset: str = Query("real")) -> FileResponse:
        conn = _open_ro(resolve_db(dataset))
        try:
            if not _table_exists(conn, "videos"):
                raise HTTPException(status_code=404, detail="No videos table in this dataset.")
            row = conn.execute(
                "SELECT stored_path FROM videos WHERE video_id = ?;", (video_id,)
            ).fetchone()
            if row is None or not row[0]:
                raise HTTPException(status_code=404, detail="Video not found.")
            vpath = Path(row[0]).resolve()
            allowed_root = (PROJECT_ROOT / "data" / "videos").resolve()
            if allowed_root not in vpath.parents or not vpath.is_file():
                raise HTTPException(status_code=404, detail="Video file unavailable on disk.")
            return FileResponse(str(vpath))
        finally:
            conn.close()

    @app.get("/api/detections")
    def list_detections(
        dataset: str = Query("real"),
        class_name: str | None = Query(None),
    ) -> list[dict[str, Any]]:
        conn = _open_ro(resolve_db(dataset))
        try:
            if not _table_exists(conn, "detections"):
                return []
            if class_name:
                rows = conn.execute(
                    "SELECT * FROM detections WHERE class_name = ? ORDER BY confidence DESC;",
                    (class_name,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM detections ORDER BY confidence DESC;"
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    @app.get("/api/events")
    def list_events(
        dataset: str = Query("real"),
        zone: str | None = Query(None),
        status: str | None = Query(None),
        band: str | None = Query(None),
    ) -> list[dict[str, Any]]:
        svc = DashboardQueryService(resolve_db(dataset))
        return svc.list_events(
            zones=[zone] if zone else None,
            statuses=[status] if status else None,
            bands=[band] if band else None,
        )

    @app.get("/api/events/{event_id}")
    def event_detail(event_id: str, dataset: str = Query("real")) -> dict[str, Any]:
        target = resolve_db(dataset)
        svc = DashboardQueryService(target)
        detail = svc.get_event_detail(event_id)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"Event '{event_id}' not found.")
        conn = _open_ro(target)
        try:
            verify_rec = None
            if _table_exists(conn, "verify_records"):
                vrow = conn.execute(
                    "SELECT * FROM verify_records WHERE event_id = ?;", (event_id,)
                ).fetchone()
                verify_rec = dict(vrow) if vrow else None
            detail["verify_result"] = verify_rec
        finally:
            conn.close()
        return detail

    @app.get("/api/scores")
    def list_scores(dataset: str = Query("real")) -> list[dict[str, Any]]:
        conn = _open_ro(resolve_db(dataset))
        try:
            if not _table_exists(conn, "event_scores"):
                return []
            rows = conn.execute(
                "SELECT * FROM event_scores ORDER BY sps DESC, ecs DESC;"
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                try:
                    meta = json.loads(item.get("metadata_json") or "{}")
                except Exception:
                    meta = {}
                item["track_id"] = meta.get("track_id")
                item["class_name"] = meta.get("class_name")
                item["detection_id"] = meta.get("detection_id")
                out.append(item)
            return out
        finally:
            conn.close()

    @app.get("/api/alerts")
    def list_alerts(
        dataset: str = Query("real"),
        severity: str | None = Query(None),
    ) -> list[dict[str, Any]]:
        svc = DashboardQueryService(resolve_db(dataset))
        alerts = svc.list_alerts(severities=[severity] if severity else None)
        for a in alerts:
            a["recommended_action"] = recommend_action_for_alert(a)
        return alerts

    @app.get("/api/alerts/{alert_id}")
    def alert_detail(alert_id: str, dataset: str = Query("real")) -> dict[str, Any]:
        """Full 'Why this alert?' payload: value x weight = contribution terms."""
        target = resolve_db(dataset)
        svc = DashboardQueryService(target)
        detail = svc.get_alert_detail(alert_id)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"Alert '{alert_id}' not found.")

        sps_pol = SPSPolicy()
        ecs_pol = ECSPolicy()
        bundle = detail.get("evidence_bundle") or {}
        sb = bundle.get("sps_breakdown") or {}
        eb = bundle.get("ecs_breakdown") or {}

        detail["sps_terms"] = [
            {"term": "Persistence (P)", "value": sb.get("persistence", 0.0), "weight": sps_pol.weight_persistence, "contribution": round(float(sb.get("persistence", 0.0)) * sps_pol.weight_persistence, 2)},
            {"term": "Zone Sensitivity (Z)", "value": sb.get("zone_sensitivity", 0.0), "weight": sps_pol.weight_zone, "contribution": round(float(sb.get("zone_sensitivity", 0.0)) * sps_pol.weight_zone, 2)},
            {"term": "Time Risk (T)", "value": sb.get("time_risk", 0.0), "weight": sps_pol.weight_time_risk, "contribution": round(float(sb.get("time_risk", 0.0)) * sps_pol.weight_time_risk, 2)},
            {"term": "Repetition (R)", "value": sb.get("repetition", 0.0), "weight": sps_pol.weight_repetition, "contribution": round(float(sb.get("repetition", 0.0)) * sps_pol.weight_repetition, 2)},
            {"term": "Movement Anomaly (M)", "value": sb.get("movement_anomaly", 0.0), "weight": sps_pol.weight_movement, "contribution": round(float(sb.get("movement_anomaly", 0.0)) * sps_pol.weight_movement, 2)},
        ]
        detail["ecs_terms"] = [
            {"term": "Observation Quality (V)", "value": eb.get("observation_quality", 0.0), "weight": ecs_pol.weight_observation_quality, "contribution": round(float(eb.get("observation_quality", 0.0)) * ecs_pol.weight_observation_quality, 2)},
            {"term": "Consistency (C)", "value": eb.get("consistency", 0.0), "weight": ecs_pol.weight_consistency, "contribution": round(float(eb.get("consistency", 0.0)) * ecs_pol.weight_consistency, 2)},
            {"term": "Timestamp & Telemetry (T)", "value": eb.get("timestamp_telemetry", 0.0), "weight": ecs_pol.weight_timestamp_telemetry, "contribution": round(float(eb.get("timestamp_telemetry", 0.0)) * ecs_pol.weight_timestamp_telemetry, 2)},
            {"term": "Structured Evidence (Q)", "value": eb.get("structured_evidence", 0.0), "weight": ecs_pol.weight_structured_evidence, "contribution": round(float(eb.get("structured_evidence", 0.0)) * ecs_pol.weight_structured_evidence, 2)},
        ]
        detail["thresholds"] = load_yaml_policy().get("outcomes", {})
        detail["recommended_action"] = recommend_action_for_alert(detail)

        conn = _open_ro(target)
        try:
            merge_history: list[dict[str, Any]] = []
            if _table_exists(conn, "correlation_decisions") and detail.get("event_id"):
                merge_history = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT * FROM correlation_decisions WHERE event_id = ? ORDER BY decision_id ASC;",
                        (detail["event_id"],),
                    ).fetchall()
                ]
            verify_rec = None
            if _table_exists(conn, "verify_records") and detail.get("event_id"):
                vrow = conn.execute(
                    "SELECT * FROM verify_records WHERE event_id = ?;", (detail["event_id"],)
                ).fetchone()
                verify_rec = dict(vrow) if vrow else None
            op_actions: list[dict[str, Any]] = []
            if _table_exists(conn, "operator_actions"):
                op_actions = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT * FROM operator_actions WHERE alert_id = ? ORDER BY action_id ASC;",
                        (alert_id,),
                    ).fetchall()
                ]
            evidence_timeline: list[dict[str, Any]] = []
            fids = detail.get("evidence_frame_ids") or []
            if fids and _table_exists(conn, "frames"):
                placeholders = ",".join("?" for _ in fids)
                evidence_timeline = [
                    dict(r)
                    for r in conn.execute(
                        f"SELECT frame_id, timestamp, zone, object_category, activity, description, telemetry_id "
                        f"FROM frames WHERE frame_id IN ({placeholders}) ORDER BY timestamp ASC;",
                        fids,
                    ).fetchall()
                ]

            sps_val = float(detail.get("sps") or 0.0)
            ecs_val = float(detail.get("ecs") or 0.0)
            if sps_val >= 75.0 and ecs_val < 70.0:
                interpretation = (
                    "High potential concern, but supporting evidence is incomplete/moderate. "
                    "Operator review required rather than treating as confirmed."
                )
            elif sps_val >= 50.0 and ecs_val >= 70.0:
                interpretation = (
                    "Elevated/High security pressure backed by strong evidence completeness. "
                    "Review supporting frames and verify whether intervention is required."
                )
            elif ecs_val < 50.0:
                interpretation = (
                    "Evidence confidence is low due to incomplete/conflicting observations or missing telemetry. "
                    "Verify source frames before drawing conclusions."
                )
            else:
                interpretation = "Contextual alert logged for operator awareness."

            detail["merge_history"] = merge_history
            detail["verify_result"] = verify_rec
            detail["operator_actions"] = op_actions
            detail["evidence_timeline"] = evidence_timeline
            detail["two_dimensional_interpretation"] = interpretation
        finally:
            conn.close()
        return detail

    @app.get("/api/search")
    def search(q: str = Query(..., min_length=1), dataset: str = Query("real")) -> dict[str, Any]:
        svc = DashboardQueryService(resolve_db(dataset))
        return {
            "query": q,
            "frames": svc.list_frames(text_search=q)[:25],
            "events": svc.list_events(event_id_search=q)[:25],
        }

    @app.post("/api/chat")
    def chat(req: ChatRequest, dataset: str = Query("real")) -> dict[str, Any]:
        agent = SentinelAnalystAgent(resolve_db(dataset))
        return agent.ask(req.question).model_dump(mode="json")

    @app.websocket("/api/ws/live-camera")
    async def live_camera_ws(
        websocket: WebSocket,
        zone: str = Query("main_gate"),
        simulated_time: str | None = Query(None),
        confidence_threshold: float = Query(0.35),
    ) -> None:
        await websocket.accept()
        import cv2
        import numpy as np

        session_id = f"CAM-{uuid.uuid4().hex[:8].upper()}"
        try:
            default_zone = ZoneId(zone)
        except Exception:
            default_zone = ZoneId.MAIN_GATE

        # Optional simulated wall-clock anchor (e.g. "00:01"); default is real UTC time
        session_real_start = datetime.now(timezone.utc)
        sim_anchor: datetime | None = None
        if simulated_time and simulated_time.strip():
            parts = simulated_time.strip().split(":")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                hh = max(0, min(23, int(parts[0])))
                mm = max(0, min(59, int(parts[1])))
                sim_anchor = session_real_start.replace(
                    hour=hh, minute=mm, second=0, microsecond=0
                )

        # Isolated per-session SQLite DB & tracker (no raw video stored)
        tmp_dir = tempfile.TemporaryDirectory(prefix=f"sentinel_{session_id}_")
        session_db_path = Path(tmp_dir.name) / f"{session_id}.db"
        db = DatabaseManager(session_db_path)
        db.initialize()

        detector = YoloObjectDetector(
            DetectorConfig(
                model_weights=default_model_weights(),
                confidence_threshold=max(0.05, min(0.95, float(confidence_threshold))),
                img_size=640,
                enable_tracking=True,
                detect_all_coco=True,
            )
        )
        detector.initialize()
        detector.reset_tracker()
        active_map = getattr(detector, "_active_classes", None) or dict(SUPPORTED_COCO_CLASSES)
        name_to_id = {v: k for k, v in active_map.items()}

        adapter = PerceptionAdapter()
        event_memory = EventMemoryService(db)
        scoring_svc = ScoringAndAlertService(db)
        vlm_client = CachedVLMClient()
        track_votes: dict[int, Counter[str]] = defaultdict(Counter)
        track_conf_sums: dict[int, dict[str, float]] = defaultdict(dict)
        described_events: set[str] = set()
        evidence_dir = PROJECT_ROOT / "data" / "frames" / "camera_evidence" / session_id
        loop = asyncio.get_running_loop()

        def _process_jpeg(jpeg_bytes: bytes, seq: int) -> tuple[dict[str, Any], list[tuple[str, bytes, list[str]]]]:
            t0 = time.perf_counter()
            arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame_bgr is None:
                raise ValueError("Invalid JPEG frame bytes.")
            ih, iw = frame_bgr.shape[:2]

            now_real = datetime.now(timezone.utc)
            if sim_anchor is not None:
                elapsed_s = max(0.0, (now_real - session_real_start).total_seconds())
                frame_ts = sim_anchor + timedelta(seconds=elapsed_s)
            else:
                frame_ts = now_real

            frame_id = f"{session_id}-F{seq:05d}"
            det_res = detector.detect_array(frame_bgr, frame_id)

            # Running majority-vote class per track_id within this session
            for d in det_res.detections:
                if d.track_id is not None:
                    track_votes[d.track_id][d.class_name] += 1
                    track_conf_sums[d.track_id][d.class_name] = (
                        track_conf_sums[d.track_id].get(d.class_name, 0.0) + d.confidence
                    )
                    best_cls = max(
                        track_votes[d.track_id].keys(),
                        key=lambda cn: (
                            track_votes[d.track_id][cn],
                            track_conf_sums[d.track_id].get(cn, 0.0),
                            cn,
                        ),
                    )
                    if best_cls != d.class_name:
                        d.class_name = best_cls
                        if best_cls in name_to_id:
                            d.class_id = name_to_id[best_cls]

            # Build in-memory ExtractedFrame (never writing raw video or non-alert frames)
            ef = ExtractedFrame(
                video_id=session_id,
                frame_id=frame_id,
                processing_run_id=session_id,
                original_frame_index=seq - 1,
                source_timestamp_ms=round((now_real - session_real_start).total_seconds() * 1000.0, 1),
                timestamp_reliable=True,
                width=iw,
                height=ih,
                original_image_path=f"camera://{session_id}/{frame_id}",
                extracted_at=frame_ts,
            )

            sim_tel = generate_simulated_telemetry(
                frame_ts, default_zone, step_index=seq - 1
            )
            tel_id = f"TEL-SIM-{frame_id}"
            tel_obj = Telemetry(
                telemetry_id=tel_id,
                timestamp=frame_ts,
                altitude_m=sim_tel.altitude,
                drone_id="DRN-SIM-01",
                metadata={
                    "simulated": True,
                    "zone": default_zone.value,
                    "camera_id": f"CAM-{session_id[-4:]}",
                    "label": sim_tel.label,
                    "x": sim_tel.x,
                    "y": sim_tel.y,
                },
            )
            frame_obj, obs_list = adapter.to_frame_and_observations(
                ef,
                det_res.detections,
                annotated_image_path=None,
                zone=default_zone,
                video_base_time_utc=frame_ts,
                telemetry_id=tel_id,
                model_name=detector.model_name,
                processing_run_id=session_id,
            )

            with db.transaction() as conn:
                TelemetryRepository.insert_if_absent(conn, tel_obj)
                FrameRepository.insert_if_absent(conn, frame_obj)
                for obs_obj in obs_list:
                    ObservationRepository.insert_if_absent(conn, obs_obj)

            event_memory.process_uncorrelated()
            scoring_rep = scoring_svc.run()

            svc = DashboardQueryService(session_db_path)
            all_alerts = svc.list_alerts()
            all_events = svc.list_events()

            # Save ONLY alert evidence frames (never raw video or non-alert frames)
            alert_saved = False
            saved_evidence_url: str | None = None
            if scoring_rep.alerts_created > 0 or scoring_rep.alerts_deduplicated_updated > 0:
                evidence_dir.mkdir(parents=True, exist_ok=True)
                ev_orig = evidence_dir / f"{frame_id}.jpg"
                ev_ann = evidence_dir / f"{frame_id}_annotated.jpg"
                cv2.imwrite(str(ev_orig), frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
                FrameAnnotator().annotate(ev_orig, det_res.detections, ev_ann)
                alert_saved = True
                saved_evidence_url = f"/api/camera-evidence/{session_id}/{frame_id}_annotated.jpg"

            # Queue VLM ONLY on key events (new alert or high-interest activity not yet described)
            vlm_jobs: list[tuple[str, bytes, list[str]]] = []
            for ev in all_events:
                eid = ev["event_id"]
                act = ev.get("activity_summary") or ""
                has_alert = int(ev.get("alert_count") or 0) > 0
                is_key = has_alert or act in {
                    "loitering",
                    "wandering",
                    "restricted_zone_entry",
                    "repeat_visit",
                }
                if is_key and eid not in described_events:
                    described_events.add(eid)
                    vlm_jobs.append(
                        (
                            eid,
                            jpeg_bytes,
                            sorted({d.class_name for d in det_res.detections}),
                        )
                    )

            obs_payload = [
                {
                    "observation_id": o.observation_id,
                    "frame_id": o.frame_id,
                    "timestamp": o.timestamp.isoformat(),
                    "zone": o.zone.value,
                    "object_category": o.object_category.value if o.object_category else None,
                    "class_name": o.metadata.get("class_name"),
                    "track_id": o.metadata.get("track_id"),
                    "activity": o.activity,
                    "detector_confidence": o.detector_confidence,
                }
                for o in obs_list
            ]
            det_payload = [
                {
                    **d.model_dump(mode="json"),
                    "zone": obs_list[idx].zone.value if idx < len(obs_list) else default_zone.value,
                }
                for idx, d in enumerate(det_res.detections)
            ]

            proc_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            top_event = all_events[0] if all_events else None
            payload = {
                "type": "camera_result",
                "session_id": session_id,
                "seq": seq,
                "frame_id": frame_id,
                "timestamp": frame_ts.isoformat(),
                "simulated_time_active": sim_anchor is not None,
                "processing_ms": proc_ms,
                "detections": det_payload,
                "observations": obs_payload,
                "events": all_events,
                "alerts": all_alerts,
                "latest_sps": top_event.get("sps") if top_event else 0.0,
                "latest_ecs": top_event.get("ecs") if top_event else 0.0,
                "latest_band": top_event.get("severity_band") if top_event else "NORMAL",
                "latest_activity": top_event.get("activity_summary") if top_event else "none",
                "latest_story": top_event.get("summary") if top_event else "Monitoring live camera feed.",
                "alert_evidence_saved": alert_saved,
                "saved_evidence_url": saved_evidence_url,
                "simulated_telemetry": {
                    "telemetry_id": tel_id,
                    "simulated": True,
                    "label": sim_tel.label,
                    "x": sim_tel.x,
                    "y": sim_tel.y,
                    "altitude": sim_tel.altitude,
                },
            }
            return payload, vlm_jobs

        async def _run_vlm_key_event(eid: str, fid: str, jpg: bytes, classes: list[str]) -> None:
            def _call() -> dict[str, Any]:
                tmp_jpg = Path(tmp_dir.name) / f"{fid}_vlm.jpg"
                tmp_jpg.write_bytes(jpg)
                return vlm_client.describe_frame(tmp_jpg, detected_classes=classes).model_dump(mode="json")

            try:
                vlm_data = await asyncio.to_thread(_call)
                await websocket.send_json(
                    {
                        "type": "vlm_update",
                        "session_id": session_id,
                        "event_id": eid,
                        "frame_id": fid,
                        "vlm": vlm_data,
                    }
                )
            except Exception:
                pass

        await websocket.send_json(
            {
                "type": "session_ready",
                "session_id": session_id,
                "zone": default_zone.value,
                "simulated_time": simulated_time or None,
                "simulated_telemetry_label": "SIMULATED TELEMETRY — NOT REAL FLIGHT DATA",
            }
        )

        seq = 0
        try:
            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                raw_bytes: bytes | None = msg.get("bytes")
                if raw_bytes is None and msg.get("text"):
                    parsed = json.loads(msg["text"])
                    if parsed.get("type") == "stop":
                        break
                    b64 = parsed.get("image_b64", "")
                    if "," in b64:
                        b64 = b64.split(",", 1)[1]
                    if b64:
                        raw_bytes = base64.b64decode(b64)
                    if parsed.get("seq") is not None:
                        seq = int(parsed["seq"])
                    else:
                        seq += 1
                else:
                    seq += 1

                if not raw_bytes:
                    continue

                payload, vlm_jobs = await asyncio.to_thread(_process_jpeg, raw_bytes, seq)
                await websocket.send_json(payload)
                for eid, jpg, classes in vlm_jobs:
                    loop.create_task(_run_vlm_key_event(eid, payload["frame_id"], jpg, classes))
        except WebSocketDisconnect:
            pass
        finally:
            try:
                tmp_dir.cleanup()
            except Exception:
                pass

    # Serve built React SPA if frontend/dist exists
    if FRONTEND_DIST.is_dir():
        assets_dir = FRONTEND_DIST / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str) -> Any:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found.")
            cand = (FRONTEND_DIST / full_path).resolve()
            if full_path and FRONTEND_DIST.resolve() in cand.parents and cand.is_file():
                return FileResponse(str(cand))
            return FileResponse(str(FRONTEND_DIST / "index.html"))
    else:
        @app.get("/")
        def root_info() -> dict[str, str]:
            return {
                "service": "Sentinel FastAPI",
                "docs": "/docs",
                "note": "React frontend not built locally (Node.js not installed). Build via Dockerfile multi-stage build or `cd frontend && npm install && npm run build`.",
            }

    return app


app = create_app()
