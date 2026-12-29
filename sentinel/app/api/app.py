"""FastAPI backend wrapping Sentinel's existing SQLite DB and perception/scoring services.

Never rewrites SPS, ECS, correlation rules, or alert logic.
Serves the built React frontend from ``frontend/dist`` when present.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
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
from sentinel.app.dashboard.services.query_service import DashboardQueryService
from sentinel.app.perception import (
    DetectorConfig,
    FrameExtractionConfig,
    VideoValidationError,
    VideoValidator,
)
from sentinel.app.perception.integration import VideoIntelligencePipeline
from sentinel.app.perception.video_validator import (
    SUPPORTED_VIDEO_EXTENSIONS,
    sanitize_filename,
)
from sentinel.app.perception.vlm_client import CachedVLMClient
from sentinel.app.schemas import ZoneId
from sentinel.app.scoring.policy import ECSPolicy, SPSPolicy
from sentinel.app.storage import DatabaseManager
from sentinel.app.yaml_config import load_yaml_policy

logger = logging.getLogger("sentinel.api")

MAX_UPLOAD_BYTES = int(os.getenv("SENTINEL_MAX_UPLOAD_MB", "50")) * 1024 * 1024
MAX_VIDEO_DURATION_SECONDS = float(os.getenv("SENTINEL_MAX_VIDEO_DURATION_S", "300"))
DEFAULT_REAL_DB = PROJECT_ROOT / "data" / "processing" / "real_video_experiment.db"
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
LEGACY_SAMPLES_DIR = PROJECT_ROOT / "data" / "videos" / "samples"
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


class StartRunRequest(BaseModel):
    """Payload starting a unified pipeline run on a sample or uploaded video."""

    source_kind: str = Field(..., pattern="^(sample|uploaded)$")
    source_name: str
    zone: str = "parking"
    sampling_interval_seconds: float = Field(default=2.0, ge=0.25, le=30.0)
    max_frames: int = Field(default=30, ge=1, le=200)
    confidence_threshold: float = Field(default=0.25, ge=0.05, le=0.95)
    enable_tracking: bool = False
    simulated_telemetry: dict[str, Any] | None = None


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
            tracker.set_stage(run_id, "ingest", "done", f"{meta.width}x{meta.height}, {meta.duration_seconds}s")

            tracker.set_stage(run_id, "frames", "running", f"Sampling every {req.sampling_interval_seconds}s")
            tracker.set_stage(run_id, "detection", "running", "Running YOLO11n inference")
            db = DatabaseManager(target_db)
            pipe = VideoIntelligencePipeline(
                db,
                data_root=PROJECT_ROOT / "data",
                detector_config=DetectorConfig(
                    confidence_threshold=req.confidence_threshold,
                    enable_tracking=req.enable_tracking,
                ),
                extraction_config=FrameExtractionConfig(
                    sampling_interval_seconds=req.sampling_interval_seconds,
                    max_frames=req.max_frames,
                ),
            )
            e2e = pipe.process_video_end_to_end(
                source_path,
                original_filename=original_name,
                zone=ZoneId(req.zone),
                run_id=run_id,
            )
            if e2e.processing.status == "failed":
                err = "; ".join(e2e.processing.errors)
                tracker.set_stage(run_id, "detection", "failed", err)
                tracker.finish_run(run_id, "failed", error=err)
                return

            tracker.set_stage(run_id, "frames", "done", f"{e2e.processing.total_extracted_frames} frames")
            tracker.set_stage(
                run_id,
                "detection",
                "done",
                f"{e2e.processing.total_detection_instances} instances ({e2e.processing.execution_device})",
            )

            # Optional VLM description (cached / no-key safe fallback)
            tracker.set_stage(run_id, "description", "running", "Describing frame attributes")
            vlm = CachedVLMClient()
            vlm_status = "cached/api" if vlm.api_key else "no_key_fallback"
            tracker.set_stage(run_id, "description", "done", vlm_status)

            tracker.set_stage(
                run_id,
                "memory",
                "done",
                f"{e2e.temporal.events_created if e2e.temporal else 0} events",
            )
            tracker.set_stage(
                run_id,
                "scoring",
                "done",
                f"{e2e.scoring.events_scored if e2e.scoring else 0} scored",
            )
            tracker.set_stage(
                run_id,
                "alert",
                "done",
                f"{e2e.scoring.alerts_created if e2e.scoring else 0} alerts",
            )
            tracker.finish_run(run_id, "completed", result=e2e.model_dump(mode="json"))
        except Exception as exc:
            logger.exception("Pipeline run %s failed", run_id)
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

    @app.get("/api/samples")
    def list_samples() -> list[dict[str, Any]]:
        found: dict[str, dict[str, Any]] = {}
        for folder in (SAMPLES_DIR, LEGACY_SAMPLES_DIR):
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

    @app.post("/api/runs/start")
    def start_run(req: StartRunRequest, dataset: str = Query("real")) -> dict[str, Any]:
        if req.source_kind == "sample":
            source_path: Path | None = None
            for folder in (SAMPLES_DIR, LEGACY_SAMPLES_DIR):
                cand = _safe_child_path(folder, req.source_name)
                if cand.is_file():
                    source_path = cand
                    break
            if source_path is None:
                raise HTTPException(status_code=404, detail=f"Sample not found: {req.source_name}")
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
        zone: str | None = Query(None),
        q: str | None = Query(None),
        only_detections: bool = Query(False),
    ) -> list[dict[str, Any]]:
        svc = DashboardQueryService(resolve_db(dataset))
        if dataset == "real" and not q and not zone:
            vf = svc.list_video_frames_with_detections(only_with_detections=only_detections)
            if vf:
                return vf
        return svc.list_frames(zones=[zone] if zone else None, text_search=q)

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
            return [dict(r) for r in rows]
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
            detail["merge_history"] = merge_history
            detail["verify_result"] = verify_rec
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
