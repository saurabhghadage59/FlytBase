"""Real-only uploaded drone video analysis using VisDrone YOLO11m + ByteTrack.

Processes uploaded videos at ~5 FPS with ``dronefreak/visdrone-yolo11m``
(``imgsz=960``, ``conf=0.25``), maps VisDrone classes to canonical labels,
logs each track once with first/last seen times and frame IDs, computes
config-driven 0-100 security scores (zone=40, night=30, long_stay=20,
repeat_visit=10; alert >= 70), and saves an annotated MP4 video.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from sentinel.app.config import PROJECT_ROOT

logger = logging.getLogger("sentinel.perception.visdrone_upload")

VISDRONE_CLASS_MAP: dict[str, str] = {
    "pedestrian": "person",
    "people": "person",
    "bicycle": "bicycle",
    "car": "car",
    "van": "van",
    "truck": "truck",
    "bus": "bus",
    "motor": "bike",
}

ZONE_MOVEMENT_WARNING = (
    "Warning: Image-space zones are unreliable if the drone camera moves or pans."
)


@dataclass(frozen=True)
class UploadScoringConfig:
    """Authoritative upload detection and security-score policy from zones.yaml."""

    model_repo: str = "dronefreak/visdrone-yolo11m"
    model_path: str = "models/visdrone_yolo11m_best.pt"
    imgsz: int = 960
    conf: float = 0.25
    target_fps: float = 5.0
    restricted_zone_points: int = 40
    night_points: int = 30
    long_stay_points: int = 20
    repeat_visit_points: int = 10
    alert_threshold: int = 70
    long_stay_min_seconds: float = 5.0
    repeat_gap_seconds: float = 2.0
    night_start_hour: int = 22
    night_end_hour: int = 6


def load_upload_scoring_config(
    config_path: Path | None = None,
) -> UploadScoringConfig:
    """Load ``upload_security_scoring`` from ``config/zones.yaml``.

    Args:
        config_path: Optional override path to YAML config.

    Returns:
        Populated ``UploadScoringConfig``.
    """
    target = config_path or (PROJECT_ROOT / "config" / "zones.yaml")
    if not target.is_file():
        return UploadScoringConfig()
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    section = raw.get("upload_security_scoring") or {}
    return UploadScoringConfig(
        model_repo=str(section.get("model_repo", "dronefreak/visdrone-yolo11m")),
        model_path=str(section.get("model_path", "models/visdrone_yolo11m_best.pt")),
        imgsz=int(section.get("imgsz", 960)),
        conf=float(section.get("conf", 0.25)),
        target_fps=float(section.get("target_fps", 5.0)),
        restricted_zone_points=int(section.get("restricted_zone_points", 40)),
        night_points=int(section.get("night_points", 30)),
        long_stay_points=int(section.get("long_stay_points", 20)),
        repeat_visit_points=int(section.get("repeat_visit_points", 10)),
        alert_threshold=int(section.get("alert_threshold", 70)),
        long_stay_min_seconds=float(section.get("long_stay_min_seconds", 5.0)),
        repeat_gap_seconds=float(section.get("repeat_gap_seconds", 2.0)),
        night_start_hour=int(section.get("night_start_hour", 22)),
        night_end_hour=int(section.get("night_end_hour", 6)),
    )


def point_in_polygon(
    x: float,
    y: float,
    polygon: list[tuple[float, float]] | list[list[float]] | None,
) -> bool:
    """Return True if normalized point ``(x, y)`` lies inside ``polygon``.

    Args:
        x: Normalized horizontal coordinate in [0, 1].
        y: Normalized vertical coordinate in [0, 1].
        polygon: List of at least 3 ``(x, y)`` vertices.

    Returns:
        True if inside polygon, False when no valid polygon is provided or outside.
    """
    if not polygon or len(polygon) < 3:
        return False
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = float(polygon[i][0]), float(polygon[i][1])
        xj, yj = float(polygon[j][0]), float(polygon[j][1])
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) if (yj - yi) != 0 else 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def _fmt_rel_seconds(seconds: float) -> str:
    mins = int(seconds // 60)
    rem = seconds - mins * 60
    return f"{mins:02d}:{rem:04.1f}"


def _validate_hhmm(raw: str | None) -> str | None:
    if not raw or not raw.strip():
        return None
    cleaned = raw.strip()
    if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", cleaned):
        raise ValueError("Start time must be in HH:MM 24-hour format (or left blank).")
    return cleaned


def _add_hhmm(start_hhmm: str, offset_seconds: float) -> str:
    hh, mm = (int(p) for p in start_hhmm.split(":"))
    total_mins = (hh * 60 + mm + int(round(offset_seconds / 60.0))) % (24 * 60)
    return f"{total_mins // 60:02d}:{total_mins % 60:02d}"


def _is_night_hhmm(hhmm: str, start_hour: int, end_hour: int) -> bool:
    hh = int(hhmm.split(":")[0])
    if start_hour > end_hour:
        return hh >= start_hour or hh < end_hour
    return start_hour <= hh < end_hour


@dataclass
class _TrackAccumulator:
    track_key: str
    class_votes: Counter[str] = field(default_factory=Counter)
    first_sec: float = 0.0
    last_sec: float = 0.0
    first_frame_id: str = ""
    last_frame_id: str = ""
    frame_ids: list[str] = field(default_factory=list)
    seen_secs: list[float] = field(default_factory=list)
    max_conf: float = 0.0
    entered_zone: bool = False
    zone_seen_secs: list[float] = field(default_factory=list)


def _transcode_h264_if_available(mp4_path: Path) -> None:
    """Transcode OpenCV mp4v output to browser-playable H.264 if ffmpeg exists."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or not mp4_path.is_file():
        return
    tmp_out = mp4_path.with_suffix(".h264.mp4")
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(mp4_path),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(tmp_out),
            ],
            capture_output=True,
            timeout=120,
            check=False,
        )
        if proc.returncode == 0 and tmp_out.is_file() and tmp_out.stat().st_size > 0:
            tmp_out.replace(mp4_path)
        else:
            tmp_out.unlink(missing_ok=True)
    except Exception as exc:
        logger.warning("ffmpeg transcode skipped (%s)", exc)
        tmp_out.unlink(missing_ok=True)


def analyze_uploaded_drone_video(
    video_path: Path | str,
    run_id: str,
    *,
    location: str | None = None,
    start_time_hhmm: str | None = None,
    user_polygon: list[list[float]] | list[tuple[float, float]] | None = None,
    output_dir: Path | None = None,
    config: UploadScoringConfig | None = None,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """Run real VisDrone YOLO11m + ByteTrack analysis on an uploaded drone video.

    Args:
        video_path: Path to the uploaded video file.
        run_id: Unique run identifier.
        location: Optional user-entered location; defaults to ``"unknown"`` if blank.
        start_time_hhmm: Optional ``HH:MM`` start time; ``"unknown"`` if blank.
        user_polygon: Optional user-drawn restricted zone polygon in normalized [0, 1] coords.
        output_dir: Directory where the annotated MP4 and first-frame preview are saved.
        config: Optional ``UploadScoringConfig`` override.
        max_frames: Optional cap on processed frames (None processes entire video at ~5 FPS).

    Returns:
        Dictionary containing strictly real counts, per-track log, per-track scores,
        alerts with reasons, summary, and output media paths.

    Raises:
        ValueError: If video cannot be opened or start_time_hhmm is invalid.
        FileNotFoundError: If the configured VisDrone weights file is missing.
    """
    from ultralytics import YOLO

    cfg = config or load_upload_scoring_config()
    clean_location = location.strip() if location and location.strip() else "unknown"
    clean_start_time = _validate_hhmm(start_time_hhmm)
    has_user_zone = bool(user_polygon and len(user_polygon) >= 3)

    model_file = Path(cfg.model_path)
    if not model_file.is_absolute():
        model_file = PROJECT_ROOT / model_file
    if not model_file.is_file():
        raise FileNotFoundError(f"VisDrone model weights not found: {model_file}")

    src = Path(video_path)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError(f"Unable to open uploaded video: {src.name}")

    out_root = output_dir or (PROJECT_ROOT / "data" / "videos" / "annotated" / run_id)
    out_root.mkdir(parents=True, exist_ok=True)
    annotated_video_path = out_root / f"{run_id}_annotated.mp4"
    first_frame_path = out_root / f"{run_id}_first_frame.jpg"

    model = YOLO(str(model_file))

    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if src_fps <= 0.0:
            src_fps = 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if width <= 0 or height <= 0:
            raise ValueError("Uploaded video reported invalid dimensions.")

        step = max(1, int(round(src_fps / max(0.5, cfg.target_fps))))
        effective_fps = src_fps / step
        writer = cv2.VideoWriter(
            str(annotated_video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            effective_fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError("Failed to initialize VideoWriter for annotated video.")

        tracks: dict[str, _TrackAccumulator] = {}
        class_detection_counts: Counter[str] = Counter()
        total_detections = 0
        processed_frames = 0
        frame_idx = 0
        untracked_seq = 0
        duration_sec = 0.0
        poly_px: np.ndarray | None = None
        if has_user_zone and user_polygon is not None:
            poly_px = np.array(
                [[int(pt[0] * width), int(pt[1] * height)] for pt in user_polygon],
                dtype=np.int32,
            )

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx == 0:
                    cv2.imwrite(str(first_frame_path), frame)

                if frame_idx % step == 0:
                    if max_frames is not None and processed_frames >= max_frames:
                        break
                    processed_frames += 1
                    frame_id = f"F{processed_frames:04d}"
                    rel_sec = frame_idx / src_fps
                    duration_sec = max(duration_sec, rel_sec)

                    results = model.track(
                        frame,
                        imgsz=cfg.imgsz,
                        conf=cfg.conf,
                        persist=True,
                        tracker="bytetrack.yaml",
                        verbose=False,
                    )
                    annotated = frame.copy()
                    if poly_px is not None:
                        overlay = annotated.copy()
                        cv2.fillPoly(overlay, [poly_px], (0, 0, 220))
                        cv2.addWeighted(overlay, 0.16, annotated, 0.84, 0, annotated)
                        cv2.polylines(annotated, [poly_px], True, (0, 140, 255), 2)
                        cv2.putText(
                            annotated,
                            "USER RESTRICTED ZONE",
                            (int(poly_px[0][0]) + 6, max(22, int(poly_px[0][1]) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 165, 255),
                            2,
                        )

                    boxes = results[0].boxes if results else None
                    names = results[0].names if results else model.names
                    if boxes is not None and len(boxes) > 0:
                        xyxy_all = boxes.xyxy.cpu().numpy()
                        conf_all = boxes.conf.cpu().numpy()
                        cls_all = boxes.cls.cpu().numpy()
                        id_all = (
                            boxes.id.cpu().numpy() if boxes.id is not None else None
                        )

                        for idx in range(len(xyxy_all)):
                            raw_cls_id = int(cls_all[idx])
                            raw_name = str(names.get(raw_cls_id, "")).lower()
                            mapped = VISDRONE_CLASS_MAP.get(raw_name)
                            if mapped is None:
                                continue

                            conf_val = float(conf_all[idx])
                            x1, y1, x2, y2 = [float(v) for v in xyxy_all[idx]]
                            if id_all is not None:
                                tid_key = str(int(id_all[idx]))
                            else:
                                untracked_seq += 1
                                tid_key = f"untracked-{untracked_seq}"

                            bc_x = ((x1 + x2) / 2.0) / width
                            bc_y = y2 / height
                            in_zone = (
                                point_in_polygon(bc_x, bc_y, user_polygon)
                                if has_user_zone
                                else False
                            )

                            total_detections += 1
                            class_detection_counts[mapped] += 1

                            acc = tracks.get(tid_key)
                            if acc is None:
                                acc = _TrackAccumulator(
                                    track_key=tid_key,
                                    first_sec=rel_sec,
                                    last_sec=rel_sec,
                                    first_frame_id=frame_id,
                                    last_frame_id=frame_id,
                                )
                                tracks[tid_key] = acc
                            acc.class_votes[mapped] += 1
                            acc.last_sec = rel_sec
                            acc.last_frame_id = frame_id
                            if not acc.frame_ids or acc.frame_ids[-1] != frame_id:
                                acc.frame_ids.append(frame_id)
                            acc.seen_secs.append(rel_sec)
                            acc.max_conf = max(acc.max_conf, conf_val)
                            if in_zone:
                                acc.entered_zone = True
                                acc.zone_seen_secs.append(rel_sec)

                            color = (
                                (0, 69, 255)
                                if in_zone
                                else ((46, 204, 113) if mapped == "person" else (255, 191, 0))
                            )
                            ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
                            cv2.rectangle(annotated, (ix1, iy1), (ix2, iy2), color, 2)
                            lbl = f"{mapped} #{tid_key} {int(conf_val * 100)}%"
                            cv2.putText(
                                annotated,
                                lbl,
                                (ix1, max(20, iy1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                color,
                                2,
                            )

                    cv2.putText(
                        annotated,
                        f"{frame_id} | {_fmt_rel_seconds(rel_sec)} | loc: {clean_location}",
                        (12, 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (245, 245, 245),
                        2,
                    )
                    writer.write(annotated)

                frame_idx += 1
        finally:
            writer.release()
    finally:
        cap.release()

    _transcode_h264_if_available(annotated_video_path)

    # Build per-track log (each track logged ONCE) + config-driven 0-100 security scores
    track_logs: list[dict[str, Any]] = []
    alerts: list[dict[str, Any]] = []
    unique_class_counts: Counter[str] = Counter()

    night_active = (
        _is_night_hhmm(clean_start_time, cfg.night_start_hour, cfg.night_end_hour)
        if clean_start_time is not None
        else False
    )

    for tid_key, acc in sorted(
        tracks.items(), key=lambda kv: (kv[1].first_sec, kv[0])
    ):
        obj_class = acc.class_votes.most_common(1)[0][0]
        unique_class_counts[obj_class] += 1
        dwell_sec = round(max(0.0, acc.last_sec - acc.first_sec), 2)

        # Repeat visit: left and returned after >= repeat_gap_seconds
        repeat_visit = False
        ts_list = acc.zone_seen_secs if (has_user_zone and acc.zone_seen_secs) else acc.seen_secs
        for i in range(1, len(ts_list)):
            if (ts_list[i] - ts_list[i - 1]) >= cfg.repeat_gap_seconds:
                repeat_visit = True
                break

        zone_pts = cfg.restricted_zone_points if (has_user_zone and acc.entered_zone) else 0
        night_pts = cfg.night_points if night_active else 0
        long_stay_pts = cfg.long_stay_points if dwell_sec >= cfg.long_stay_min_seconds else 0
        repeat_pts = cfg.repeat_visit_points if repeat_visit else 0
        total_score = zone_pts + night_pts + long_stay_pts + repeat_pts

        first_wall = (
            _add_hhmm(clean_start_time, acc.first_sec)
            if clean_start_time is not None
            else "unknown"
        )
        last_wall = (
            _add_hhmm(clean_start_time, acc.last_sec)
            if clean_start_time is not None
            else "unknown"
        )
        first_seen_str = (
            f"{first_wall} ({_fmt_rel_seconds(acc.first_sec)})"
            if clean_start_time is not None
            else f"unknown ({_fmt_rel_seconds(acc.first_sec)})"
        )
        last_seen_str = (
            f"{last_wall} ({_fmt_rel_seconds(acc.last_sec)})"
            if clean_start_time is not None
            else f"unknown ({_fmt_rel_seconds(acc.last_sec)})"
        )

        reasons: list[str] = []
        if zone_pts:
            reasons.append(f"Entered user-drawn restricted zone (+{zone_pts})")
        if night_pts:
            reasons.append(f"Nighttime window ({clean_start_time}, +{night_pts})")
        if long_stay_pts:
            reasons.append(
                f"Long stay ({dwell_sec:.1f}s >= {cfg.long_stay_min_seconds:.0f}s, +{long_stay_pts})"
            )
        if repeat_pts:
            reasons.append(f"Repeat visit after gap (+{repeat_pts})")

        track_entry = {
            "track_id": tid_key,
            "object_class": obj_class,
            "location": clean_location,
            "entered_restricted_zone": acc.entered_zone,
            "first_seen_time": first_seen_str,
            "last_seen_time": last_seen_str,
            "first_seen_seconds": round(acc.first_sec, 2),
            "last_seen_seconds": round(acc.last_sec, 2),
            "dwell_seconds": dwell_sec,
            "first_frame_id": acc.first_frame_id,
            "last_frame_id": acc.last_frame_id,
            "frame_count": len(acc.frame_ids),
            "max_confidence": round(acc.max_conf, 3),
            "score": total_score,
            "score_parts": {
                "restricted_zone": zone_pts,
                "night": night_pts,
                "long_stay": long_stay_pts,
                "repeat_visit": repeat_pts,
            },
            "reasons": reasons,
            "alert_triggered": total_score >= cfg.alert_threshold,
        }
        track_logs.append(track_entry)

        if total_score >= cfg.alert_threshold:
            alerts.append(
                {
                    "alert_id": f"ALT-{run_id}-T{tid_key}",
                    "track_id": tid_key,
                    "object_class": obj_class,
                    "location": clean_location,
                    "score": total_score,
                    "threshold": cfg.alert_threshold,
                    "score_parts": track_entry["score_parts"],
                    "first_seen_time": first_seen_str,
                    "last_seen_time": last_seen_str,
                    "first_frame_id": acc.first_frame_id,
                    "last_frame_id": acc.last_frame_id,
                    "reason": "; ".join(reasons),
                }
            )

    cls_summary = (
        ", ".join(f"{cnt} {cls}" for cls, cnt in unique_class_counts.most_common())
        or "0 tracked objects"
    )
    summary = (
        f"Processed {processed_frames} frames (~{effective_fps:.1f} FPS) from {src.name} "
        f"at location '{clean_location}' (start time: {clean_start_time or 'unknown'}): "
        f"tracked {len(track_logs)} unique object(s) ({cls_summary}), "
        f"{total_detections} total detections, and raised {len(alerts)} alert(s) "
        f"(threshold {cfg.alert_threshold}/100)."
    )

    return {
        "run_id": run_id,
        "video_name": src.name,
        "model": f"{cfg.model_repo} (best.pt, imgsz={cfg.imgsz}, conf={cfg.conf}, ByteTrack)",
        "location": clean_location,
        "start_time": clean_start_time or "unknown",
        "has_user_zone": has_user_zone,
        "user_polygon": user_polygon or [],
        "zone_warning": ZONE_MOVEMENT_WARNING,
        "counts": {
            "frames_processed": processed_frames,
            "total_detections": total_detections,
            "unique_tracks": len(track_logs),
            "unique_tracks_by_class": dict(unique_class_counts),
            "detections_by_class": dict(class_detection_counts),
            "alerts": len(alerts),
        },
        "tracks": track_logs,
        "alerts": alerts,
        "summary": summary,
        "annotated_video_path": str(annotated_video_path),
        "first_frame_path": str(first_frame_path) if first_frame_path.is_file() else None,
        "annotated_video_url": f"/api/upload-runs/{run_id}/annotated-video",
        "first_frame_url": f"/api/upload-runs/{run_id}/first-frame",
        "scoring_config": {
            "restricted_zone_points": cfg.restricted_zone_points,
            "night_points": cfg.night_points,
            "long_stay_points": cfg.long_stay_points,
            "repeat_visit_points": cfg.repeat_visit_points,
            "alert_threshold": cfg.alert_threshold,
            "long_stay_min_seconds": cfg.long_stay_min_seconds,
            "repeat_gap_seconds": cfg.repeat_gap_seconds,
        },
    }
