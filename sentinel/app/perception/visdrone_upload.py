"""Real-only uploaded drone video analysis using VisDrone YOLO11m + Tiling + ByteTrack + VLM.

Processes uploaded videos at ~5 FPS with ``dronefreak/visdrone-yolo11m``
(``imgsz=960``, ``person_conf=0.20``, ``vehicle_conf=0.25``) on overlapping tiles,
merges duplicate boxes via class-aware NMS, tracks objects with Ultralytics
BYTETracker, computes config-driven 0-100 security scores (zone=0, night=30,
long_stay=20, repeat_visit=10; alert >= 50), saves an annotated MP4 video,
and optionally describes tracked people/vehicles via the .env vision model.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import requests
import yaml
from dotenv import load_dotenv

from sentinel.app.config import PROJECT_ROOT
from sentinel.app.perception.context_log import (
    classify_track_movement,
    describe_track_crops_vlm,
    select_important_tracks_for_vlm,
)
from sentinel.app.perception.frame_search import index_video_frames_fts
from sentinel.app.perception.key_moment_vlm import (
    KeyMomentObservation,
    analyze_key_moment_4frames,
    compute_track_speed_px_s,
    evaluate_key_moment_alerts,
)
from sentinel.app.perception.upload_alerts import (
    compute_ecs,
    compute_sps,
    evaluate_upload_alerts,
    load_upload_alert_config,
)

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

CANONICAL_CLASS_IDS: dict[str, int] = {
    "person": 0,
    "bicycle": 1,
    "car": 2,
    "van": 3,
    "truck": 4,
    "bus": 5,
    "bike": 6,
}
ID_TO_CANONICAL: dict[int, str] = {v: k for k, v in CANONICAL_CLASS_IDS.items()}


@dataclass(frozen=True)
class UploadScoringConfig:
    """Authoritative upload detection and security-score policy from zones.yaml."""

    model_repo: str = "dronefreak/visdrone-yolo11m"
    model_path: str = "models/visdrone_yolo11m_best.pt"
    imgsz: int = 960
    conf: float = 0.25
    person_conf: float = 0.20
    vehicle_conf: float = 0.25
    tile_grid: int = 2
    tile_overlap: float = 0.20
    nms_iou_threshold: float = 0.50
    min_track_duration_seconds: float = 1.0
    broken_track_max_gap_seconds: float = 2.0
    broken_track_max_distance_px: float = 120.0
    target_fps: float = 5.0
    restricted_zone_points: int = 0
    night_points: int = 30
    long_stay_points: int = 20
    repeat_visit_points: int = 10
    alert_threshold: int = 50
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
        person_conf=float(section.get("person_conf", 0.20)),
        vehicle_conf=float(section.get("vehicle_conf", 0.25)),
        tile_grid=int(section.get("tile_grid", 2)),
        tile_overlap=float(section.get("tile_overlap", 0.20)),
        nms_iou_threshold=float(section.get("nms_iou_threshold", 0.50)),
        min_track_duration_seconds=float(section.get("min_track_duration_seconds", 1.0)),
        broken_track_max_gap_seconds=float(section.get("broken_track_max_gap_seconds", 2.0)),
        broken_track_max_distance_px=float(section.get("broken_track_max_distance_px", 120.0)),
        target_fps=float(section.get("target_fps", 5.0)),
        restricted_zone_points=int(section.get("restricted_zone_points", 0)),
        night_points=int(section.get("night_points", 30)),
        long_stay_points=int(section.get("long_stay_points", 20)),
        repeat_visit_points=int(section.get("repeat_visit_points", 10)),
        alert_threshold=int(section.get("alert_threshold", 50)),
        long_stay_min_seconds=float(section.get("long_stay_min_seconds", 5.0)),
        repeat_gap_seconds=float(section.get("repeat_gap_seconds", 2.0)),
        night_start_hour=int(section.get("night_start_hour", 22)),
        night_end_hour=int(section.get("night_end_hour", 6)),
    )


class _DetBatch:
    """Minimal NumPy detection container compatible with Ultralytics BYTETracker."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = xyxy.astype(np.float32) if len(xyxy) else np.zeros((0, 4), dtype=np.float32)
        self.conf = conf.astype(np.float32) if len(conf) else np.zeros((0,), dtype=np.float32)
        self.cls = cls.astype(np.float32) if len(cls) else np.zeros((0,), dtype=np.float32)
        if len(self.xyxy):
            w = self.xyxy[:, 2] - self.xyxy[:, 0]
            h = self.xyxy[:, 3] - self.xyxy[:, 1]
            cx = self.xyxy[:, 0] + w / 2.0
            cy = self.xyxy[:, 1] + h / 2.0
            self.xywh = np.stack([cx, cy, w, h], axis=1).astype(np.float32)
        else:
            self.xywh = np.zeros((0, 4), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask: Any) -> "_DetBatch":
        return _DetBatch(self.xyxy[mask], self.conf[mask], self.cls[mask])


def _compute_iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
    area_b = np.maximum(0.0, (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1]))
    union = np.maximum(1e-6, area_a + area_b - inter)
    return inter / union


def merge_duplicate_boxes(
    boxes_xyxy: list[list[float]],
    confs: list[float],
    cls_ids: list[int],
    iou_threshold: float = 0.45,
) -> _DetBatch:
    """Apply class-aware NMS to merge duplicate detections across overlapping tiles."""
    if not boxes_xyxy:
        return _DetBatch(
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    arr_boxes = np.array(boxes_xyxy, dtype=np.float32)
    arr_confs = np.array(confs, dtype=np.float32)
    arr_cls = np.array(cls_ids, dtype=np.int32)

    keep_indices: list[int] = []
    for cid in np.unique(arr_cls):
        cls_mask = np.where(arr_cls == cid)[0]
        order = cls_mask[np.argsort(-arr_confs[cls_mask])]
        while len(order) > 0:
            cur = int(order[0])
            keep_indices.append(cur)
            if len(order) == 1:
                break
            rest = order[1:]
            ious = _compute_iou(arr_boxes[cur], arr_boxes[rest])
            order = rest[ious <= iou_threshold]

    keep_indices.sort(key=lambda idx: -arr_confs[idx])
    return _DetBatch(
        arr_boxes[keep_indices],
        arr_confs[keep_indices],
        arr_cls[keep_indices],
    )


def _generate_tiles(
    width: int, height: int, grid: int = 2, overlap: float = 0.20
) -> list[tuple[int, int, int, int]]:
    """Return full frame + overlapping ``grid x grid`` tile regions ``(x1, y1, x2, y2)``."""
    regions: list[tuple[int, int, int, int]] = [(0, 0, width, height)]
    if grid <= 1:
        return regions
    tile_w = int(round(width / (grid - (grid - 1) * overlap)))
    tile_h = int(round(height / (grid - (grid - 1) * overlap)))
    stride_x = max(1, int(round(tile_w * (1.0 - overlap))))
    stride_y = max(1, int(round(tile_h * (1.0 - overlap))))
    for gy in range(grid):
        y1 = min(max(0, height - tile_h), gy * stride_y)
        y2 = min(height, y1 + tile_h)
        for gx in range(grid):
            x1 = min(max(0, width - tile_w), gx * stride_x)
            x2 = min(width, x1 + tile_w)
            regions.append((x1, y1, x2, y2))
    return regions


def detect_frame_tiled_with_stats(
    model: Any,
    frame: np.ndarray,
    cfg: UploadScoringConfig,
    *,
    use_tiling: bool = True,
) -> tuple[_DetBatch, int, int]:
    """Run VisDrone YOLO11m on overlapping tiles and return ``(merged_batch, before_nms, after_nms)``."""
    height, width = frame.shape[:2]
    regions = (
        _generate_tiles(width, height, grid=cfg.tile_grid, overlap=cfg.tile_overlap)
        if use_tiling
        else [(0, 0, width, height)]
    )
    min_conf = min(cfg.person_conf, cfg.vehicle_conf)

    raw_boxes: list[list[float]] = []
    raw_confs: list[float] = []
    raw_cls: list[int] = []

    for x1_off, y1_off, x2_off, y2_off in regions:
        crop = frame[y1_off:y2_off, x1_off:x2_off]
        res = model.predict(crop, imgsz=cfg.imgsz, conf=min_conf, verbose=False)
        boxes = res[0].boxes if res else None
        names = res[0].names if res else model.names
        if boxes is None or len(boxes) == 0:
            continue
        xyxy_all = boxes.xyxy.cpu().numpy()
        conf_all = boxes.conf.cpu().numpy()
        cls_all = boxes.cls.cpu().numpy()
        for i in range(len(xyxy_all)):
            raw_name = str(names.get(int(cls_all[i]), "")).lower()
            mapped = VISDRONE_CLASS_MAP.get(raw_name)
            if mapped is None:
                continue
            cval = float(conf_all[i])
            req_conf = cfg.person_conf if mapped == "person" else cfg.vehicle_conf
            if cval < req_conf:
                continue
            bx1, by1, bx2, by2 = [float(v) for v in xyxy_all[i]]
            raw_boxes.append([bx1 + x1_off, by1 + y1_off, bx2 + x1_off, by2 + y1_off])
            raw_confs.append(cval)
            raw_cls.append(CANONICAL_CLASS_IDS[mapped])

    merged = merge_duplicate_boxes(
        raw_boxes, raw_confs, raw_cls, iou_threshold=cfg.nms_iou_threshold
    )
    return merged, len(raw_boxes), len(merged)


def detect_frame_tiled(
    model: Any,
    frame: np.ndarray,
    cfg: UploadScoringConfig,
    *,
    use_tiling: bool = True,
) -> _DetBatch:
    """Run VisDrone YOLO11m on overlapping tiles (or full frame) and merge duplicates."""
    merged, _, _ = detect_frame_tiled_with_stats(model, frame, cfg, use_tiling=use_tiling)
    return merged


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


def describe_tracked_objects_vlm(
    full_frame: np.ndarray,
    tracked_items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Send full frame + crops of tracked people (first) and vehicles to the .env VLM.

    Asks strictly what each person or vehicle is visibly doing and how people
    relate to nearby vehicles, without guessing reasons or intent.
    """
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    key = (
        os.getenv("SENTINEL_VLM_API_KEY", "").strip()
        or os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("OPENAI_API_KEY", "").strip()
    )
    model = os.getenv("SENTINEL_VLM_MODEL", "gemini-3.5-flash-lite").strip()
    base_url = (
        os.getenv(
            "SENTINEL_VLM_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta/openai",
        )
        .strip()
        .rstrip("/")
    )
    if not tracked_items:
        index_video_frames_fts(
        resolved_video_id, run_id, frame_index, prelim_activity
    )

    return {
            "status": "skipped",
            "model": model,
            "people": [],
            "vehicles": [],
            "relations": [],
            "error": None,
        }
    if not key:
        index_video_frames_fts(
        resolved_video_id, run_id, frame_index, prelim_activity
    )

    return {
            "status": "no_key",
            "model": model,
            "people": [],
            "vehicles": [],
            "relations": [],
            "error": "SENTINEL_VLM_API_KEY is not set in .env.",
        }

    # Order PEOPLE first, then vehicles (capped at 8 crops to keep payload concise)
    people_items = [it for it in tracked_items if it["object_class"] == "person"][:5]
    vehicle_items = [it for it in tracked_items if it["object_class"] != "person"][:5]
    ordered = people_items + vehicle_items

    fh, fw = full_frame.shape[:2]
    ok_full, full_buf = cv2.imencode(".jpg", full_frame)
    if not ok_full:
        index_video_frames_fts(
        resolved_video_id, run_id, frame_index, prelim_activity
    )

    return {
            "status": "error",
            "model": model,
            "people": [],
            "vehicles": [],
            "relations": [],
            "error": "Failed to encode full frame.",
        }

    content_parts: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "You are analyzing an aerial drone security frame plus individual crops of tracked objects. "
                "Report ONLY what each tracked person or vehicle is visibly doing, and how people relate "
                "to nearby vehicles (e.g. standing next to car, walking toward van, or 'unclear'). "
                "Do NOT guess reasons, motives, or intent. Answer 'unclear' if unsure. "
                "Return ONLY JSON with keys: "
                '"people": [{"track_id": str, "visible_action": str}], '
                '"vehicles": [{"track_id": str, "object_class": str, "visible_action": str}], '
                '"relations": [str]. '
                "List people first."
            ),
        },
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{base64.b64encode(full_buf.tobytes()).decode('ascii')}"
            },
        },
    ]

    for item in ordered:
        x1, y1, x2, y2 = item["bbox"]
        pad = 12
        cx1 = max(0, int(x1) - pad)
        cy1 = max(0, int(y1) - pad)
        cx2 = min(fw, int(x2) + pad)
        cy2 = min(fh, int(y2) + pad)
        crop = full_frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            continue
        ok_c, c_buf = cv2.imencode(".jpg", crop)
        if not ok_c:
            continue
        content_parts.append(
            {
                "type": "text",
                "text": f"Crop for {item['object_class']} Track #{item['track_id']}:",
            }
        )
        content_parts.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{base64.b64encode(c_buf.tobytes()).decode('ascii')}"
                },
            }
        )

    try:
        resp = requests.post(
            f"{base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": content_parts}],
            },
            timeout=30,
        )
        resp.raise_for_status()
        parsed = json.loads(resp.json()["choices"][0]["message"]["content"])
        return {
            "status": "ok",
            "model": model,
            "people": parsed.get("people", []),
            "vehicles": parsed.get("vehicles", []),
            "relations": parsed.get("relations", []),
            "error": None,
        }
    except Exception as exc:
        logger.warning("VLM crop analysis failed: %s", exc)
        return {
            "status": "error",
            "model": model,
            "people": [],
            "vehicles": [],
            "relations": [],
            "error": str(exc),
        }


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
    positions: list[tuple[float, float, float]] = field(default_factory=list)
    compensated_positions: list[tuple[float, float, float]] = field(default_factory=list)
    confs: list[float] = field(default_factory=list)
    box_heights: list[float] = field(default_factory=list)
    crops: list[np.ndarray] = field(default_factory=list)
    nearby_map: dict[str, str] = field(default_factory=dict)
    best_frame_id: str = ""
    best_conf: float = -1.0
    best_frame_bgr: np.ndarray | None = None
    score_history: list[dict[str, Any]] = field(default_factory=list)
    last_movement_label: str = ""
    activity_change_frame_ids: set[str] = field(default_factory=set)
    max_conf: float = 0.0


def _estimate_camera_shift(
    prev_gray: np.ndarray | None,
    cur_gray: np.ndarray,
) -> tuple[float, float]:
    """Estimate global frame-to-frame camera translation (dx, dy) via sparse optical flow."""
    if prev_gray is None or prev_gray.shape != cur_gray.shape:
        return 0.0, 0.0
    try:
        pts_prev = cv2.goodFeaturesToTrack(
            prev_gray, maxCorners=120, qualityLevel=0.01, minDistance=20, blockSize=7
        )
        if pts_prev is None or len(pts_prev) < 8:
            return 0.0, 0.0
        pts_cur, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, cur_gray, pts_prev, None, winSize=(21, 21), maxLevel=3
        )
        if pts_cur is None or status is None:
            return 0.0, 0.0
        good_prev = pts_prev[status.ravel() == 1]
        good_cur = pts_cur[status.ravel() == 1]
        if len(good_prev) < 6:
            return 0.0, 0.0
        m, _ = cv2.estimateAffinePartial2D(
            good_prev, good_cur, method=cv2.RANSAC, ransacReprojThreshold=3.0
        )
        if m is not None:
            return float(m[0, 2]), float(m[1, 2])
        diffs = good_cur.reshape(-1, 2) - good_prev.reshape(-1, 2)
        return float(np.median(diffs[:, 0])), float(np.median(diffs[:, 1]))
    except Exception:
        return 0.0, 0.0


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


def merge_broken_tracks(
    tracks: dict[str, _TrackAccumulator],
    *,
    max_gap_seconds: float = 2.0,
    parked_max_gap_seconds: float = 15.0,
    max_distance_px: float = 120.0,
    output_dir: Path | None = None,
    run_id: str = "",
) -> tuple[dict[str, _TrackAccumulator], list[dict[str, Any]]]:
    """Merge broken track IDs when class matches, close position (camera-motion-compensated), and disjoint frames.

    Allows longer gaps (``parked_max_gap_seconds``) for stationary/parked vehicles.
    Saves side-by-side comparison images of merged IDs when ``output_dir`` is provided.
    """
    ordered = sorted(tracks.values(), key=lambda a: (a.first_sec, a.track_key))
    kept: list[_TrackAccumulator] = []
    merges: list[dict[str, Any]] = []
    merge_img_dir = (output_dir / "merged_tracks") if output_dir is not None else None

    def _track_speed(acc: _TrackAccumulator) -> float:
        pts = acc.compensated_positions or acc.positions
        if len(pts) < 2:
            return 0.0
        dt = max(1e-3, pts[-1][0] - pts[0][0])
        dist_sum = sum(
            float(np.hypot(pts[i][1] - pts[i - 1][1], pts[i][2] - pts[i - 1][2]))
            for i in range(1, len(pts))
        )
        return dist_sum / dt

    for cand in ordered:
        cand_cls = cand.class_votes.most_common(1)[0][0]
        cand_pts = cand.compensated_positions or cand.positions
        cand_start = (cand_pts[0][1], cand_pts[0][2]) if cand_pts else None
        cand_frames = set(cand.frame_ids)
        cand_speed = _track_speed(cand)
        target_acc: _TrackAccumulator | None = None
        best_dist = max_distance_px + 1.0
        best_gap = 0.0
        best_gap_limit = max_gap_seconds

        for old in kept:
            old_cls = old.class_votes.most_common(1)[0][0]
            if old_cls != cand_cls:
                continue
            old_speed = _track_speed(old)
            is_parked_vehicle = old_cls in {"car", "van", "truck", "bus"} and (
                old_speed < 15.0 or cand_speed < 15.0
            )
            gap_limit = parked_max_gap_seconds if is_parked_vehicle else max_gap_seconds
            gap = cand.first_sec - old.last_sec
            if not (0.0 < gap < gap_limit):
                continue
            if not set(old.frame_ids).isdisjoint(cand_frames):
                continue
            old_pts = old.compensated_positions or old.positions
            old_end = (old_pts[-1][1], old_pts[-1][2]) if old_pts else None
            if old_end is None or cand_start is None:
                continue
            dist = float(np.hypot(cand_start[0] - old_end[0], cand_start[1] - old_end[1]))
            if dist <= max_distance_px and dist < best_dist:
                best_dist = dist
                best_gap = gap
                best_gap_limit = gap_limit
                target_acc = old

        if target_acc is None:
            kept.append(cand)
            continue

        # Save side-by-side image of merged IDs before overwriting target_acc.best_frame_bgr
        merge_img_path_str = ""
        merge_img_url_str = ""
        if (
            merge_img_dir is not None
            and target_acc.best_frame_bgr is not None
            and cand.best_frame_bgr is not None
        ):
            try:
                merge_img_dir.mkdir(parents=True, exist_ok=True)
                img_l = target_acc.best_frame_bgr.copy()
                img_r = cand.best_frame_bgr.copy()
                lh, lw = img_l.shape[:2]
                rh, rw = img_r.shape[:2]
                th = max(lh, rh)
                if lh != th:
                    img_l = cv2.resize(img_l, (int(lw * th / lh), th))
                if rh != th:
                    img_r = cv2.resize(img_r, (int(rw * th / rh), th))
                cv2.putText(img_l, f"OLD #{target_acc.track_key} ({old_cls})", (14, th - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(img_r, f"NEW #{cand.track_key} -> #{target_acc.track_key}", (14, th - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                combined = np.hstack([img_l, img_r])
                fname = f"merge_{target_acc.track_key}_{cand.track_key}.jpg"
                mpath = merge_img_dir / fname
                cv2.imwrite(str(mpath), combined)
                merge_img_path_str = str(mpath)
                if run_id:
                    merge_img_url_str = f"/api/upload-runs/{run_id}/merged-track/{fname}"
            except Exception:
                pass

        target_acc.class_votes.update(cand.class_votes)
        target_acc.last_sec = max(target_acc.last_sec, cand.last_sec)
        target_acc.last_frame_id = cand.last_frame_id
        for fid in cand.frame_ids:
            if not target_acc.frame_ids or target_acc.frame_ids[-1] != fid:
                target_acc.frame_ids.append(fid)
        target_acc.seen_secs.extend(cand.seen_secs)
        target_acc.positions.extend(cand.positions)
        target_acc.compensated_positions.extend(cand.compensated_positions)
        target_acc.activity_change_frame_ids.update(cand.activity_change_frame_ids)
        target_acc.confs.extend(cand.confs)
        target_acc.box_heights.extend(cand.box_heights)
        target_acc.nearby_map.update(cand.nearby_map)
        target_acc.max_conf = max(target_acc.max_conf, cand.max_conf)
        if cand.best_conf > target_acc.best_conf and cand.best_frame_bgr is not None:
            target_acc.best_conf = cand.best_conf
            target_acc.best_frame_id = cand.best_frame_id
            target_acc.best_frame_bgr = cand.best_frame_bgr
        for c_img in cand.crops:
            if len(target_acc.crops) < 4:
                target_acc.crops.append(c_img)

        merges.append(
            {
                "from_track_id": cand.track_key,
                "to_track_id": target_acc.track_key,
                "object_class": cand_cls,
                "gap_seconds": round(best_gap, 3),
                "gap_limit_seconds": round(best_gap_limit, 1),
                "distance_px": round(best_dist, 1),
                "image_path": merge_img_path_str,
                "image_url": merge_img_url_str,
                "reason": f"Same class, gap < {best_gap_limit:.0f}s, close compensated position, disjoint frames",
            }
        )

    return {a.track_key: a for a in kept}, merges


def _deduplicate_key_moment_alerts(
    video_id: str,
    raw_alerts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep one alert per (video_id, rule, object/group), extending frames and reasons."""
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for al in raw_alerts:
        obj_key = ",".join(sorted(str(t) for t in al.get("track_ids", [])))
        key = (video_id, str(al.get("rule", "")), obj_key)
        if key not in grouped:
            item = dict(al)
            item["video_id"] = video_id
            item["frames"] = list(dict.fromkeys(al.get("frames", [])))
            grouped[key] = item
        else:
            existing = grouped[key]
            existing["frames"] = list(
                dict.fromkeys(existing.get("frames", []) + al.get("frames", []))
            )
            if al.get("needs_review"):
                existing["needs_review"] = True
                existing["status"] = "needs review"
    return list(grouped.values())


_VISDRONE_MODEL_CACHE: dict[str, Any] = {}


def _get_visdrone_model(model_file: Path) -> Any:
    """Load and cache the VisDrone YOLO model by resolved path."""
    key = str(model_file.resolve())
    if key not in _VISDRONE_MODEL_CACHE:
        from ultralytics import YOLO

        _VISDRONE_MODEL_CACHE[key] = YOLO(str(model_file))
    return _VISDRONE_MODEL_CACHE[key]


class VideoStreamProcessor:
    """Shared frame-by-frame processor for both uploaded video and live camera streams."""

    def __init__(
        self,
        *,
        run_id: str,
        video_id: str,
        video_name: str,
        location: str | None = None,
        start_time_hhmm: str | None = None,
        altitude: str | None = None,
        effective_fps: float = 5.0,
        width: int = 640,
        height: int = 480,
        output_dir: Path | None = None,
        config: UploadScoringConfig | None = None,
        use_tiling: bool = True,
        tracker_type: str = "botsort",
        compensate_camera_motion: bool = True,
        source_mode: str = "upload",
    ) -> None:
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.trackers.byte_tracker import BYTETracker

        self.run_id = run_id
        self.resolved_video_id = video_id
        self.video_name = video_name
        self.cfg = config or load_upload_scoring_config()
        self.alert_cfg_v2 = load_upload_alert_config()
        self.clean_location = location.strip() if location and location.strip() else "unknown"
        self.clean_start_time = _validate_hhmm(start_time_hhmm)
        self.clean_altitude = altitude.strip() if altitude and altitude.strip() else "unknown"
        supplied_tel_cnt = sum(
            1
            for val in (
                self.clean_start_time,
                location.strip() if location else "",
                altitude.strip() if altitude else "",
            )
            if val
        )
        self.tel_share_v2 = supplied_tel_cnt / 3.0
        self.effective_fps = max(0.5, float(effective_fps))
        self.width = int(width)
        self.height = int(height)
        self.use_tiling = bool(use_tiling)
        self.tracker_type = tracker_type
        self.compensate_camera_motion = bool(compensate_camera_motion)
        self.source_mode = source_mode

        model_file = Path(self.cfg.model_path)
        if not model_file.is_absolute():
            model_file = PROJECT_ROOT / model_file
        if not model_file.is_file():
            raise FileNotFoundError(f"VisDrone model weights not found: {model_file}")
        self.model = _get_visdrone_model(model_file)
        self.model_classes = dict(self.model.names)

        self.out_root = output_dir or (PROJECT_ROOT / "data" / "videos" / "annotated" / run_id)
        self.out_root.mkdir(parents=True, exist_ok=True)
        self.annotated_video_path = self.out_root / f"{run_id}_annotated.mp4"

        tracker_args = SimpleNamespace(
            track_high_thresh=0.25,
            track_low_thresh=0.10,
            new_track_thresh=0.25,
            track_buffer=max(10, int(round(self.effective_fps * 3))),
            match_thresh=0.80,
            fuse_score=True,
            frame_rate=max(1, int(round(self.effective_fps))),
            gmc_method="sparseOptFlow",
            proximity_thresh=0.5,
            appearance_thresh=0.25,
            with_reid=False,
        )
        self.tracker = (
            BOTSORT(tracker_args)
            if tracker_type.lower() == "botsort"
            else BYTETracker(tracker_args)
        )

        self.tracks: dict[str, _TrackAccumulator] = {}
        self.class_detection_counts: Counter[str] = Counter()
        self.total_detections = 0
        self.boxes_before_nms = 0
        self.boxes_after_nms = 0
        self.processed_frames = 0
        self.best_vlm_frame: np.ndarray | None = None
        self.best_vlm_items: list[dict[str, Any]] = []
        self.annotated_history: list[dict[str, Any]] = []
        self.peak_history_idx = 0
        self.peak_obj_count = 0
        self.prev_gray: np.ndarray | None = None
        self.cam_dx_total = 0.0
        self.cam_dy_total = 0.0
        self.vlm_overrides: dict[str, dict[str, Any]] = {}
        self.live_gemini_calls = 0
        self.live_gemini_cache_hits = 0

    def _build_activity_records(
        self,
        tracks_map: dict[str, _TrackAccumulator],
        *,
        save_snapshots: bool,
    ) -> list[dict[str, Any]]:
        snap_dir = self.out_root / "snapshots"
        if save_snapshots:
            snap_dir.mkdir(parents=True, exist_ok=True)
        records: list[dict[str, Any]] = []
        for tid_key, acc in sorted(tracks_map.items(), key=lambda kv: (kv[1].first_sec, kv[0])):
            obj_type = acc.class_votes.most_common(1)[0][0]
            duration_s = round(max(0.0, acc.last_sec - acc.first_sec), 2)
            visits = 1 + sum(
                1
                for i in range(1, len(acc.seen_secs))
                if (acc.seen_secs[i] - acc.seen_secs[i - 1]) >= self.cfg.repeat_gap_seconds
            )
            mov_positions = (
                acc.compensated_positions
                if (self.compensate_camera_motion and acc.compensated_positions)
                else acc.positions
            )
            speed_px_s, movement_lbl, is_wandering = classify_track_movement(mov_positions)
            mean_conf = round(sum(acc.confs) / len(acc.confs), 3) if acc.confs else 0.0
            max_h = max(acc.box_heights) if acc.box_heights else 0.0
            mean_h = round(sum(acc.box_heights) / len(acc.box_heights), 1) if acc.box_heights else 0.0
            total_votes = max(1, sum(acc.class_votes.values()))
            maj_share = round(acc.class_votes.most_common(1)[0][1] / total_votes, 3)
            mean_cx = sum(p[1] for p in acc.positions) / len(acc.positions) if acc.positions else 0.0
            mean_cy = sum(p[2] for p in acc.positions) / len(acc.positions) if acc.positions else 0.0

            snap_path = snap_dir / f"track_{tid_key}.jpg"
            if save_snapshots and acc.best_frame_bgr is not None:
                cv2.imwrite(str(snap_path), acc.best_frame_bgr)

            ov = self.vlm_overrides.get(tid_key, {})
            vlm_act = ov.get("activity", "unclear")
            act_str = (
                f"{movement_lbl} ({vlm_act})"
                if vlm_act and vlm_act != "unclear"
                else movement_lbl
            )
            records.append(
                {
                    "video_id": self.resolved_video_id,
                    "track_id": tid_key,
                    "type": obj_type,
                    "colour": ov.get("colour", "unclear"),
                    "activity": act_str,
                    "movement": movement_lbl,
                    "is_wandering": is_wandering,
                    "speed_px_s": speed_px_s,
                    "description": ov.get("description", "unclear"),
                    "first_seen": _fmt_rel_seconds(acc.first_sec),
                    "last_seen": _fmt_rel_seconds(acc.last_sec),
                    "first_seen_seconds": round(acc.first_sec, 2),
                    "last_seen_seconds": round(acc.last_sec, 2),
                    "duration": duration_s,
                    "visits": visits,
                    "nearby": sorted(acc.nearby_map.values()),
                    "nearby_track_ids": sorted(acc.nearby_map.keys()),
                    "mean_center": [round(mean_cx, 1), round(mean_cy, 1)],
                    "location": self.clean_location,
                    "altitude": self.clean_altitude,
                    "start_time": self.clean_start_time or "unknown",
                    "mean_confidence": mean_conf,
                    "majority_class_share": maj_share,
                    "mean_box_height": mean_h,
                    "max_box_height": round(max_h, 1),
                    "frame_count": len(acc.frame_ids),
                    "frame_ids": list(acc.frame_ids),
                    "score_history": acc.score_history,
                    "vlm_activity": vlm_act,
                    "best_frame": acc.best_frame_id,
                    "best_frame_path": str(snap_path) if snap_path.is_file() else None,
                    "best_frame_url": f"/api/upload-runs/{self.run_id}/track-snapshot/{tid_key}"
                    if snap_path.is_file()
                    else None,
                    "vlm_status": ov.get("vlm_status", "skipped"),
                }
            )
        return records

    def apply_vlm_result(self, track_id: str, vlm_out: dict[str, Any]) -> None:
        self.vlm_overrides[str(track_id)] = vlm_out
        if vlm_out.get("api_called"):
            self.live_gemini_calls += 1
        if vlm_out.get("cache_hit"):
            self.live_gemini_cache_hits += 1

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        rel_sec: float,
        *,
        evaluate_live: bool = False,
    ) -> dict[str, Any]:
        """Process one (frame, timestamp) through detection, tracking, camera motion, and scoring."""
        fh, fw = frame_bgr.shape[:2]
        if fw != self.width or fh != self.height:
            self.width, self.height = fw, fh

        self.processed_frames += 1
        frame_id = f"F{self.processed_frames:04d}"

        if self.compensate_camera_motion:
            cur_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            dx_cam, dy_cam = _estimate_camera_shift(self.prev_gray, cur_gray)
            self.cam_dx_total += dx_cam
            self.cam_dy_total += dy_cam
            self.prev_gray = cur_gray

        det_batch, raw_cnt, nms_cnt = detect_frame_tiled_with_stats(
            self.model, frame_bgr, self.cfg, use_tiling=self.use_tiling
        )
        self.boxes_before_nms += raw_cnt
        self.boxes_after_nms += nms_cnt
        tracked_rows = self.tracker.update(det_batch, frame_bgr)
        annotated = frame_bgr.copy()
        frame_items: list[dict[str, Any]] = []
        live_dets: list[dict[str, Any]] = []

        for row in tracked_rows:
            x1, y1, x2, y2, tid_f, score_f, cls_f = [float(v) for v in row[:7]]
            mapped = ID_TO_CANONICAL.get(int(cls_f))
            if mapped is None:
                continue
            tid_key = str(int(tid_f))
            conf_val = float(score_f)

            self.total_detections += 1
            self.class_detection_counts[mapped] += 1

            acc = self.tracks.get(tid_key)
            if acc is None:
                acc = _TrackAccumulator(
                    track_key=tid_key,
                    first_sec=rel_sec,
                    last_sec=rel_sec,
                    first_frame_id=frame_id,
                    last_frame_id=frame_id,
                )
                self.tracks[tid_key] = acc
            acc.class_votes[mapped] += 1
            acc.last_sec = rel_sec
            acc.last_frame_id = frame_id
            if not acc.frame_ids or acc.frame_ids[-1] != frame_id:
                acc.frame_ids.append(frame_id)
            acc.seen_secs.append(rel_sec)
            cx_raw, cy_raw = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            acc.positions.append((rel_sec, cx_raw, cy_raw))
            acc.compensated_positions.append(
                (rel_sec, cx_raw - self.cam_dx_total, cy_raw - self.cam_dy_total)
            )
            acc.confs.append(conf_val)
            acc.box_heights.append(max(0.0, y2 - y1))
            acc.max_conf = max(acc.max_conf, conf_val)

            cur_dur = max(0.0, acc.last_sec - acc.first_sec)
            _, cur_mov, cur_wand = classify_track_movement(
                acc.compensated_positions if self.compensate_camera_motion else acc.positions
            )
            if acc.last_movement_label and cur_mov != acc.last_movement_label:
                acc.activity_change_frame_ids.add(frame_id)
            acc.last_movement_label = cur_mov

            f_sps, _ = compute_sps(
                duration_s=cur_dur,
                location=self.clean_location,
                time_hhmm=self.clean_start_time,
                visits=1,
                is_running_or_wandering=(cur_mov in {"running", "wandering"} or cur_wand),
                cfg=self.alert_cfg_v2,
            )
            maj_cnt = acc.class_votes.most_common(1)[0][1]
            f_ecs, _ = compute_ecs(
                mean_conf=sum(acc.confs) / len(acc.confs),
                majority_class_share=maj_cnt / max(1, sum(acc.class_votes.values())),
                telemetry_share=self.tel_share_v2,
                mean_box_height_px=sum(acc.box_heights) / len(acc.box_heights),
                cfg=self.alert_cfg_v2,
            )
            acc.score_history.append(
                {"frame_id": frame_id, "time": _fmt_rel_seconds(rel_sec), "sps": f_sps, "ecs": f_ecs}
            )

            if len(acc.crops) < 4:
                pad = 10
                cx1 = max(0, int(x1) - pad)
                cy1 = max(0, int(y1) - pad)
                cx2 = min(self.width, int(x2) + pad)
                cy2 = min(self.height, int(y2) + pad)
                crop_bgr = frame_bgr[cy1:cy2, cx1:cx2]
                if crop_bgr.size > 0:
                    acc.crops.append(crop_bgr.copy())

            bbox_r = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
            frame_items.append(
                {
                    "track_id": tid_key,
                    "object_class": mapped,
                    "bbox": bbox_r,
                    "confidence": round(conf_val, 3),
                }
            )
            live_dets.append(
                {
                    "track_id": tid_key,
                    "class_name": mapped,
                    "confidence": round(conf_val, 3),
                    "bbox": bbox_r,
                    "movement": cur_mov,
                    "duration": round(cur_dur, 2),
                    "sps": f_sps,
                    "ecs": f_ecs,
                }
            )

            color = (46, 204, 113) if mapped == "person" else (255, 191, 0)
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

        for i, it_a in enumerate(frame_items):
            tid_a = it_a["track_id"]
            ax1, ay1, ax2, ay2 = it_a["bbox"]
            acx, acy = (ax1 + ax2) / 2.0, (ay1 + ay2) / 2.0
            acc_a = self.tracks[tid_a]
            cur_conf = acc_a.confs[-1] if acc_a.confs else 0.0
            if cur_conf > acc_a.best_conf:
                acc_a.best_conf = cur_conf
                acc_a.best_frame_id = frame_id
                acc_a.best_frame_bgr = annotated.copy()
            for j, it_b in enumerate(frame_items):
                if i == j:
                    continue
                bx1, by1, bx2, by2 = it_b["bbox"]
                bcx, bcy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
                if float(np.hypot(acx - bcx, acy - bcy)) <= 180.0:
                    acc_a.nearby_map[it_b["track_id"]] = f"{it_b['object_class']} #{it_b['track_id']}"

        if len(frame_items) > len(self.best_vlm_items):
            self.best_vlm_items = frame_items
            self.best_vlm_frame = frame_bgr.copy()

        cv2.putText(
            annotated,
            f"{frame_id} | {_fmt_rel_seconds(rel_sec)} | loc: {self.clean_location}",
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (245, 245, 245),
            2,
        )
        frame_time_lbl = (
            _add_hhmm(self.clean_start_time, rel_sec)
            if self.clean_start_time is not None
            else _fmt_rel_seconds(rel_sec)
        )
        self.annotated_history.append(
            {
                "frame_id": frame_id,
                "time": frame_time_lbl,
                "time_seconds": round(rel_sec, 2),
                "annotated_bgr": annotated.copy(),
                "obj_count": len(frame_items),
                "items": frame_items,
            }
        )
        if len(frame_items) > self.peak_obj_count:
            self.peak_obj_count = len(frame_items)
            self.peak_history_idx = len(self.annotated_history) - 1

        out: dict[str, Any] = {
            "frame_id": frame_id,
            "time": frame_time_lbl,
            "time_seconds": round(rel_sec, 2),
            "annotated_bgr": annotated,
            "detections": live_dets,
            "frame_items": frame_items,
        }
        if evaluate_live:
            live_tracks = self._build_activity_records(self.tracks, save_snapshots=False)
            live_eval = evaluate_upload_alerts(
                self.resolved_video_id, live_tracks, cfg=self.alert_cfg_v2
            )
            out["activity_log"] = live_tracks
            out["alerts"] = live_eval["alerts"]
            out["decision_report"] = live_eval["decision_report"]
        return out

    def finalize(self, *, run_vlm: bool = True) -> dict[str, Any]:
        """Finalize tracks, run VLM (if enabled), evaluate Rules A-E, save important frames, and index FTS5."""
        tracks_before_merge = len(self.tracks)
        tracks, track_merges = merge_broken_tracks(
            self.tracks,
            max_gap_seconds=self.cfg.broken_track_max_gap_seconds,
            parked_max_gap_seconds=15.0,
            max_distance_px=self.cfg.broken_track_max_distance_px,
            output_dir=self.out_root,
            run_id=self.run_id,
        )
        tracks_after_merge = len(tracks)

        tracks = {
            tid: acc
            for tid, acc in tracks.items()
            if (acc.last_sec - acc.first_sec) >= self.cfg.min_track_duration_seconds
        }
        tracks_after_min_duration = len(tracks)

        vlm_analysis = (
            describe_tracked_objects_vlm(self.best_vlm_frame, self.best_vlm_items)
            if (run_vlm and self.best_vlm_frame is not None and self.best_vlm_items)
            else {
                "status": "skipped",
                "model": os.getenv("SENTINEL_VLM_MODEL", "gemini-3.5-flash-lite"),
                "people": [],
                "vehicles": [],
                "relations": [],
                "error": None,
            }
        )

        key_frames_4: list[dict[str, Any]] = []
        if self.annotated_history and self.peak_obj_count > 0:
            start_i = max(0, min(len(self.annotated_history) - 4, self.peak_history_idx - 1))
            key_frames_4 = self.annotated_history[start_i : start_i + 4]

        key_moment_vlm = (
            analyze_key_moment_4frames(key_frames_4)
            if (run_vlm and key_frames_4)
            else {
                "status": "skipped",
                "model": os.getenv("SENTINEL_VLM_MODEL", "gemini-3.5-flash-lite"),
                "frames": [kf["frame_id"] for kf in key_frames_4],
                "observations": [],
                "log_sentences": [],
                "error": None,
            }
        )

        track_logs: list[dict[str, Any]] = []
        legacy_alerts: list[dict[str, Any]] = []
        unique_class_counts: Counter[str] = Counter()
        night_active = (
            _is_night_hhmm(self.clean_start_time, self.cfg.night_start_hour, self.cfg.night_end_hour)
            if self.clean_start_time is not None
            else False
        )

        for tid_key, acc in sorted(tracks.items(), key=lambda kv: (kv[1].first_sec, kv[0])):
            obj_class = acc.class_votes.most_common(1)[0][0]
            unique_class_counts[obj_class] += 1
            dwell_sec = round(max(0.0, acc.last_sec - acc.first_sec), 2)
            repeat_visit = any(
                (acc.seen_secs[i] - acc.seen_secs[i - 1]) >= self.cfg.repeat_gap_seconds
                for i in range(1, len(acc.seen_secs))
            )
            zone_pts = 0
            night_pts = self.cfg.night_points if night_active else 0
            long_stay_pts = self.cfg.long_stay_points if dwell_sec >= self.cfg.long_stay_min_seconds else 0
            repeat_pts = self.cfg.repeat_visit_points if repeat_visit else 0
            total_score = min(100, zone_pts + night_pts + long_stay_pts + repeat_pts)
            reasons: list[str] = []
            if night_pts:
                reasons.append(f"night activity ({self.clean_start_time}) (+{night_pts})")
            if long_stay_pts:
                reasons.append(f"long stay {dwell_sec:.1f}s >= {self.cfg.long_stay_min_seconds:.0f}s (+{long_stay_pts})")
            if repeat_pts:
                reasons.append(f"repeat visit (+{repeat_pts})")
            if not reasons:
                reasons.append("routine track")

            first_seen_str = _add_hhmm(self.clean_start_time, acc.first_sec) if self.clean_start_time else _fmt_rel_seconds(acc.first_sec)
            last_seen_str = _add_hhmm(self.clean_start_time, acc.last_sec) if self.clean_start_time else _fmt_rel_seconds(acc.last_sec)
            track_entry = {
                "video_id": self.resolved_video_id,
                "track_id": tid_key,
                "object_class": obj_class,
                "location": self.clean_location,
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
                "alert_triggered": total_score >= self.cfg.alert_threshold,
            }
            track_logs.append(track_entry)
            if total_score >= self.cfg.alert_threshold:
                legacy_alerts.append(
                    {
                        "alert_id": f"ALT-{self.run_id}-T{tid_key}",
                        "track_id": tid_key,
                        "object_class": obj_class,
                        "location": self.clean_location,
                        "score": total_score,
                        "threshold": self.cfg.alert_threshold,
                        "score_parts": track_entry["score_parts"],
                        "first_seen_time": first_seen_str,
                        "last_seen_time": last_seen_str,
                        "first_frame_id": acc.first_frame_id,
                        "last_frame_id": acc.last_frame_id,
                        "reason": "; ".join(reasons),
                    }
                )

        prelim_activity = self._build_activity_records(tracks, save_snapshots=True)

        gemini_calls = self.live_gemini_calls
        gemini_cache_hits = self.live_gemini_cache_hits
        if run_vlm and prelim_activity:
            selected_ids = set(select_important_tracks_for_vlm(prelim_activity, max_tracks=20))
            for rec in prelim_activity:
                if rec["track_id"] not in selected_ids or rec["track_id"] in self.vlm_overrides:
                    continue
                acc = tracks[rec["track_id"]]
                vlm_out = describe_track_crops_vlm(
                    rec["track_id"],
                    rec["type"],
                    acc.crops,
                    video_id=self.resolved_video_id,
                    movement_activity=rec["movement"],
                )
                if vlm_out.get("api_called"):
                    gemini_calls += 1
                if vlm_out.get("cache_hit"):
                    gemini_cache_hits += 1
                rec["colour"] = vlm_out["colour"]
                rec["description"] = vlm_out["description"]
                rec["vlm_status"] = vlm_out["vlm_status"]
                rec["vlm_activity"] = vlm_out["activity"]
                if vlm_out["activity"] != "unclear":
                    rec["activity"] = f"{rec['movement']} ({vlm_out['activity']})"
                if "429" in vlm_out.get("description", "") or vlm_out["vlm_status"] == "rate_limited":
                    break

        if vlm_analysis.get("status") in {"ok", "error"}:
            gemini_calls += 1
        if key_moment_vlm.get("status") in {"ok", "rejected"}:
            gemini_calls += 1

        act_by_tid = {str(r["track_id"]): r for r in prelim_activity}
        eval_v2 = evaluate_upload_alerts(self.resolved_video_id, prelim_activity, cfg=self.alert_cfg_v2)
        alerts = eval_v2["alerts"]
        weak_evidence_logs = eval_v2["weak_evidence_logs"]
        decision_report = eval_v2["decision_report"]
        for a in alerts:
            tid0 = str((a.get("track_ids") or [""])[0])
            rec0 = act_by_tid.get(tid0)
            a["snapshot_url"] = a.get("best_snapshot")
            a["time_seconds"] = 0.0
            if rec0:
                try:
                    mm, ss = str(rec0["first_seen"]).split(":")
                    a["time_seconds"] = round(int(mm) * 60 + float(ss), 2)
                except Exception:
                    a["time_seconds"] = 0.0

        fidx_dir = self.out_root / "frame_index"
        fidx_dir.mkdir(parents=True, exist_ok=True)
        first_appearance_fids: dict[str, list[str]] = {}
        exit_fids: dict[str, list[str]] = {}
        activity_change_fids: dict[str, list[str]] = {}
        for tid_k, acc in tracks.items():
            if acc.first_frame_id:
                first_appearance_fids.setdefault(acc.first_frame_id, []).append(tid_k)
            if acc.last_frame_id:
                exit_fids.setdefault(acc.last_frame_id, []).append(tid_k)
            for cfid in acc.activity_change_frame_ids:
                activity_change_fids.setdefault(cfid, []).append(tid_k)
        best_frame_ids = {r["best_frame"]: r["track_id"] for r in prelim_activity if r.get("best_frame")}
        rule_passed_fids: set[str] = set()
        for al in alerts:
            for afid in al.get("frame_ids") or []:
                rule_passed_fids.add(str(afid))
        km_frame_ids = set(key_moment_vlm.get("frames", []))

        frame_index: list[dict[str, Any]] = []
        last_img_saved_sec = -999.0
        images_saved_count = 0
        reason_counts: Counter[str] = Counter()
        for pos, hitem in enumerate(self.annotated_history):
            fid = hitem["frame_id"]
            tsec = float(hitem["time_seconds"])
            objs = []
            for it in hitem["items"]:
                rec = act_by_tid.get(str(it["track_id"]))
                objs.append(
                    {
                        "track_id": str(it["track_id"]),
                        "type": it["object_class"],
                        "colour": rec["colour"] if rec else "unclear",
                        "activity": rec["activity"] if rec else "unknown",
                        "duration": rec["duration"] if rec else 0.0,
                        "description": rec["description"] if rec else "unclear",
                        "bbox": it.get("bbox"),
                        "confidence": it.get("confidence"),
                    }
                )
            reasons_saved: list[str] = []
            if pos == 0 or (tsec - last_img_saved_sec) >= 2.0:
                reasons_saved.append("2s periodic interval")
            if fid in first_appearance_fids:
                reasons_saved.append(f"First appearance (#{', #'.join(first_appearance_fids[fid][:3])})")
            if fid in best_frame_ids:
                reasons_saved.append(f"Clearest view (Track #{best_frame_ids[fid]})")
            if fid in activity_change_fids:
                reasons_saved.append(f"Activity change (#{', #'.join(activity_change_fids[fid][:3])})")
            if fid in rule_passed_fids:
                reasons_saved.append("Rule passed")
            if fid in exit_fids:
                reasons_saved.append(f"Exit (#{', #'.join(exit_fids[fid][:3])})")
            if pos == self.peak_history_idx and hitem["obj_count"] > 0:
                reasons_saved.append("Peak object count")
            if fid in km_frame_ids:
                reasons_saved.append("Key-moment sequence")

            should_save_image = bool(reasons_saved)
            if should_save_image:
                thumb_p = fidx_dir / f"{fid}.jpg"
                cv2.imwrite(str(thumb_p), hitem["annotated_bgr"])
                last_img_saved_sec = tsec
                images_saved_count += 1
                for r_lbl in reasons_saved:
                    reason_counts[r_lbl.split(" (")[0]] += 1
                thumb_path_str = str(thumb_p)
                thumb_url_str = f"/api/upload-runs/{self.run_id}/frame-thumb/{fid}"
            else:
                reasons_saved.append("Sampled frame detections")
                thumb_path_str = ""
                thumb_url_str = ""

            frame_index.append(
                {
                    "video_id": self.resolved_video_id,
                    "frame_id": fid,
                    "time": hitem["time"],
                    "time_seconds": tsec,
                    "frame_width": self.width,
                    "frame_height": self.height,
                    "objects": objs,
                    "object_count": len(objs),
                    "why_saved": "; ".join(reasons_saved),
                    "image_saved": should_save_image,
                    "important": should_save_image,
                    "thumbnail_path": thumb_path_str,
                    "thumbnail_url": thumb_url_str,
                }
            )

        index_video_frames_fts(
            self.resolved_video_id, self.run_id, frame_index, prelim_activity, alerts=alerts
        )

        max_vis = {"person": 0, "car": 0, "bike": 0, "truck": 0}
        for hitem in self.annotated_history:
            fc: Counter[str] = Counter()
            for it in hitem.get("items") or []:
                oc = str(it.get("object_class", "")).lower()
                if oc == "person":
                    fc["person"] += 1
                elif oc in {"car", "van"}:
                    fc["car"] += 1
                elif oc in {"bike", "bicycle"}:
                    fc["bike"] += 1
                elif oc in {"truck", "bus"}:
                    fc["truck"] += 1
            for k in max_vis:
                if fc[k] > max_vis[k]:
                    max_vis[k] = fc[k]

        class_counts = {
            "person": {
                "most_visible_at_once": max_vis["person"],
                "estimated_unique": unique_class_counts.get("person", 0),
            },
            "car": {
                "most_visible_at_once": max_vis["car"],
                "estimated_unique": unique_class_counts.get("car", 0) + unique_class_counts.get("van", 0),
            },
            "bike": {
                "most_visible_at_once": max_vis["bike"],
                "estimated_unique": unique_class_counts.get("bike", 0) + unique_class_counts.get("bicycle", 0),
            },
            "truck": {
                "most_visible_at_once": max_vis["truck"],
                "estimated_unique": unique_class_counts.get("truck", 0) + unique_class_counts.get("bus", 0),
            },
        }

        cls_summary = (
            ", ".join(f"{cnt} {cls}" for cls, cnt in unique_class_counts.most_common())
            or "0 tracked objects"
        )
        summary = (
            f"Processed {self.processed_frames} frames (~{self.effective_fps:.1f} FPS) from {self.video_name} "
            f"at location '{self.clean_location}' (start time: {self.clean_start_time or 'unknown'}): "
            f"tracked {len(track_logs)} unique object(s) ({cls_summary}), "
            f"{self.total_detections} total detections, and raised {len(alerts)} alert(s)."
        )

        return {
            "run_id": self.run_id,
            "video_id": self.resolved_video_id,
            "video_name": self.video_name,
            "source_mode": self.source_mode,
            "model": f"{self.cfg.model_repo} (best.pt, imgsz={self.cfg.imgsz}, person_conf={self.cfg.person_conf}, vehicle_conf={self.cfg.vehicle_conf}, {'2x2 tiled' if self.use_tiling else 'full-frame'} + {'BoT-SORT+GMC' if self.tracker_type.lower() == 'botsort' else 'ByteTrack'})",
            "model_classes": self.model_classes,
            "location": self.clean_location,
            "start_time": self.clean_start_time or "unknown",
            "altitude": self.clean_altitude,
            "counts": {
                "frames_processed": self.processed_frames,
                "frame_images_saved": images_saved_count,
                "frame_save_reasons": dict(reason_counts),
                "total_detections": self.total_detections,
                "boxes_before_nms": self.boxes_before_nms,
                "boxes_after_nms": self.boxes_after_nms,
                "tracks_before_merge": tracks_before_merge,
                "tracks_after_merge": tracks_after_merge,
                "tracks_after_min_duration": tracks_after_min_duration,
                "unique_tracks": len(track_logs),
                "unique_tracks_by_class": dict(unique_class_counts),
                "class_counts": class_counts,
                "detections_by_class": dict(self.class_detection_counts),
                "alerts": len(alerts),
                "gemini_calls": gemini_calls,
                "gemini_cache_hits": gemini_cache_hits,
            },
            "track_merges": track_merges,
            "activity_log": prelim_activity,
            "frame_index": frame_index,
            "tracks": track_logs,
            "alerts": alerts,
            "weak_evidence_logs": weak_evidence_logs,
            "decision_report": decision_report,
            "key_moment_vlm": key_moment_vlm,
            "key_moment_alerts": [],
            "vlm_analysis": vlm_analysis,
            "summary": summary,
            "annotated_video_path": str(self.annotated_video_path) if self.annotated_video_path.is_file() else "",
            "annotated_video_url": f"/api/upload-runs/{self.run_id}/annotated-video" if self.annotated_video_path.is_file() else "",
            "scoring_config": {
                "restricted_zone_points": 0,
                "night_points": self.cfg.night_points,
                "long_stay_points": self.cfg.long_stay_points,
                "repeat_visit_points": self.cfg.repeat_visit_points,
                "alert_threshold": self.cfg.alert_threshold,
                "long_stay_min_seconds": self.cfg.long_stay_min_seconds,
                "repeat_gap_seconds": self.cfg.repeat_gap_seconds,
            },
        }


def analyze_uploaded_drone_video(
    video_path: Path | str,
    run_id: str,
    *,
    video_id: str | None = None,
    location: str | None = None,
    start_time_hhmm: str | None = None,
    altitude: str | None = None,
    user_polygon: Any = None,  # kept optional for backward-compat signature; zone points = 0
    output_dir: Path | None = None,
    config: UploadScoringConfig | None = None,
    max_frames: int | None = None,
    run_vlm: bool = True,
    tracker_type: str = "botsort",
    compensate_camera_motion: bool = True,
) -> dict[str, Any]:
    """Run real VisDrone YOLO11m (tiled) + BoT-SORT/ByteTrack analysis on an uploaded drone video."""
    cfg = config or load_upload_scoring_config()
    src = Path(video_path)
    if not src.is_file():
        raise ValueError(f"Unable to open uploaded video: {src.name}")
    resolved_video_id = video_id or f"VID-{hashlib.sha256(src.read_bytes()).hexdigest()[:10].upper()}"
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError(f"Unable to open uploaded video: {src.name}")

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

        processor = VideoStreamProcessor(
            run_id=run_id,
            video_id=resolved_video_id,
            video_name=src.name,
            location=location,
            start_time_hhmm=start_time_hhmm,
            altitude=altitude,
            effective_fps=effective_fps,
            width=width,
            height=height,
            output_dir=output_dir,
            config=cfg,
            use_tiling=True,
            tracker_type=tracker_type,
            compensate_camera_motion=compensate_camera_motion,
            source_mode="upload",
        )

        writer = cv2.VideoWriter(
            str(processor.annotated_video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            effective_fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError("Failed to initialize VideoWriter for annotated video.")

        frame_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % step == 0:
                    if max_frames is not None and processor.processed_frames >= max_frames:
                        break
                    rel_sec = frame_idx / src_fps
                    step_res = processor.process_frame(frame, rel_sec, evaluate_live=False)
                    writer.write(step_res["annotated_bgr"])
                frame_idx += 1
        finally:
            writer.release()
    finally:
        cap.release()

    _transcode_h264_if_available(processor.annotated_video_path)
    return processor.finalize(run_vlm=run_vlm)


