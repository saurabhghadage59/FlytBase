"""Step 1 Context Log: one record per ByteTrack ID with tracking movement + Gemini crop descriptions."""

from __future__ import annotations

import base64
import json
import logging
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

from sentinel.app.config import PROJECT_ROOT

logger = logging.getLogger("sentinel.perception.context_log")


class TrackCropVLMResponse(BaseModel):
    """Strict JSON contract returned by Gemini for 3-4 crops of a single track."""

    model_config = ConfigDict(extra="forbid")

    colour: str = Field(..., min_length=1)
    activity: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)


def classify_track_movement(
    positions: list[tuple[float, float, float]],
    *,
    standing_max_px_s: float = 15.0,
    running_min_px_s: float = 55.0,
) -> tuple[float, str, bool]:
    """Compute speed (px/s), movement label, and wandering flag from tracked centers.

    Args:
        positions: Chronological ``(t_sec, cx, cy)`` samples.
        standing_max_px_s: Speed threshold below which track is stationary/standing.
        running_min_px_s: Speed threshold at or above which track is running.

    Returns:
        Tuple of ``(speed_px_s, movement_label, is_wandering)``.
    """
    if len(positions) < 2:
        return 0.0, "stationary", False

    total_dist = 0.0
    step_vecs: list[tuple[float, float]] = []
    for i in range(1, len(positions)):
        dx = positions[i][1] - positions[i - 1][1]
        dy = positions[i][2] - positions[i - 1][2]
        dist = float(np.hypot(dx, dy))
        total_dist += dist
        if dist >= 4.0:
            step_vecs.append((dx, dy))

    dt = max(1e-3, positions[-1][0] - positions[0][0])
    speed = total_dist / dt

    # Detect direction reversals for wandering
    reversals = 0
    for i in range(1, len(step_vecs)):
        dot = step_vecs[i - 1][0] * step_vecs[i][0] + step_vecs[i - 1][1] * step_vecs[i][1]
        if dot < 0:
            reversals += 1
    is_wandering = reversals >= 2 and speed >= standing_max_px_s

    if speed < standing_max_px_s:
        label = "stationary"
    elif speed >= running_min_px_s:
        label = "running"
    elif is_wandering:
        label = "wandering"
    else:
        label = "moving"
    return round(speed, 2), label, is_wandering


def describe_track_crops_vlm(
    track_id: str,
    obj_type: str,
    crops_bgr: list[np.ndarray],
    *,
    video_id: str = "",
    movement_activity: str = "",
    cache_path: Path | None = None,
) -> dict[str, Any]:
    """Send 3-4 crops of one track to Gemini (.env), cached per (video_id, track_id, activity)."""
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
    cpath = cache_path or (PROJECT_ROOT / "data" / "processing" / "track_vlm_cache.json")
    cache_key = f"{video_id}::{track_id}::{movement_activity}"
    if cpath.is_file():
        try:
            cache_data = json.loads(cpath.read_text(encoding="utf-8"))
        except Exception:
            cache_data = {}
    else:
        cache_data = {}
    if video_id and cache_key in cache_data:
        cached = dict(cache_data[cache_key])
        cached["cache_hit"] = True
        cached["api_called"] = False
        return cached

    if not key or not crops_bgr:
        return {
            "colour": "unclear",
            "activity": "unclear",
            "description": "unclear" if key else "VLM key not configured",
            "vlm_status": "no_key" if not key else "no_crops",
            "cache_hit": False,
            "api_called": False,
        }

    prompt = (
        f"You are inspecting {len(crops_bgr)} chronological crops of tracked {obj_type} #{track_id}. "
        "Return ONLY valid JSON: "
        '{"colour": "<primary colour or unclear>", '
        '"activity": "<brief visible activity or unclear>", '
        '"description": "<one short factual sentence or unclear>"}. '
        "Never guess reasons, intent, make, or model. Answer 'unclear' if unsure."
    )
    content_parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for idx, crop in enumerate(crops_bgr[:4], start=1):
        ok, buf = cv2.imencode(".jpg", crop)
        if not ok:
            continue
        content_parts.append({"type": "text", "text": f"Crop {idx}:"})
        content_parts.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{base64.b64encode(buf.tobytes()).decode('ascii')}"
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
            timeout=25,
        )
        resp.raise_for_status()
        parsed = TrackCropVLMResponse.model_validate_json(
            resp.json()["choices"][0]["message"]["content"]
        )
        result = {
            "colour": parsed.colour.strip(),
            "activity": parsed.activity.strip(),
            "description": parsed.description.strip(),
            "vlm_status": f"ok:{model}",
            "cache_hit": False,
            "api_called": True,
        }
        if video_id:
            cache_data[cache_key] = {
                "colour": result["colour"],
                "activity": result["activity"],
                "description": result["description"],
                "vlm_status": result["vlm_status"],
            }
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cpath.write_text(json.dumps(cache_data, indent=2), encoding="utf-8")
        return result
    except Exception as exc:
        logger.warning("Track #%s VLM crop call failed: %s", track_id, exc)
        return {
            "colour": "unclear",
            "activity": "unclear",
            "description": f"VLM error: {type(exc).__name__}",
            "vlm_status": "error",
            "cache_hit": False,
            "api_called": True,
        }


def select_important_tracks_for_vlm(
    track_records: list[dict[str, Any]],
    max_tracks: int = 20,
) -> list[str]:
    """Select up to ``max_tracks`` clear/important tracks, people first."""
    eligible = [
        t
        for t in track_records
        if t["frame_count"] >= 2 and (t["max_box_height"] >= 24.0 or t["mean_confidence"] >= 0.30)
    ]
    eligible.sort(
        key=lambda t: (
            0 if t["type"] == "person" else 1,
            -t["frame_count"],
            -t["mean_confidence"],
        )
    )
    return [t["track_id"] for t in eligible[:max_tracks]]
