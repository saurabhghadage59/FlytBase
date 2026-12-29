"""Key-moment 4-frame VLM analysis, strict JSON validation, movement confirmation, and alert rules."""

from __future__ import annotations

import base64
import json
import logging
import os
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import requests
import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator

from sentinel.app.config import PROJECT_ROOT

logger = logging.getLogger("sentinel.perception.key_moment_vlm")

ActivityType = Literal[
    "walking", "running", "standing", "parked", "moving", "gathering", "unclear"
]


class KeyMomentObservation(BaseModel):
    """Strict schema required from the vision model for key-moment observations."""

    model_config = ConfigDict(extra="forbid")

    time: str = Field(..., min_length=1)
    track_ids: list[str] = Field(..., min_length=1)
    object: str = Field(..., min_length=1)
    colour: str = Field(..., min_length=1)
    activity: ActivityType
    description: str = Field(..., min_length=1)

    @field_validator("track_ids", mode="before")
    @classmethod
    def _coerce_track_ids(cls, value: Any) -> list[str]:
        if not isinstance(value, list) or not value:
            raise ValueError("track_ids must be a non-empty list")
        return [str(v).strip() for v in value if str(v).strip()]

    def to_log_sentence(self) -> str:
        """Format observation as a concise log sentence, e.g. 'White car parked, 00:12'."""
        c = self.colour.strip()
        o = self.object.strip().lower()
        if c.lower() in {"unknown", "unclear", "none", ""}:
            subject = o.capitalize()
        else:
            subject = f"{c.capitalize()} {o}"
        return f"{subject} {self.activity}, {self.time}"


def parse_key_moment_vlm_json(raw_text: str) -> list[KeyMomentObservation]:
    """Strictly parse and validate VLM JSON output. Rejects invalid replies."""
    data = json.loads(raw_text)
    if isinstance(data, dict) and "observations" in data:
        items = data["observations"]
    elif isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        items = [data]
    else:
        raise ValueError("VLM reply must be a JSON object or list.")

    if not isinstance(items, list) or not items:
        raise ValueError("VLM reply contained no observation entries.")
    return [KeyMomentObservation.model_validate(item) for item in items]


def load_key_moment_rules_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load ``key_moment_rules`` from ``config/zones.yaml``."""
    target = config_path or (PROJECT_ROOT / "config" / "zones.yaml")
    if not target.is_file():
        return {}
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    return dict(raw.get("key_moment_rules") or {})


def analyze_key_moment_4frames(
    frames_4: list[dict[str, Any]],
) -> dict[str, Any]:
    """Send 4 chronological annotated frames (marked with track IDs) to the .env VLM.

    Args:
        frames_4: Up to 4 dicts with ``frame_id``, ``time``, and ``annotated_bgr``.

    Returns:
        Dict with ``status``, ``frames``, ``observations``, ``log_sentences``, and ``error``.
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
    frame_ids = [f["frame_id"] for f in frames_4]
    if not frames_4:
        return {
            "status": "skipped",
            "model": model,
            "frames": [],
            "observations": [],
            "log_sentences": [],
            "error": None,
        }
    if not key:
        return {
            "status": "no_key",
            "model": model,
            "frames": frame_ids,
            "observations": [],
            "log_sentences": [],
            "error": "SENTINEL_VLM_API_KEY is not configured in .env.",
        }

    prompt = (
        "You are inspecting 4 chronological drone video frames where tracked people and vehicles "
        "are marked with their Track IDs (#1, #2, etc.). "
        "Return ONLY valid JSON: {\"observations\": [{\"time\": str, \"track_ids\": [str], "
        "\"object\": str, \"colour\": str, "
        "\"activity\": \"walking\"|\"running\"|\"standing\"|\"parked\"|\"moving\"|\"gathering\"|\"unclear\", "
        "\"description\": str}]}. "
        "Use 'unclear' if unsure. Never invent IDs, times, or intent."
    )
    content_parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for item in frames_4[:4]:
        ok, buf = cv2.imencode(".jpg", item["annotated_bgr"])
        if not ok:
            continue
        content_parts.append(
            {
                "type": "text",
                "text": f"Frame {item['frame_id']} at time {item['time']}:",
            }
        )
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
            timeout=30,
        )
        resp.raise_for_status()
        raw_content = resp.json()["choices"][0]["message"]["content"]
        obs_list = parse_key_moment_vlm_json(raw_content)
        return {
            "status": "ok",
            "model": model,
            "frames": frame_ids,
            "observations": [o.model_dump() for o in obs_list],
            "log_sentences": [o.to_log_sentence() for o in obs_list],
            "error": None,
        }
    except Exception as exc:
        logger.warning("Key-moment VLM failed/rejected (%s); inventing nothing.", exc)
        return {
            "status": "rejected",
            "model": model,
            "frames": frame_ids,
            "observations": [],
            "log_sentences": [],
            "error": str(exc),
        }


def _is_night_time(time_str: str, start_hour: int, end_hour: int) -> bool:
    """Return True if wall-clock HH:MM in ``time_str`` falls inside night hours."""
    head = time_str.strip().split(" ")[0]
    if ":" not in head or head.lower() == "unknown":
        return False
    try:
        hh = int(head.split(":")[0])
    except ValueError:
        return False
    if hh >= 24:
        return False
    # Note: 00:xx in MM:SS relative format without wall-clock is NOT treated as midnight
    # unless explicitly provided as HH:MM wall-clock.
    if "." in head:
        return False
    if start_hour > end_hour:
        return hh >= start_hour or hh < end_hour
    return start_hour <= hh < end_hour


def compute_track_speed_px_s(positions: list[tuple[float, float, float]]) -> float:
    """Compute average center speed in pixels/second from ``(t_sec, cx, cy)`` samples."""
    if len(positions) < 2:
        return 0.0
    total_dist = 0.0
    for i in range(1, len(positions)):
        dx = positions[i][1] - positions[i - 1][1]
        dy = positions[i][2] - positions[i - 1][2]
        total_dist += float(np.hypot(dx, dy))
    dt = max(1e-3, positions[-1][0] - positions[0][0])
    return total_dist / dt


def evaluate_key_moment_alerts(
    observations: list[KeyMomentObservation],
    track_stats: dict[str, dict[str, Any]],
    frame_ids: list[str],
    *,
    is_night: bool | None = None,
    config_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Evaluate config-driven alert rules with track-movement confirmation.

    Rules (from ``config/zones.yaml``):
      - 2 or more people running together: ``high``
      - person around a parked vehicle for over 20 s: ``medium``
      - person standing or walking at night (22:00-06:00): ``medium``
    """
    cfg = load_key_moment_rules_config(config_path)
    standing_max = float(cfg.get("standing_max_speed_px_s", 15.0))
    running_min = float(cfg.get("running_min_speed_px_s", 55.0))
    prox_px = float(cfg.get("parked_proximity_px", 160.0))
    min_dwell = float(cfg.get("parked_min_dwell_seconds", 20.0))
    night_start = int(cfg.get("night_start_hour", 22))
    night_end = int(cfg.get("night_end_hour", 6))
    rules_cfg = cfg.get("rules") or {}

    alerts: list[dict[str, Any]] = []

    # Check movement agreement for each observation
    obs_with_review: list[tuple[KeyMomentObservation, bool, str]] = []
    for obs in observations:
        speeds = [
            float(track_stats[tid].get("speed_px_s", 0.0))
            for tid in obs.track_ids
            if tid in track_stats
        ]
        avg_speed = sum(speeds) / len(speeds) if speeds else 0.0
        disagrees = False
        note = f"track speed {avg_speed:.1f} px/s"
        if speeds:
            if obs.activity == "running" and avg_speed < standing_max:
                disagrees = True
                note = f"needs review: model said running, but track speed is {avg_speed:.1f} px/s (< {standing_max})"
            elif obs.activity == "standing" and avg_speed >= running_min:
                disagrees = True
                note = f"needs review: model said standing, but track speed is {avg_speed:.1f} px/s (>= {running_min})"
        obs_with_review.append((obs, disagrees, note))

    # Rule 1: 2 or more people running together -> high
    running_people_obs = [
        (obs, dis, note)
        for obs, dis, note in obs_with_review
        if obs.object.lower() == "person" and obs.activity == "running"
    ]
    running_tids = {tid for obs, _, _ in running_people_obs for tid in obs.track_ids}
    r1_cfg = rules_cfg.get("running_together") or {}
    if len(running_tids) >= int(r1_cfg.get("min_people", 2)):
        needs_rev = any(dis for _, dis, _ in running_people_obs)
        notes = "; ".join(note for _, _, note in running_people_obs)
        desc = " | ".join(obs.to_log_sentence() for obs, _, _ in running_people_obs)
        alerts.append(
            {
                "rule": "running_together",
                "severity": str(r1_cfg.get("severity", "high")),
                "frames": frame_ids,
                "track_ids": sorted(running_tids),
                "description": desc,
                "needs_review": needs_rev,
                "status": "needs review" if needs_rev else "confirmed",
                "reason": f"{r1_cfg.get('description', '2 or more people running together')} ({notes})",
                "recommended_action": str(
                    r1_cfg.get(
                        "recommended_action",
                        "Dispatch immediate patrol and review all 4 key-moment frames.",
                    )
                ),
            }
        )

    # Rule 2: person around a parked vehicle for over 20 s -> medium
    parked_vehicles = [
        obs
        for obs, _, _ in obs_with_review
        if obs.object.lower() in {"car", "van", "truck", "bus", "vehicle"}
        and obs.activity == "parked"
    ]
    people_obs = [
        (obs, dis, note)
        for obs, dis, note in obs_with_review
        if obs.object.lower() == "person"
    ]
    r2_cfg = rules_cfg.get("person_around_parked_vehicle") or {}
    for p_obs, dis, note in people_obs:
        for ptid in p_obs.track_ids:
            pstat = track_stats.get(ptid)
            if not pstat or float(pstat.get("dwell_seconds", 0.0)) <= min_dwell:
                continue
            p_pos = pstat.get("last_center")
            for v_obs in parked_vehicles:
                for vtid in v_obs.track_ids:
                    vstat = track_stats.get(vtid)
                    v_pos = vstat.get("last_center") if vstat else None
                    if p_pos and v_pos:
                        dist = float(np.hypot(p_pos[0] - v_pos[0], p_pos[1] - v_pos[1]))
                        if dist <= prox_px:
                            alerts.append(
                                {
                                    "rule": "person_around_parked_vehicle",
                                    "severity": str(r2_cfg.get("severity", "medium")),
                                    "frames": frame_ids,
                                    "track_ids": [ptid, vtid],
                                    "description": f"{p_obs.to_log_sentence()} near {v_obs.to_log_sentence()}",
                                    "needs_review": dis,
                                    "status": "needs review" if dis else "confirmed",
                                    "reason": (
                                        f"{r2_cfg.get('description', 'Person around a parked vehicle for over 20 s')} "
                                        f"(dwell {pstat['dwell_seconds']:.1f}s > {min_dwell:.0f}s, dist {dist:.0f}px; {note})"
                                    ),
                                    "recommended_action": str(
                                        r2_cfg.get(
                                            "recommended_action",
                                            "Verify authorization of person near parked vehicle across frames.",
                                        )
                                    ),
                                }
                            )

    # Rule 3: person standing or walking at night (22:00-06:00) -> medium
    r3_cfg = rules_cfg.get("person_night_activity") or {}
    allowed_night_acts = set(r3_cfg.get("activities", ["standing", "walking"]))
    for obs, dis, note in people_obs:
        if obs.activity not in allowed_night_acts:
            continue
        night_flag = is_night if is_night is not None else _is_night_time(obs.time, night_start, night_end)
        if not night_flag:
            continue
        alerts.append(
            {
                "rule": "person_night_activity",
                "severity": str(r3_cfg.get("severity", "medium")),
                "frames": frame_ids,
                "track_ids": obs.track_ids,
                "description": obs.to_log_sentence(),
                "needs_review": dis,
                "status": "needs review" if dis else "confirmed",
                "reason": f"{r3_cfg.get('description', 'Person standing or walking at night (22:00-06:00)')} ({note})",
                "recommended_action": str(
                    r3_cfg.get(
                        "recommended_action",
                        "Monitor person movement and verify nighttime access.",
                    )
                ),
            }
        )

    return alerts
