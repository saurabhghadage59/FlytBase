"""Deterministic per-track activity classification and event story generation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import timezone
from typing import Any

from sentinel.app.config import ActivityPolicy, ZoneConfig, get_zone_config
from sentinel.app.intelligence.policy import DEFAULT_DEPARTURE_ACTIVITIES


@dataclass(frozen=True)
class ActivityAssessment:
    """Computed per-track activity, motion stats, and human-readable event story."""

    activity: str
    dwell_seconds: float
    visit_count: int
    direction_changes: int
    total_displacement_px: float
    appearance_match_label: str | None
    story: str


def _bbox_center(meta: dict[str, Any]) -> tuple[float, float] | None:
    bbox = meta.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        return ((float(bbox[0]) + float(bbox[2])) / 2.0, (float(bbox[1]) + float(bbox[3])) / 2.0)
    bc = meta.get("bottom_center_px")
    if isinstance(bc, (list, tuple)) and len(bc) == 2:
        return (float(bc[0]), float(bc[1]))
    return None


def _extract_appearance(obs: Any) -> dict[str, str]:
    meta = getattr(obs, "metadata", {}) or {}
    vlm = meta.get("vlm_appearance")
    if isinstance(vlm, dict):
        return {
            k: str(v).strip().lower()
            for k, v in vlm.items()
            if v and str(v).strip().lower() not in {"unknown", "none", "null"}
        }
    return {}


def _appearances_likely_same(apps: list[dict[str, str]]) -> bool:
    non_empty = [a for a in apps if a]
    if len(non_empty) < 2:
        return False
    first = non_empty[0]
    for other in non_empty[1:]:
        shared_keys = set(first.keys()) & set(other.keys())
        if not shared_keys:
            return False
        if any(first[k] != other[k] for k in shared_keys):
            return False
    return True


def classify_event_activity_and_story(
    event: Any,
    observations: list[Any],
    *,
    policy: ActivityPolicy | None = None,
    zone_cfg: ZoneConfig | None = None,
) -> ActivityAssessment:
    """Compute per-track activity from zones, dwell time, and bbox movement."""
    pol = policy or ActivityPolicy()
    z_cfg = zone_cfg or get_zone_config(event.zone)
    sorted_obs = sorted(observations, key=lambda o: (o.timestamp, o.observation_id))

    first_seen = (event.first_seen or event.start_timestamp).astimezone(timezone.utc)
    last_seen = (event.last_seen or event.end_timestamp or first_seen).astimezone(timezone.utc)
    dwell_seconds = round(max(0.0, (last_seen - first_seen).total_seconds()), 2)

    ev_meta = getattr(event, "metadata", {}) or {}
    is_uncertain = bool(
        ev_meta.get("uncertain_track_continuity")
        or ev_meta.get("visit_status") == "uncertain"
    )

    visit_count = 0
    if sorted_obs and not is_uncertain:
        visit_count = 1
        for prev_o, curr_o in zip(sorted_obs, sorted_obs[1:]):
            gap_s = (curr_o.timestamp - prev_o.timestamp).total_seconds()
            if (
                prev_o.activity in DEFAULT_DEPARTURE_ACTIVITIES
                or gap_s >= pol.repeat_absence_gap_seconds
            ):
                visit_count += 1

    # Compute displacement and direction reversals from bounding-box centers
    centers = [_bbox_center(getattr(o, "metadata", {}) or {}) for o in sorted_obs]
    valid_centers = [c for c in centers if c is not None]
    total_disp = 0.0
    dir_changes = 0
    prev_sx = 0
    prev_sy = 0
    for (x1, y1), (x2, y2) in zip(valid_centers, valid_centers[1:]):
        dx = x2 - x1
        dy = y2 - y1
        total_disp += math.hypot(dx, dy)
        sx = 1 if dx >= pol.wandering_min_step_px else (-1 if dx <= -pol.wandering_min_step_px else 0)
        sy = 1 if dy >= pol.wandering_min_step_px else (-1 if dy <= -pol.wandering_min_step_px else 0)
        if sx != 0 and prev_sx != 0 and sx != prev_sx:
            dir_changes += 1
        if sy != 0 and prev_sy != 0 and sy != prev_sy:
            dir_changes += 1
        if sx != 0:
            prev_sx = sx
        if sy != 0:
            prev_sy = sy

    # Appearance matching for repeat visits (never uses face recognition)
    apps = [_extract_appearance(o) for o in sorted_obs]
    appearance_match_label: str | None = None
    if visit_count >= 2 and (_appearances_likely_same(apps) or bool(ev_meta.get("track_ids"))):
        appearance_match_label = "likely same"

    # Activity classification priority
    last_act = sorted_obs[-1].activity if sorted_obs else ""
    if not is_uncertain and visit_count >= 2:
        activity = "repeat_visit"
    elif last_act in DEFAULT_DEPARTURE_ACTIVITIES and len(sorted_obs) >= 2:
        activity = "exit"
    elif dir_changes >= pol.wandering_min_direction_changes:
        activity = "wandering"
    elif dwell_seconds >= pol.loitering_min_dwell_seconds:
        activity = "loitering"
    elif z_cfg.is_restricted:
        activity = "restricted_zone_entry"
    elif len(sorted_obs) >= 2 and dwell_seconds <= pol.passing_by_max_dwell_seconds and total_disp > pol.stationary_max_displacement_px:
        activity = "passing_by"
    elif len(sorted_obs) >= 2 and total_disp <= pol.stationary_max_displacement_px:
        activity = "stationary"
    else:
        activity = "entry"

    # Human-readable event story
    cat_word = (event.object_category.value if event.object_category else "Object").capitalize()
    if appearance_match_label:
        subject = f"{cat_word} ({appearance_match_label})"
    else:
        subject = cat_word

    verb_map = {
        "entry": "entered",
        "exit": "exited",
        "passing_by": "passed by",
        "stationary": "remained stationary at",
        "loitering": "loitered at",
        "wandering": "wandered at",
        "restricted_zone_entry": "entered restricted zone",
        "repeat_visit": "made a repeat visit at",
    }
    verb = verb_map.get(activity, activity)
    hhmmss = first_seen.strftime("%H:%M:%S")
    dwell_int = int(round(dwell_seconds))
    story = f"{subject} {verb} {z_cfg.display_name} from {hhmmss} for {dwell_int} s."

    return ActivityAssessment(
        activity=activity,
        dwell_seconds=dwell_seconds,
        visit_count=visit_count,
        direction_changes=dir_changes,
        total_displacement_px=round(total_disp, 2),
        appearance_match_label=appearance_match_label,
        story=story,
    )
