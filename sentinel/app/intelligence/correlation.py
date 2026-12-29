"""Deterministic, explainable temporal correlation engine (Stage 2).

Correlates observations to active events using explicit contextual rules.
Never invents identities, plates, or visual attributes, and never claims
visual re-identification. When evidence is insufficient, conflicting, or
incomplete, creates a separate event instead of forcing a match.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from sentinel.app.intelligence.policy import (
    CorrelationPolicy,
    ObservationContext,
    are_activities_compatible,
    classify_activity_group,
)
from sentinel.app.schemas.common import ObservationQuality
from sentinel.app.schemas.event import Event


# Explicit, conservative descriptor patterns matched ONLY against factual text
# actually present in frame descriptions. Never invents absent attributes.
VEHICLE_DESCRIPTOR_RE = re.compile(
    r"\b(dark|white|light-colored|silver|black|red|blue)\s+"
    r"(sedan|utility van|van|box truck|truck|hatchback|suv)\b",
    re.IGNORECASE,
)


def extract_explicit_attributes(description: str) -> dict[str, str]:
    """Extract only explicitly stated coarse descriptors from frame text.

    Returns an empty dict when no supported descriptor phrase is present.
    Never infers identity, plate numbers, or hidden visual attributes.
    """
    attrs: dict[str, str] = {}
    match = VEHICLE_DESCRIPTOR_RE.search(description)
    if match:
        attrs["color_phrase"] = match.group(1).lower()
        attrs["vehicle_type"] = match.group(2).lower()
    return attrs


def haversine_distance_m(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> float:
    """Compute approximate great-circle distance in meters between two GPS points."""
    radius_m = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * radius_m * math.asin(min(1.0, math.sqrt(a)))


@dataclass(frozen=True)
class CorrelationDecision:
    """Explainable outcome of evaluating an observation against active events."""

    decision: str  # "linked_existing" | "created_new" | "uncertain_split"
    target_event_id: str | None
    candidate_event_id: str | None
    match_strength: float | None
    rationale: str
    factors: dict[str, Any] = field(default_factory=dict)


class TemporalCorrelationEngine:
    """Evaluates whether an observation belongs to an existing active event."""

    def __init__(self, policy: CorrelationPolicy | None = None) -> None:
        self.policy = policy or CorrelationPolicy()

    def evaluate(
        self,
        observation: ObservationContext,
        active_events: list[Event],
    ) -> CorrelationDecision:
        """Select the best compatible active event or explain why a new event is created."""
        obs_attrs = extract_explicit_attributes(observation.frame_description)
        obs_group = classify_activity_group(observation.activity)

        # Guard 1: Incomplete or conflicting observations never force-link
        if observation.quality in {
            ObservationQuality.CONFLICTING,
            ObservationQuality.INCOMPLETE,
        }:
            return CorrelationDecision(
                decision="uncertain_split",
                target_event_id=None,
                candidate_event_id=None,
                match_strength=None,
                rationale=(
                    f"Observation quality is '{observation.quality.value}'; "
                    "creating separate event rather than forcing correlation."
                ),
                factors={
                    "quality": observation.quality.value,
                    "object_category": observation.object_category.value
                    if observation.object_category
                    else None,
                    "zone": observation.zone.value,
                },
            )

        # Guard 2: Missing object category cannot correlate by zone/time alone
        if observation.object_category is None:
            return CorrelationDecision(
                decision="created_new",
                target_event_id=None,
                candidate_event_id=None,
                match_strength=None,
                rationale=(
                    "Observation has no classified object_category; "
                    "zone/time alone is insufficient to link to an existing event."
                ),
                factors={
                    "object_category": None,
                    "zone": observation.zone.value,
                    "activity_group": obs_group,
                },
            )

        obs_track_raw = observation.metadata.get("track_id")
        obs_track_id: int | None = (
            int(obs_track_raw) if obs_track_raw is not None else None
        )
        is_tracked_stream = (
            observation.metadata.get("tracking_claim") == "bytetrack"
            or obs_track_id is not None
        )

        best_candidate: tuple[float, Event, dict[str, Any], str] | None = None
        uncertain_track_candidate: tuple[str, dict[str, Any], str] | None = None
        closest_rejected: tuple[str, dict[str, Any], str] | None = None

        for event in active_events:
            event_first = event.first_seen or event.start_timestamp
            event_last = event.last_seen or event.end_timestamp or event.start_timestamp

            # Check temporal distance to the event's [first_seen, last_seen] interval
            if observation.timestamp < event_first:
                time_gap_s = (event_first - observation.timestamp).total_seconds()
            elif observation.timestamp > event_last:
                time_gap_s = (observation.timestamp - event_last).total_seconds()
            else:
                time_gap_s = 0.0

            cat_match = event.object_category == observation.object_category
            zone_match = event.zone == observation.zone
            if not cat_match:
                continue
            if self.policy.require_zone_match and not zone_match:
                closest_rejected = closest_rejected or (
                    event.event_id,
                    {"category_match": True, "zone_match": False, "time_gap_s": time_gap_s},
                    "Same object category in different zone is insufficient without confirmed identity.",
                )
                continue
            if time_gap_s > self.policy.correlation_window_seconds:
                closest_rejected = closest_rejected or (
                    event.event_id,
                    {
                        "category_match": True,
                        "zone_match": zone_match,
                        "time_gap_s": round(time_gap_s, 1),
                        "window_s": self.policy.correlation_window_seconds,
                    },
                    f"Time gap ({int(time_gap_s)}s) exceeds correlation window ({self.policy.correlation_window_seconds}s).",
                )
                continue

            event_groups = set(event.metadata.get("activity_groups", []))
            if not event_groups and event.activity_summary:
                event_groups = {
                    classify_activity_group(a)
                    for a in event.activity_summary.split(",")
                    if a.strip()
                }
            activity_ok = are_activities_compatible(event_groups, observation.activity)
            if not activity_ok:
                closest_rejected = closest_rejected or (
                    event.event_id,
                    {
                        "category_match": True,
                        "zone_match": zone_match,
                        "activity_compatible": False,
                        "event_groups": sorted(event_groups),
                        "incoming_group": obs_group,
                    },
                    "Activity group is incompatible with existing event history.",
                )
                continue

            # Explicit attribute comparison (ONLY when genuinely available on both)
            event_attrs: dict[str, str] = dict(event.metadata.get("explicit_attributes", {}))
            attr_conflict = False
            matched_attrs: list[str] = []
            for key in ("color_phrase", "vehicle_type"):
                ev_val = event_attrs.get(key)
                ob_val = obs_attrs.get(key)
                if ev_val and ob_val:
                    if ev_val == ob_val:
                        matched_attrs.append(f"{key}={ob_val}")
                    else:
                        attr_conflict = True

            if attr_conflict:
                closest_rejected = (
                    event.event_id,
                    {
                        "category_match": True,
                        "zone_match": zone_match,
                        "attribute_conflict": True,
                        "event_attrs": event_attrs,
                        "obs_attrs": obs_attrs,
                    },
                    "Explicitly stated visual descriptor conflicts with candidate event; keeping separate.",
                )
                continue

            # Telemetry proximity check when coordinates exist on both sides
            tel_distance_m: float | None = None
            tel_ok = True
            ev_lat = event.metadata.get("last_latitude")
            ev_lon = event.metadata.get("last_longitude")
            if (
                ev_lat is not None
                and ev_lon is not None
                and observation.latitude is not None
                and observation.longitude is not None
            ):
                tel_distance_m = haversine_distance_m(
                    float(ev_lat), float(ev_lon), observation.latitude, observation.longitude
                )
                tel_ok = tel_distance_m <= self.policy.max_telemetry_distance_m
                if not tel_ok:
                    closest_rejected = (
                        event.event_id,
                        {
                            "category_match": True,
                            "zone_match": zone_match,
                            "telemetry_distance_m": round(tel_distance_m, 1),
                        },
                        "Telemetry positions exceed configured proximity threshold.",
                    )
                    continue

            # Track ID continuity check (ByteTrack)
            event_track_ids: list[int] = [
                int(t) for t in event.metadata.get("track_ids", []) if t is not None
            ]
            track_id_match = obs_track_id is not None and obs_track_id in event_track_ids
            if not track_id_match and event_track_ids:
                if obs_track_id is None:
                    uncertain_track_candidate = uncertain_track_candidate or (
                        event.event_id,
                        {
                            "category_match": True,
                            "zone_match": zone_match,
                            "track_id_lost": True,
                            "event_track_ids": event_track_ids,
                            "time_gap_s": round(time_gap_s, 1),
                        },
                        (
                            f"Track ID lost in {observation.zone.value} for "
                            f"{observation.object_category.value} (active tracks={event_track_ids}); "
                            "treating as uncertain rather than a confirmed new visit."
                        ),
                    )
                    continue
                if obs_track_id is not None:
                    uncertain_track_candidate = uncertain_track_candidate or (
                        event.event_id,
                        {
                            "category_match": True,
                            "zone_match": zone_match,
                            "track_id_changed": True,
                            "obs_track_id": obs_track_id,
                            "event_track_ids": event_track_ids,
                            "time_gap_s": round(time_gap_s, 1),
                        },
                        (
                            f"Track ID changed ({event_track_ids} -> {obs_track_id}) in "
                            f"{observation.zone.value} for {observation.object_category.value}; "
                            "treating as uncertain rather than a confirmed new visit."
                        ),
                    )
                    continue

            # Same sensor/drone continuity check
            same_drone = (
                observation.drone_id is not None
                and observation.drone_id == event.metadata.get("last_drone_id")
            )
            same_camera = (
                observation.camera_id is not None
                and observation.camera_id == event.metadata.get("last_camera_id")
            )
            tight_window = time_gap_s <= self.policy.tight_continuity_seconds

            # Corroborating evidence rule: same category + same zone + within window
            # alone is NOT sufficient unless corroborated by explicit matching
            # attributes, matching ByteTrack track_id, OR tight same-sensor continuity.
            has_corroboration = (
                bool(matched_attrs)
                or track_id_match
                or (tight_window and (same_drone or same_camera))
            )
            if self.policy.require_corroborating_cue and not has_corroboration:
                closest_rejected = (
                    event.event_id,
                    {
                        "category_match": True,
                        "zone_match": zone_match,
                        "activity_compatible": True,
                        "time_gap_s": round(time_gap_s, 1),
                        "matched_attributes": matched_attrs,
                        "tight_same_sensor": tight_window and (same_drone or same_camera),
                    },
                    (
                        "Same category and zone within window lacks corroborating attributes "
                        "or tight same-sensor continuity; keeping separate (no forced identity)."
                    ),
                )
                continue

            # Deterministic correlation strength (policy indicator only, NOT SPS/ECS)
            strength = 0.45
            if matched_attrs:
                strength += 0.30
            if track_id_match:
                strength += 0.35
            if tight_window:
                strength += 0.15
            if same_drone and same_camera:
                strength += 0.10
            strength = min(1.0, round(strength, 2))

            factors = {
                "category_match": True,
                "zone_match": zone_match,
                "activity_compatible": True,
                "time_gap_s": round(time_gap_s, 1),
                "matched_attributes": matched_attrs,
                "track_id": obs_track_id,
                "track_id_match": track_id_match,
                "same_drone": same_drone,
                "same_camera": same_camera,
                "telemetry_distance_m": round(tel_distance_m, 1)
                if tel_distance_m is not None
                else None,
                "telemetry_status": observation.telemetry_status.value,
                "identity_claim": "none_contextual_correlation_only",
            }
            rationale = (
                f"Linked to {event.event_id} by contextual correlation "
                f"(category={observation.object_category.value}, zone={observation.zone.value}, "
                f"gap={int(time_gap_s)}s, attrs={matched_attrs or 'none'}, "
                f"same_sensor={tight_window and (same_drone or same_camera)}). "
                "Does NOT confirm personal or vehicle identity."
            )

            if best_candidate is None or strength > best_candidate[0]:
                best_candidate = (strength, event, factors, rationale)

        if best_candidate is not None:
            strength, event, factors, rationale = best_candidate
            return CorrelationDecision(
                decision="linked_existing",
                target_event_id=event.event_id,
                candidate_event_id=event.event_id,
                match_strength=strength,
                rationale=rationale,
                factors=factors,
            )

        if uncertain_track_candidate is not None:
            cand_id, unc_factors, unc_reason = uncertain_track_candidate
            return CorrelationDecision(
                decision="uncertain_split",
                target_event_id=None,
                candidate_event_id=cand_id,
                match_strength=None,
                rationale=unc_reason,
                factors=unc_factors,
            )

        if closest_rejected is not None:
            cand_id, rej_factors, rej_reason = closest_rejected
            return CorrelationDecision(
                decision="created_new",
                target_event_id=None,
                candidate_event_id=cand_id,
                match_strength=None,
                rationale=rej_reason,
                factors=rej_factors,
            )

        return CorrelationDecision(
            decision="created_new",
            target_event_id=None,
            candidate_event_id=None,
            match_strength=None,
            rationale=(
                "No compatible active event found; initialized a new event "
                f"for category={observation.object_category.value} in zone={observation.zone.value}."
            ),
            factors={
                "object_category": observation.object_category.value,
                "zone": observation.zone.value,
                "activity_group": obs_group,
                "explicit_attributes": obs_attrs,
            },
        )
