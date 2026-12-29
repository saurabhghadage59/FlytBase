"""Helper to load authoritative zone sensitivities and outcome policy from YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from sentinel.app.config import PROJECT_ROOT, ZONE_REGISTRY, ActivityPolicy, ZoneConfig, ZoneId

DEFAULT_ZONES_YAML_PATH: Path = PROJECT_ROOT / "config" / "zones.yaml"


def load_yaml_policy(path: Path | str = DEFAULT_ZONES_YAML_PATH) -> dict[str, Any]:
    """Load ``config/zones.yaml`` safely using ``yaml.safe_load``."""
    target = Path(path)
    if not target.is_file():
        return {}
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def load_zones_from_yaml(path: Path | str = DEFAULT_ZONES_YAML_PATH) -> dict[ZoneId, ZoneConfig]:
    """Load validated ``ZoneConfig`` entries from YAML, falling back to registry defaults."""
    raw = load_yaml_policy(path)
    zones_section = raw.get("zones")
    if not isinstance(zones_section, dict) or not zones_section:
        return dict(ZONE_REGISTRY)

    loaded: dict[ZoneId, ZoneConfig] = {}
    for key, val in zones_section.items():
        if not isinstance(val, dict):
            continue
        zid = ZoneId(key)
        loaded[zid] = ZoneConfig(
            zone_id=zid,
            display_name=str(val["display_name"]),
            sensitivity=float(val["sensitivity"]),
            is_restricted=bool(val.get("is_restricted", False)),
            description=str(val["description"]),
            polygon=[[float(pt[0]), float(pt[1])] for pt in val.get("polygon", []) if len(pt) >= 2],
        )
    return loaded or dict(ZONE_REGISTRY)


def point_in_polygon(x: float, y: float, polygon: list[list[float]]) -> bool:
    """Return True if point ``(x, y)`` lies inside or on the edge of ``polygon``."""
    if len(polygon) < 3:
        return False
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i][0], polygon[i][1]
        xj, yj = polygon[j][0], polygon[j][1]
        if (
            min(xi, xj) - 1e-9 <= x <= max(xi, xj) + 1e-9
            and min(yi, yj) - 1e-9 <= y <= max(yi, yj) + 1e-9
        ):
            dx = xj - xi
            dy = yj - yi
            cross = (x - xi) * dy - (y - yi) * dx
            if abs(cross) <= 1e-9:
                return True
        if (yi > y) != (yj > y):
            x_intersect = (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi
            if x <= x_intersect + 1e-9:
                inside = not inside
        j = i
    return inside


def assign_zone_from_bbox_bottom_center(
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    image_width: int,
    image_height: int,
    *,
    zones: dict[ZoneId, ZoneConfig] | None = None,
    default_zone: ZoneId = ZoneId.PERIMETER,
) -> tuple[ZoneId, tuple[float, float]]:
    """Assign a zone from the bottom-center of a bounding box using configured polygons."""
    bx = (x_min + x_max) / 2.0
    by = y_max
    zone_map = zones if zones is not None else load_zones_from_yaml()
    matches: list[ZoneConfig] = []
    for cfg in zone_map.values():
        poly = cfg.polygon
        if len(poly) < 3:
            continue
        is_normalized = all(0.0 <= pt[0] <= 1.0 and 0.0 <= pt[1] <= 1.0 for pt in poly)
        px = (bx / float(image_width)) if (is_normalized and image_width > 0) else bx
        py = (by / float(image_height)) if (is_normalized and image_height > 0) else by
        if point_in_polygon(px, py, poly):
            matches.append(cfg)
    if not matches:
        return default_zone, (bx, by)
    best = max(matches, key=lambda c: (c.sensitivity, c.zone_id.value))
    return best.zone_id, (bx, by)


def load_activity_policy_from_yaml(path: Path | str = DEFAULT_ZONES_YAML_PATH) -> ActivityPolicy:
    """Load configurable activity classification thresholds from ``config/zones.yaml``."""
    raw = load_yaml_policy(path)
    act = raw.get("activities")
    if not isinstance(act, dict):
        return ActivityPolicy()
    return ActivityPolicy.model_validate(act)
