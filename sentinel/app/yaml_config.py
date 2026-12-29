"""Helper to load authoritative zone sensitivities and outcome policy from YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from sentinel.app.config import PROJECT_ROOT, ZONE_REGISTRY, ZoneConfig, ZoneId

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
        )
    return loaded or dict(ZONE_REGISTRY)
