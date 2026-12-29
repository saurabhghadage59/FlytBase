"""Centralized configuration for Sentinel Stage 1.

Zone sensitivity scores are configurable prototype assumptions intended for
this synthetic evaluation dataset. They do NOT represent a universal or
regulatory physical-security standard.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


class ZoneId(str, Enum):
    """Authoritative enumeration of monitored site zones."""

    MAIN_GATE = "main_gate"
    PARKING = "parking"
    WAREHOUSE = "warehouse"
    RESTRICTED_GATE = "restricted_gate"
    PERIMETER = "perimeter"
    CONTROL_ROOM_EXTERIOR = "control_room_exterior"


class ZoneConfig(BaseModel):
    """Metadata and sensitivity configuration for a single monitored zone.

    Note:
        ``sensitivity`` is a configurable prototype assumption in ``[0.0, 1.0]``
        used to represent relative site priority in downstream stages.
    """

    zone_id: ZoneId
    display_name: str = Field(..., min_length=1, max_length=100)
    sensitivity: float = Field(..., ge=0.0, le=1.0)
    is_restricted: bool = False
    description: str = Field(..., min_length=1, max_length=500)
    polygon: list[list[float]] = Field(
        default_factory=list,
        description="Optional image-space polygon vertices [[x, y], ...] (normalized [0,1] or pixel coords).",
    )


class ActivityPolicy(BaseModel):
    """Configurable thresholds for per-track activity classification."""

    loitering_min_dwell_seconds: float = Field(default=10.0, ge=1.0, le=3600.0)
    passing_by_max_dwell_seconds: float = Field(default=5.0, ge=0.5, le=300.0)
    stationary_max_displacement_px: float = Field(default=18.0, ge=0.0, le=500.0)
    wandering_min_direction_changes: int = Field(default=2, ge=1, le=50)
    wandering_min_step_px: float = Field(default=4.0, ge=0.5, le=200.0)
    repeat_absence_gap_seconds: float = Field(default=5.0, ge=1.0, le=3600.0)


class OperatingScheduleConfig(BaseModel):
    """Site operating and restricted hours configuration (UTC by default)."""

    timezone_name: str = Field(default="UTC", min_length=1)
    operating_start_hour: int = Field(default=6, ge=0, le=23)
    operating_end_hour: int = Field(default=20, ge=0, le=23)
    restricted_start_hour: int = Field(default=20, ge=0, le=23)
    restricted_end_hour: int = Field(default=6, ge=0, le=23)

    def _local_hour(self, timestamp: datetime) -> int:
        """Convert a timezone-aware timestamp to the configured property hour."""
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware")
        try:
            tz = ZoneInfo(self.timezone_name)
        except ZoneInfoNotFoundError:
            tz = timezone.utc
        return timestamp.astimezone(tz).hour

    def is_restricted_hour(self, timestamp: datetime) -> bool:
        """Return whether a timezone-aware timestamp falls in restricted hours.

        Args:
            timestamp: A timezone-aware ``datetime`` instance.

        Returns:
            ``True`` if the configured local hour lies within
            ``[restricted_start_hour, restricted_end_hour)`` (handling overnight
            wrap-around).

        Raises:
            ValueError: If ``timestamp`` is timezone-naive.
        """
        hour = self._local_hour(timestamp)
        start = self.restricted_start_hour
        end = self.restricted_end_hour

        if start == end:
            return False
        if start < end:
            return start <= hour < end
        return hour >= start or hour < end

    def is_operating_hour(self, timestamp: datetime) -> bool:
        """Return whether a timezone-aware timestamp falls in normal operating hours."""
        hour = self._local_hour(timestamp)
        start = self.operating_start_hour
        end = self.operating_end_hour

        if start == end:
            return False
        if start < end:
            return start <= hour < end
        return hour >= start or hour < end


class IngestionConfig(BaseModel):
    """Configuration controlling dataset ingestion behaviour."""

    duplicate_policy: Literal["skip"] = "skip"
    allow_missing_telemetry: bool = True
    max_error_samples: int = Field(default=100, ge=1, le=10000)


# Single authoritative zone registry for the entire application.
# All sensitivity values are prototype assumptions, not universal standards.
ZONE_REGISTRY: dict[ZoneId, ZoneConfig] = {
    ZoneId.MAIN_GATE: ZoneConfig(
        zone_id=ZoneId.MAIN_GATE,
        display_name="Main gate",
        sensitivity=0.50,
        is_restricted=False,
        description="Primary vehicle and personnel entry/exit checkpoint.",
    ),
    ZoneId.PARKING: ZoneConfig(
        zone_id=ZoneId.PARKING,
        display_name="Parking",
        sensitivity=0.35,
        is_restricted=False,
        description="Staff and visitor parking lot adjacent to the main entrance.",
    ),
    ZoneId.WAREHOUSE: ZoneConfig(
        zone_id=ZoneId.WAREHOUSE,
        display_name="Warehouse",
        sensitivity=0.65,
        is_restricted=False,
        description="Storage and loading bay area with scheduled daytime activity.",
    ),
    ZoneId.RESTRICTED_GATE: ZoneConfig(
        zone_id=ZoneId.RESTRICTED_GATE,
        display_name="Restricted gate",
        sensitivity=0.90,
        is_restricted=True,
        description="Controlled access gate leading to sensitive site operations.",
    ),
    ZoneId.PERIMETER: ZoneConfig(
        zone_id=ZoneId.PERIMETER,
        display_name="Perimeter",
        sensitivity=0.75,
        is_restricted=False,
        description="Outer fence line and boundary patrol corridor.",
    ),
    ZoneId.CONTROL_ROOM_EXTERIOR: ZoneConfig(
        zone_id=ZoneId.CONTROL_ROOM_EXTERIOR,
        display_name="Control-room exterior",
        sensitivity=0.95,
        is_restricted=True,
        description="Exterior perimeter and doorway of the site control room.",
    ),
}


def get_zone_config(zone_id: ZoneId) -> ZoneConfig:
    """Look up the authoritative configuration for a given zone.

    Args:
        zone_id: Validated ``ZoneId`` enum value.

    Returns:
        Corresponding ``ZoneConfig`` instance.

    Raises:
        KeyError: If ``zone_id`` is not present in ``ZONE_REGISTRY``.
    """
    return ZONE_REGISTRY[zone_id]


class SentinelSettings(BaseSettings):
    """Environment-overridable application settings for Sentinel.

    Paths default to portable locations relative to ``PROJECT_ROOT``.
    """

    model_config = SettingsConfigDict(
        env_prefix="SENTINEL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    log_level: str = "INFO"
    database_path: Path = Field(default=PROJECT_ROOT / "data" / "sentinel.db")
    frames_dataset_path: Path = Field(
        default=PROJECT_ROOT / "data" / "scenarios" / "frames.json"
    )
    telemetry_dataset_path: Path = Field(
        default=PROJECT_ROOT / "data" / "scenarios" / "telemetry.json"
    )
    ground_truth_path: Path = Field(
        default=PROJECT_ROOT / "data" / "ground_truth" / "scenarios_ground_truth.json"
    )
    operating_schedule: OperatingScheduleConfig = Field(
        default_factory=OperatingScheduleConfig
    )
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)

    @field_validator(
        "database_path",
        "frames_dataset_path",
        "telemetry_dataset_path",
        "ground_truth_path",
        mode="after",
    )
    @classmethod
    def resolve_relative_path(cls, value: Path) -> Path:
        """Resolve relative paths against ``PROJECT_ROOT`` for portability.

        Args:
            value: Raw path from defaults or environment variable.

        Returns:
            Resolved ``Path`` object.
        """
        if value.is_absolute():
            return value
        return (PROJECT_ROOT / value).resolve()


def load_settings() -> SentinelSettings:
    """Construct and return a validated ``SentinelSettings`` instance.

    Returns:
        Application settings loaded from defaults and environment variables.
    """
    return SentinelSettings()
