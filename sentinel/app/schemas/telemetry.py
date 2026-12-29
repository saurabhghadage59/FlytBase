"""Telemetry data contract distinguishing missing values from numeric zeros."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sentinel.app.schemas.common import SafeIdentifier, TimezoneAwareDatetime


class Telemetry(BaseModel):
    """Drone flight and sensor telemetry snapshot.

    Note:
        Optional numeric fields use ``None`` to represent missing/unavailable
        readings. A value of ``0.0`` represents a valid measured zero (e.g.,
        hovering at ``speed_mps=0.0`` or grounded at ``altitude_m=0.0``).
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    telemetry_id: SafeIdentifier = Field(
        ..., description="Unique identifier for this telemetry reading."
    )
    timestamp: TimezoneAwareDatetime = Field(
        ..., description="Timezone-aware UTC timestamp when telemetry was sampled."
    )
    drone_id: SafeIdentifier | None = Field(
        default=None, description="Optional identifier of the drone platform."
    )
    latitude: float | None = Field(
        default=None,
        ge=-90.0,
        le=90.0,
        description="WGS84 latitude in degrees, or None if unavailable.",
    )
    longitude: float | None = Field(
        default=None,
        ge=-180.0,
        le=180.0,
        description="WGS84 longitude in degrees, or None if unavailable.",
    )
    altitude_m: float | None = Field(
        default=None,
        ge=0.0,
        le=5000.0,
        description="Altitude above ground level in meters (0.0 is valid ground level).",
    )
    heading_deg: float | None = Field(
        default=None,
        ge=0.0,
        lt=360.0,
        description="Compass heading in degrees in [0, 360).",
    )
    speed_mps: float | None = Field(
        default=None,
        ge=0.0,
        le=150.0,
        description="Ground speed in meters per second (0.0 is valid hover/stationary).",
    )
    battery_pct: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Remaining battery percentage in [0, 100].",
    )
    gimbal_pitch_deg: float | None = Field(
        default=None,
        ge=-90.0,
        le=30.0,
        description="Camera gimbal pitch angle in degrees.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Extensible key-value metadata for platform-specific fields.",
    )

    @model_validator(mode="after")
    def validate_coordinate_pair(self) -> Telemetry:
        """Ensure latitude and longitude are either both present or both missing.

        Returns:
            Validated ``Telemetry`` instance.

        Raises:
            ValueError: If only one of ``latitude`` or ``longitude`` is provided.
        """
        lat_present = self.latitude is not None
        lon_present = self.longitude is not None
        if lat_present != lon_present:
            raise ValueError(
                "latitude and longitude must either both be provided or both be None."
            )
        return self

    @property
    def is_partial(self) -> bool:
        """Return ``True`` when at least one core telemetry metric is missing."""
        core_fields = (
            self.latitude,
            self.longitude,
            self.altitude_m,
            self.heading_deg,
            self.speed_mps,
            self.battery_pct,
        )
        return any(value is None for value in core_fields)
