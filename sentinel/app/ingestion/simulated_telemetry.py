"""Simulated drone telemetry generator explicitly labelled as simulated.

Used for both real video clips without onboard flight logs and text-frame
scenarios such as "blue truck at gate".
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from sentinel.app.config import ZoneId


class SimulatedTelemetrySample(BaseModel):
    """Lightweight simulated telemetry payload attached to a frame."""

    timestamp: datetime
    zone: ZoneId
    x: float
    y: float
    altitude: float = Field(..., ge=0.0, le=500.0)
    simulated: bool = True
    label: str = "SIMULATED TELEMETRY — NOT REAL FLIGHT DATA"


# Local site grid coordinates (meters, relative to site origin) per zone
ZONE_LOCAL_COORDS: dict[ZoneId, tuple[float, float]] = {
    ZoneId.MAIN_GATE: (0.0, 0.0),
    ZoneId.PARKING: (35.0, 12.0),
    ZoneId.WAREHOUSE: (82.0, 40.0),
    ZoneId.RESTRICTED_GATE: (110.0, -20.0),
    ZoneId.PERIMETER: (145.0, 65.0),
    ZoneId.CONTROL_ROOM_EXTERIOR: (128.0, -8.0),
}


def generate_simulated_telemetry(
    timestamp: datetime,
    zone: ZoneId,
    *,
    step_index: int = 0,
    altitude: float = 28.0,
) -> SimulatedTelemetrySample:
    """Create a deterministic simulated telemetry reading for ``zone``."""
    base_x, base_y = ZONE_LOCAL_COORDS[zone]
    return SimulatedTelemetrySample(
        timestamp=timestamp.astimezone(timezone.utc),
        zone=zone,
        x=round(base_x + (step_index % 6) * 2.5, 2),
        y=round(base_y + (step_index % 4) * 1.8, 2),
        altitude=round(max(0.0, altitude + (step_index % 3) * 1.0), 2),
    )


def build_text_frame_record(
    frame_id: str,
    timestamp: datetime,
    text_description: str,
    zone: ZoneId,
    *,
    object_category: str | None = None,
    activity: str = "observed",
    step_index: int = 0,
    altitude: float = 25.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a validated Frame dict + simulated Telemetry dict from text input."""
    tel = generate_simulated_telemetry(
        timestamp, zone, step_index=step_index, altitude=altitude
    )
    tel_id = f"TEL-SIM-{frame_id}"
    telemetry_dict: dict[str, Any] = {
        "telemetry_id": tel_id,
        "timestamp": tel.timestamp.isoformat(),
        "drone_id": "DRN-SIM-01",
        "altitude_m": tel.altitude,
        "speed_mps": 0.0,
        "metadata": {
            "simulated": True,
            "label": tel.label,
            "local_x": tel.x,
            "local_y": tel.y,
        },
    }
    frame_dict: dict[str, Any] = {
        "frame_id": frame_id,
        "timestamp": tel.timestamp.isoformat(),
        "description": text_description,
        "object_category": object_category,
        "activity": activity,
        "zone": zone.value,
        "telemetry_id": tel_id,
        "drone_id": "DRN-SIM-01",
        "source_type": "synthetic",
        "metadata": {
            "simulated": True,
            "telemetry_label": tel.label,
            "local_x": tel.x,
            "local_y": tel.y,
        },
    }
    return frame_dict, telemetry_dict
