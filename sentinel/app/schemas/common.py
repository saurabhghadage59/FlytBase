"""Shared enums, types, and validators for Sentinel data contracts."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from enum import Enum
from typing import Annotated

from pydantic import AfterValidator

from sentinel.app.config import ZoneId


SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{1,127}$")


def validate_timezone_aware_utc(value: datetime) -> datetime:
    """Validate that a datetime is timezone-aware and normalize it to UTC.

    Args:
        value: Parsed datetime value.

    Returns:
        The same instant normalized to UTC.

    Raises:
        ValueError: If ``value`` has no timezone info or UTC offset.
    """
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(
            "Timestamp must be timezone-aware (include 'Z' or a UTC offset)."
        )
    return value.astimezone(timezone.utc)


def validate_safe_identifier(value: str) -> str:
    """Validate that an entity identifier contains only safe characters.

    Args:
        value: Identifier string (e.g., frame ID, telemetry ID).

    Returns:
        Stripped identifier string.

    Raises:
        ValueError: If the identifier is empty or contains disallowed characters.
    """
    cleaned = value.strip()
    if not SAFE_ID_PATTERN.match(cleaned):
        raise ValueError(
            "Identifier must be 2-128 chars using letters, digits, '.', '_', ':', or '-'."
        )
    return cleaned


TimezoneAwareDatetime = Annotated[datetime, AfterValidator(validate_timezone_aware_utc)]
SafeIdentifier = Annotated[str, AfterValidator(validate_safe_identifier)]


class ObjectCategory(str, Enum):
    """High-level detected object categories without claiming personal identity."""

    PERSON = "person"
    VEHICLE = "vehicle"
    DRONE = "drone"
    ANIMAL = "animal"
    UNKNOWN = "unknown"


class SourceType(str, Enum):
    """Origin modality of a frame or observation record."""

    SYNTHETIC = "synthetic"
    VIDEO_FRAME = "video_frame"
    LIVE_STREAM = "live_stream"


class TelemetryStatus(str, Enum):
    """Availability state of telemetry linked to a frame or observation."""

    PRESENT = "present"
    PARTIAL = "partial"
    MISSING = "missing"


class ObservationQuality(str, Enum):
    """Data-completeness indicator for an observation record."""

    COMPLETE = "complete"
    INCOMPLETE = "incomplete"
    CONFLICTING = "conflicting"


class EventStatus(str, Enum):
    """Event lifecycle states for Stage 2 temporal intelligence.

    Primary Stage 2 directed lifecycle:
        ``OBSERVED -> MONITORING -> ESCALATED -> RESOLVED -> ARCHIVED``

    ``OPEN`` and ``CLOSED`` are retained for backward compatibility with
    Stage 1 schema fixtures.
    """

    OBSERVED = "observed"
    MONITORING = "monitoring"
    ESCALATED = "escalated"
    RESOLVED = "resolved"
    ARCHIVED = "archived"
    # Legacy Stage 1 aliases retained for backward compatibility
    OPEN = "open"
    CLOSED = "closed"


class AlertSeverity(str, Enum):
    """Placeholder severity levels for future Stage 2 alerts."""

    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class AlertStatus(str, Enum):
    """Placeholder review states for future Stage 2 alerts."""

    ACTIVE = "active"
    ACKNOWLEDGED = "acknowledged"
    DISMISSED = "dismissed"
    RESOLVED = "resolved"


__all__ = [
    "AlertSeverity",
    "AlertStatus",
    "EventStatus",
    "ObjectCategory",
    "ObservationQuality",
    "SafeIdentifier",
    "SourceType",
    "TelemetryStatus",
    "TimezoneAwareDatetime",
    "ZoneId",
    "validate_safe_identifier",
    "validate_timezone_aware_utc",
]
