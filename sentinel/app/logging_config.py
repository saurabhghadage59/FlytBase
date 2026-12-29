"""Structured logging configuration for Sentinel."""

from __future__ import annotations

import logging
import sys


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure root package logging with a deterministic console format.

    Args:
        level: Standard Python logging level name (e.g., ``DEBUG``, ``INFO``).

    Returns:
        Configured ``sentinel`` logger instance.

    Raises:
        ValueError: If ``level`` is not a recognized logging level name.
    """
    normalized_level = level.strip().upper()
    if normalized_level not in logging.getLevelNamesMapping():
        raise ValueError(f"Unsupported logging level: {level!r}")

    logger = logging.getLogger("sentinel")
    logger.setLevel(logging.getLevelNamesMapping()[normalized_level])

    if not logger.handlers:
        handler = logging.StreamHandler(stream=sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S%z",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    logger.propagate = False
    return logger
