"""Safe JSON dataset loader for Sentinel ingestion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class DatasetLoader:
    """Loads structured JSON array datasets from disk with validation checks."""

    @staticmethod
    def load_json_array(file_path: Path | str) -> list[Any]:
        """Read a JSON file and ensure its top-level value is a list.

        Args:
            file_path: Path to a JSON file containing an array of records.

        Returns:
            List of raw decoded record objects.

        Raises:
            FileNotFoundError: If the target file does not exist.
            ValueError: If the file cannot be decoded as a JSON array.
        """
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {path.name}")

        raw_text = path.read_text(encoding="utf-8")
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {path.name}: {exc.msg}") from exc

        if not isinstance(payload, list):
            raise ValueError(
                f"Expected top-level JSON array in {path.name}, got {type(payload).__name__}."
            )
        return payload
