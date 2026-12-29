"""Thread-safe live pipeline stage progress tracker."""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any

PIPELINE_STAGES: tuple[str, ...] = (
    "ingest",
    "frames",
    "detection",
    "description",
    "memory",
    "scoring",
    "alert",
)


class StageTracker:
    """Tracks real-time stage status for active and completed processing runs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._runs: dict[str, dict[str, Any]] = {}

    def start_run(self, run_id: str, source_name: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._runs[run_id] = {
                "run_id": run_id,
                "source_name": source_name,
                "status": "running",
                "started_at": now,
                "updated_at": now,
                "error": None,
                "result": None,
                "stages": {
                    stage: {"status": "pending", "detail": ""} for stage in PIPELINE_STAGES
                },
            }

    def set_stage(self, run_id: str, stage: str, status: str, detail: str = "") -> None:
        with self._lock:
            run = self._runs.get(run_id)
            if not run:
                return
            run["stages"][stage] = {"status": status, "detail": detail}
            run["updated_at"] = datetime.now(timezone.utc).isoformat()

    def finish_run(
        self, run_id: str, status: str, *, result: dict[str, Any] | None = None, error: str | None = None
    ) -> None:
        with self._lock:
            run = self._runs.get(run_id)
            if not run:
                return
            run["status"] = status
            run["result"] = result
            run["error"] = error
            run["updated_at"] = datetime.now(timezone.utc).isoformat()

    def get(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            data = self._runs.get(run_id)
            return dict(data) if data else None

    def list_runs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(v) for v in self._runs.values()]
