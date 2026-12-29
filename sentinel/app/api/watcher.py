"""Optional background folder watcher for new video files in ``data/samples/``."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path

from sentinel.app.perception.video_validator import SUPPORTED_VIDEO_EXTENSIONS

logger = logging.getLogger("sentinel.api.watcher")


class SampleFolderWatcher:
    """Polls ``watch_dir`` for new supported video files and invokes ``on_new_file``."""

    def __init__(
        self,
        watch_dir: Path,
        on_new_file: Callable[[Path], None],
        poll_interval_seconds: float = 5.0,
    ) -> None:
        self.watch_dir = Path(watch_dir)
        self.on_new_file = on_new_file
        self.poll_interval_seconds = poll_interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._seen: set[str] = set()

    def _scan_once(self) -> None:
        if not self.watch_dir.is_dir():
            return
        for entry in sorted(self.watch_dir.iterdir()):
            if not entry.is_file():
                continue
            if entry.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
                continue
            key = str(entry.resolve())
            if key in self._seen:
                continue
            self._seen.add(key)
            logger.info("Watcher detected new sample video: %s", entry.name)
            try:
                self.on_new_file(entry)
            except Exception:
                logger.exception("Watcher failed processing %s", entry.name)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._scan_once()
            self._stop.wait(self.poll_interval_seconds)

    def start(self) -> None:
        """Seed existing files so only newly added files trigger automatically."""
        if self._thread is not None and self._thread.is_alive():
            return
        self.watch_dir.mkdir(parents=True, exist_ok=True)
        for entry in self.watch_dir.iterdir():
            if entry.is_file() and entry.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS:
                self._seen.add(str(entry.resolve()))
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="sentinel-watcher")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
