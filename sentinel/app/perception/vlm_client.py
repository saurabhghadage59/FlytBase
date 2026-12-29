"""Cached, API-optional Vision-Language Model (VLM) frame describer.

Reads credentials strictly from environment variables:
- ``SENTINEL_VLM_API_KEY``
- ``SENTINEL_VLM_MODEL`` (default: ``gpt-4o-mini``)
- ``SENTINEL_VLM_BASE_URL`` (default: ``https://api.openai.com/v1``)

When no API key is configured, returns an explicit cached/fallback validated
JSON result indicating ``source="no_key_fallback"`` without guessing make,
model, colour, or identity. The demo runs cleanly without any API key.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import requests
from pydantic import BaseModel, ConfigDict, Field

from sentinel.app.config import PROJECT_ROOT
from dotenv import load_dotenv

logger = logging.getLogger("sentinel.perception.vlm_client")


class VLMFrameDescription(BaseModel):
    """Validated JSON schema returned by the VLM describer."""

    model_config = ConfigDict(extra="forbid")

    colour: str | None = Field(
        default=None, description="Visible coarse colour if clearly discernible; else null."
    )
    vehicle_type: str | None = Field(
        default=None, description="Coarse vehicle type (sedan/truck/van/bus) if clear; NEVER guess make/model."
    )
    activity: str = Field(
        default="unclear",
        description="Brief factual observed activity (e.g., walking, parked, unknown).",
    )
    current_action: str = Field(
        default="unknown",
        description="Current observed action of the person or vehicle; 'unknown' if unclear.",
    )
    make_or_model: str = Field(
        default="unknown",
        description="Always 'unknown' unless unmistakably legible.",
    )
    one_line_observation: str = Field(
        default="",
        max_length=240,
        description="Concise single-sentence visual observation.",
    )
    notes: str = Field(default="", max_length=500)
    source: str = Field(default="no_key_fallback")


class CachedVLMClient:
    """OpenAI-compatible Vision-Language client with persistent JSON caching."""

    def __init__(
        self,
        *,
        cache_path: Path | None = None,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout_seconds: int = 20,
    ) -> None:
        load_dotenv(PROJECT_ROOT / ".env", override=False)
        self.cache_path = cache_path or (PROJECT_ROOT / "data" / "processing" / "vlm_cache.json")
        self.api_key = api_key if api_key is not None else os.getenv("SENTINEL_VLM_API_KEY", "").strip()
        self.model = model or os.getenv("SENTINEL_VLM_MODEL", "gpt-4o-mini").strip()
        self.base_url = (
            base_url or os.getenv("SENTINEL_VLM_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._cache: dict[str, dict[str, Any]] = self._load_cache()

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if not self.cache_path.is_file():
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._cache, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def _image_key(image_path: Path, model: str) -> str:
        digest = hashlib.sha256(image_path.read_bytes()).hexdigest()[:16]
        return f"{model}:{digest}"

    def describe_frame(
        self,
        image_path: Path | str,
        *,
        detected_classes: list[str] | None = None,
    ) -> VLMFrameDescription:
        """Describe a frame image as validated JSON, using cache or no-key fallback."""
        path = Path(image_path)
        if not path.is_file():
            return VLMFrameDescription(
                activity="unavailable",
                notes="Image file not found on disk.",
                source="missing_image",
            )

        key = self._image_key(path, self.model)
        if key in self._cache:
            return VLMFrameDescription.model_validate(self._cache[key])

        if not self.api_key:
            classes_note = (
                f"Detected classes from detector: {', '.join(sorted(set(detected_classes)))}."
                if detected_classes
                else "No VLM API key configured."
            )
            result = VLMFrameDescription(
                colour=None,
                vehicle_type=None,
                activity="unclassified_without_vlm_key",
                make_or_model="unknown",
                one_line_observation=f"Detected {', '.join(sorted(set(detected_classes)))}; VLM API key not set."
                if detected_classes
                else "VLM API key not set.",
                notes=f"{classes_note} Set SENTINEL_VLM_API_KEY to enable visual attribute description.",
                source="no_key_fallback",
            )
            return result

        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        prompt = (
            "Return ONLY a JSON object with keys: colour (string or 'unknown' if unclear), "
            "vehicle_type (object or vehicle type string, or 'unknown' if unclear), "
            "make_or_model (visible make/model ONLY if clearly legible, else 'unknown'), "
            "current_action (brief factual action such as walking, standing, driving, parked, or 'unknown'), "
            "activity (same brief action string), "
            "one_line_observation (one concise sentence), notes (short string). "
            "Do NOT use face recognition and NEVER guess make, model, license plate, or personal identity."
        )
        try:
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                                },
                            ],
                        }
                    ],
                },
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            parsed["source"] = f"vlm:{self.model}"
            result = VLMFrameDescription.model_validate(parsed)
            self._cache[key] = result.model_dump()
            self._save_cache()
            return result
        except Exception as exc:
            logger.warning("VLM API call failed (%s); returning safe fallback.", exc)
            return VLMFrameDescription(
                activity="vlm_unavailable",
                one_line_observation=f"VLM call failed ({type(exc).__name__}); detection unaffected.",
                notes=f"VLM call failed safely: {type(exc).__name__}",
                source="error_fallback",
            )
