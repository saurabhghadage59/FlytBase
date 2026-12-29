"""Read-only Sentinel analyst agent with frame-ID citations and no-key fallback.

Uses read-only SQLite query tools. Never decides alerts, never invents missing
facts, and explicitly states when the stored data does not contain an answer.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from sentinel.app.config import PROJECT_ROOT
from sentinel.app.dashboard.services.query_service import DashboardQueryService

logger = logging.getLogger("sentinel.agent")

TIME_RANGE_RE = re.compile(
    r"(?:between|from)\s+(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?\s+"
    r"(?:and|to|-)\s+(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?",
    re.IGNORECASE,
)


def _to_24h_hhmm(hour_str: str, min_str: str | None, meridiem: str | None) -> str:
    h = int(hour_str)
    m = int(min_str or 0)
    if meridiem:
        mer = meridiem.lower().replace(".", "")
        if mer == "pm" and h < 12:
            h += 12
        elif mer == "am" and h == 12:
            h = 0
    h = max(0, min(23, h))
    m = max(0, min(59, m))
    return f"{h:02d}:{m:02d}"


def _parse_time_range(question: str) -> tuple[str, str] | None:
    match = TIME_RANGE_RE.search(question)
    if not match:
        return None
    start_hm = _to_24h_hhmm(match.group(1), match.group(2), match.group(3))
    end_hm = _to_24h_hhmm(match.group(4), match.group(5), match.group(6))
    return start_hm, end_hm


def _extract_hhmm_from_iso(ts: str) -> str:
    # ISO format: YYYY-MM-DDTHH:MM:SS...
    if "T" in ts and len(ts.split("T", 1)[1]) >= 5:
        return ts.split("T", 1)[1][:5]
    return ""


class AgentAnswer(BaseModel):
    """Structured grounded answer citing actual frame IDs."""

    question: str
    answer: str
    cited_frame_ids: list[str] = Field(default_factory=list)
    cited_event_ids: list[str] = Field(default_factory=list)
    cited_alert_ids: list[str] = Field(default_factory=list)
    data_available: bool = True
    mode: str = "deterministic_readonly_tools"


def summarize_video_one_sentence(service: DashboardQueryService) -> str:
    """Return a factual summary built strictly from logged events in SQLite."""
    vkpis = service.get_video_summary_kpis()
    kpis = service.get_kpis()
    events = service.list_events()
    if events:
        stories = [str(e.get("summary") or "").strip() for e in events[:3] if e.get("summary")]
        extra = f" (+{len(events) - 3} more event(s))" if len(events) > 3 else ""
        story_text = " ".join(stories) + extra
        frame_cnt = vkpis["frames_processed"] if vkpis["has_video_data"] else kpis["total_frames"]
        frame_label = "sampled frame(s)" if vkpis["has_video_data"] else "simulated frame(s)"
        return (
            f"Logged {kpis['total_events']} event(s) and {kpis['total_alerts']} alert(s) "
            f"across {frame_cnt} {frame_label}: {story_text}"
        )
    if not vkpis["has_video_data"]:
        return (
            f"No real video run is loaded in this database; {kpis['total_frames']} "
            f"frame(s) produced {kpis['total_events']} event(s) and "
            f"{kpis['total_alerts']} alert(s)."
        )
    parts = [f"{cnt} {cls}" for cls, cnt in vkpis["class_counts"].items()]
    classes_str = ", ".join(parts) if parts else "zero supported objects"
    latest = vkpis["latest_run"]
    return (
        f"Processed {vkpis['videos_processed']} video(s) ({vkpis['frames_processed']} sampled "
        f"frame(s) on {latest['execution_device']}) detecting {vkpis['detection_instances']} "
        f"instance(s) ({classes_str}) across {kpis['total_events']} event(s) with "
        f"{kpis['total_alerts']} alert(s) under existing rules."
    )


def recommend_action_for_alert(alert: dict[str, Any]) -> str:
    """Return a concise grounded recommended action for a single alert."""
    stored = alert.get("recommended_action")
    if stored:
        return str(stored)
    sev = str(alert.get("severity") or "").upper()
    if sev in {"HIGH", "CRITICAL"}:
        return "Immediate human review of supporting annotated frames and zone feed."
    if sev == "MEDIUM":
        return "Review evidence bundle and verify context against operating schedule."
    return "Acknowledge evidence limitation or log for routine audit."


class SentinelAnalystAgent:
    """Read-only conversational analyst over Sentinel's SQLite index."""

    def __init__(self, db_path: Path | str) -> None:
        load_dotenv(PROJECT_ROOT / ".env", override=False)
        self.service = DashboardQueryService(db_path)
        self.llm_api_key = os.getenv("SENTINEL_LLM_API_KEY", "").strip()
        self.llm_model = os.getenv("SENTINEL_LLM_MODEL", "gpt-4o-mini").strip()
        self.llm_base_url = os.getenv(
            "SENTINEL_LLM_BASE_URL", "https://api.openai.com/v1"
        ).rstrip("/")
        self.cache_path = PROJECT_ROOT / "data" / "processing" / "llm_cache.json"

    def _narrate_with_optional_llm(self, question: str, evidence: AgentAnswer) -> AgentAnswer:
        """Turn retrieved structured evidence into a clear explanation if LLM key is set.

        Never decides alerts and never invents timestamps, IDs, or identities.
        Falls back cleanly to deterministic ``evidence.answer`` when no key is set.
        """
        if not self.llm_api_key or not evidence.data_available:
            return evidence

        cache_key = hashlib.sha256(
            f"{self.llm_model}:{question}:{evidence.answer}:{evidence.cited_frame_ids}".encode()
        ).hexdigest()[:16]
        cache: dict[str, str] = {}
        if self.cache_path.is_file():
            try:
                cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                cache = {}
        if cache_key in cache:
            return evidence.model_copy(
                update={"answer": cache[cache_key], "mode": f"llm_cached:{self.llm_model}"}
            )

        prompt = (
            "You are Sentinel's read-only security analyst. Rewrite the retrieved factual "
            "evidence below into a clear, concise 1-3 sentence answer. STRICT RULES: "
            "Use ONLY the provided facts and frame/event/alert IDs. NEVER invent timestamps, "
            "observations, identities, or rules.\n\n"
            f"Question: {question}\n"
            f"Retrieved summary: {evidence.answer}\n"
            f"Cited frames: {evidence.cited_frame_ids}\n"
            f"Cited events: {evidence.cited_event_ids}\n"
            f"Cited alerts: {evidence.cited_alert_ids}\n"
        )
        try:
            resp = requests.post(
                f"{self.llm_base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.llm_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.llm_model,
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=15,
            )
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"].strip()
            if text:
                cache[cache_key] = text
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_text(
                    json.dumps(cache, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
                return evidence.model_copy(
                    update={"answer": text, "mode": f"llm:{self.llm_model}"}
                )
        except Exception as exc:
            logger.warning("Optional LLM narration failed (%s); using deterministic output.", exc)
        return evidence

    def ask(self, question: str) -> AgentAnswer:
        """Answer a natural-language question strictly from read-only DB tools."""
        raw_ans = self._ask_deterministic(question)
        return self._narrate_with_optional_llm(question, raw_ans)

    def _ask_deterministic(self, question: str) -> AgentAnswer:
        q = question.strip()
        ql = q.lower()
        ok, msg = self.service.health_check()
        if not ok:
            return AgentAnswer(
                question=q,
                answer=f"Database is unavailable ({msg}).",
                data_available=False,
            )

        # Match explicit frame/event/alert lookups first
        frame_match = re.search(r"\b(VID-[A-Z0-9]+-F\d+|FRM-\d+)\b", q, re.IGNORECASE)
        if frame_match:
            fid = frame_match.group(1).upper()
            frames = self.service.list_frames(text_search=fid)
            if not frames:
                return AgentAnswer(
                    question=q,
                    answer=f"The data does not contain frame ID '{fid}'.",
                    data_available=False,
                )
            f = frames[0]
            return AgentAnswer(
                question=q,
                answer=(
                    f"Frame {f['frame_id']} ({f['timestamp']}) in zone '{f['zone']}' recorded "
                    f"category={f['object_category'] or 'unclassified'}, activity='{f['activity']}', "
                    f"telemetry={f['telemetry_status']}. Description: {f['description']}"
                ),
                cited_frame_ids=[f["frame_id"]],
                cited_event_ids=[f["event_id"]] if f.get("event_id") else [],
            )

        # Time-range query (e.g., "show me all trucks between 12:00 and 12:30" or "summary from 12:00 to 1:00 p.m.")
        time_range = _parse_time_range(q)
        if time_range is not None:
            start_hm, end_hm = time_range
            all_frames = self.service.list_frames()
            in_window = [
                f for f in all_frames
                if start_hm <= _extract_hhmm_from_iso(str(f.get("timestamp", ""))) <= end_hm
            ]
            # Optional object filter inside the time window
            obj_kw = next(
                (w for w in ("truck", "car", "bicycle", "bus", "motorcycle", "person", "vehicle") if w in ql),
                None,
            )
            if obj_kw:
                in_window = [
                    f for f in in_window
                    if obj_kw in (f.get("description") or "").lower()
                    or obj_kw == (f.get("object_category") or "").lower()
                    or (obj_kw == "truck" and (f.get("object_category") or "").lower() == "vehicle" and "truck" in (f.get("description") or "").lower())
                ]
            if not in_window:
                return AgentAnswer(
                    question=q,
                    answer=(
                        f"The stored index does not show any "
                        f"{obj_kw + ' ' if obj_kw else ''}frames between {start_hm} and {end_hm} UTC."
                    ),
                    data_available=False,
                )
            fids = [f["frame_id"] for f in in_window]
            ev_ids = list(dict.fromkeys(f["event_id"] for f in in_window if f.get("event_id")))
            return AgentAnswer(
                question=q,
                answer=(
                    f"Between {start_hm} and {end_hm} UTC, found {len(in_window)} indexed "
                    f"{obj_kw + ' ' if obj_kw else ''}frame(s): {', '.join(fids[:8])}."
                ),
                cited_frame_ids=fids[:12],
                cited_event_ids=ev_ids[:8],
            )

        # Follow-up colour / visual attribute question
        if "colour" in ql or "color" in ql:
            target_kw = next(
                (w for w in ("truck", "car", "sedan", "van", "vehicle", "person") if w in ql),
                "",
            )
            all_frames = self.service.list_frames(text_search=target_kw or None)
            colour_tokens = ("blue", "red", "white", "black", "dark", "silver", "green", "yellow", "light-colored")
            matched = []
            for f in all_frames:
                desc_l = (f.get("description") or "").lower()
                found_c = [c for c in colour_tokens if c in desc_l]
                if found_c:
                    matched.append((f["frame_id"], found_c[0], f["description"]))
            if matched:
                fids = [m[0] for m in matched]
                colours = sorted({m[1] for m in matched})
                return AgentAnswer(
                    question=q,
                    answer=(
                        f"Stored frame descriptions mention colour(s) {', '.join(colours)} "
                        f"(e.g., {matched[0][0]}: '{matched[0][2]}')."
                    ),
                    cited_frame_ids=fids[:10],
                )
            return AgentAnswer(
                question=q,
                answer=(
                    "The stored observations do not specify a colour for that object "
                    "(requires descriptive text or VLM attribute output with SENTINEL_VLM_API_KEY)."
                ),
                data_available=False,
            )

        # Person detections / sightings
        if "person" in ql or "people" in ql:
            res = self.service.run_video_analyst_query("video_person_detections")
            rows = res.get("rows") or []
            if rows:
                fids = list(dict.fromkeys(r["frame_id"] for r in rows))
                return AgentAnswer(
                    question=q,
                    answer=(
                        f"Found {len(rows)} person detection instance(s) across frames "
                        f"{', '.join(fids[:8])}. Note: counts are per-frame detection instances, "
                        "not unique tracked individuals."
                    ),
                    cited_frame_ids=fids,
                )
            # Fall back to frames table (synthetic dataset)
            frames = self.service.list_frames(categories=["person"])
            if not frames:
                return AgentAnswer(
                    question=q,
                    answer="The data does not show any person detections or observations.",
                    data_available=False,
                )
            fids = [f["frame_id"] for f in frames]
            return AgentAnswer(
                question=q,
                answer=(
                    f"Found {len(frames)} frame observation(s) categorized as 'person' "
                    f"(e.g., {', '.join(fids[:6])})."
                ),
                cited_frame_ids=fids[:10],
            )

        # Vehicle / truck / car / bicycle queries
        if any(w in ql for w in ("truck", "car", "vehicle", "bicycle", "bus", "motorcycle")):
            for kw in ("truck", "car", "bicycle", "bus", "motorcycle"):
                if kw in ql:
                    res = self.service.run_video_analyst_query("video_all_detections")
                    matches = [r for r in (res.get("rows") or []) if r.get("class_name") == kw]
                    if matches:
                        fids = list(dict.fromkeys(r["frame_id"] for r in matches))
                        return AgentAnswer(
                            question=q,
                            answer=f"Found {len(matches)} '{kw}' detection instance(s) in frames: {', '.join(fids[:8])}.",
                            cited_frame_ids=fids,
                        )
                    text_frames = self.service.list_frames(text_search=kw)
                    if text_frames:
                        fids = [f["frame_id"] for f in text_frames]
                        return AgentAnswer(
                            question=q,
                            answer=f"Found {len(text_frames)} stored frame(s) mentioning '{kw}': {', '.join(fids[:8])}.",
                            cited_frame_ids=fids[:10],
                        )
                    return AgentAnswer(
                        question=q,
                        answer=f"The stored data does not show any '{kw}' detections or descriptions.",
                        data_available=False,
                    )
            res = self.service.run_video_analyst_query("video_vehicle_detections")
            rows = res.get("rows") or []
            if rows:
                fids = list(dict.fromkeys(r["frame_id"] for r in rows))
                return AgentAnswer(
                    question=q,
                    answer=f"Found {len(rows)} vehicle detection instance(s) across frames: {', '.join(fids[:8])}.",
                    cited_frame_ids=fids,
                )
            frames = self.service.list_frames(categories=["vehicle"])
            if not frames:
                return AgentAnswer(
                    question=q,
                    answer="The data does not show any vehicle observations.",
                    data_available=False,
                )
            fids = [f["frame_id"] for f in frames]
            return AgentAnswer(
                question=q,
                answer=f"Found {len(frames)} vehicle-category frame observation(s) (e.g., {', '.join(fids[:8])}).",
                cited_frame_ids=fids[:10],
            )

        # Alerts / midnight / restricted / highest SPS
        if "alert" in ql or "high" in ql or "sps" in ql:
            alerts = self.service.list_alerts()
            if "alert" in ql and not alerts:
                return AgentAnswer(
                    question=q,
                    answer="No alerts were raised in this database under the existing deterministic rules.",
                    data_available=True,
                )
            if "alert" in ql:
                a_ids = [a["alert_id"] for a in alerts[:6]]
                f_ids = list(
                    dict.fromkeys(
                        fid for a in alerts[:6] for fid in (a.get("evidence_frame_ids") or [])
                    )
                )
                return AgentAnswer(
                    question=q,
                    answer=(
                        f"Found {len(alerts)} alert(s). Top alerts: {', '.join(a_ids)}. "
                        f"First alert ({alerts[0]['alert_id']}): {alerts[0]['rationale']}"
                    ),
                    cited_alert_ids=a_ids,
                    cited_frame_ids=f_ids[:10],
                )
            res = self.service.run_structured_analyst_query("highest_sps")
            rows = res.get("rows") or []
            if not rows:
                return AgentAnswer(
                    question=q,
                    answer="The database does not contain any scored events.",
                    data_available=False,
                )
            top = rows[0]
            return AgentAnswer(
                question=q,
                answer=(
                    f"Highest SPS event is {top['event_id']} in '{top['zone']}' "
                    f"(SPS={top['sps']} / norm={float(top['sps'])/100:.2f}, "
                    f"ECS={top['ecs']} / norm={float(top['ecs'])/100:.2f}, band={top['severity_band']})."
                ),
                cited_event_ids=[r["event_id"] for r in rows[:5]],
            )

        if "midnight" in ql or "gate" in ql:
            res = self.service.run_structured_analyst_query("main_gate_after_midnight")
            rows = res.get("rows") or []
            if not rows:
                return AgentAnswer(
                    question=q,
                    answer="The data does not show any main_gate observations after midnight (00:00-05:59 UTC).",
                    data_available=False,
                )
            fids = [r["frame_id"] for r in rows]
            return AgentAnswer(
                question=q,
                answer=f"Found {len(rows)} main_gate observation(s) after midnight: {', '.join(fids[:8])}.",
                cited_frame_ids=fids,
            )

        if "summary" in ql or "what" in ql or "detect" in ql:
            summary = summarize_video_one_sentence(self.service)
            vf = self.service.list_video_frames_with_detections(only_with_detections=True)
            fids = [f["frame_id"] for f in vf[:8]]
            return AgentAnswer(
                question=q,
                answer=summary,
                cited_frame_ids=fids,
            )

        return AgentAnswer(
            question=q,
            answer=(
                "The stored data could not answer that query directly with read-only tools. "
                "Try asking about: detections summary, person/vehicle/truck/car/bicycle, "
                "alerts, highest SPS, main gate after midnight, or a specific Frame ID."
            ),
            data_available=False,
        )
