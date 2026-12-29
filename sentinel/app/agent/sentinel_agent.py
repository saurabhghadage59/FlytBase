"""Read-only Sentinel analyst agent with frame-ID citations and no-key fallback.

Uses read-only SQLite query tools. Never decides alerts, never invents missing
facts, and explicitly states when the stored data does not contain an answer.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from sentinel.app.dashboard.services.query_service import DashboardQueryService

logger = logging.getLogger("sentinel.agent")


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
    """Return a single factual sentence summarizing the active video run."""
    vkpis = service.get_video_summary_kpis()
    kpis = service.get_kpis()
    if not vkpis["has_video_data"]:
        return (
            f"No real video run is loaded in this database; {kpis['total_frames']} "
            f"simulated frame(s) produced {kpis['total_events']} event(s) and "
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
        self.service = DashboardQueryService(db_path)
        self.llm_api_key = os.getenv("SENTINEL_LLM_API_KEY", "").strip()
        self.llm_model = os.getenv("SENTINEL_LLM_MODEL", "gpt-4o-mini").strip()

    def ask(self, question: str) -> AgentAnswer:
        """Answer a natural-language question strictly from read-only DB tools."""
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
