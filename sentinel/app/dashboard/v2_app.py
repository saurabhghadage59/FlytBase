"""Sentinel Focused 3-Page Dashboard (Overview, Investigate, Ask Sentinel).

Launch:
    streamlit run sentinel/app/dashboard/v2_app.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pandas as pd
import streamlit as st

from sentinel.app.agent import (
    SentinelAnalystAgent,
    recommend_action_for_alert,
    summarize_video_one_sentence,
)
from sentinel.app.config import PROJECT_ROOT, load_settings
from sentinel.app.dashboard.components.charts import (
    chart_detections_over_time,
    chart_factor_contributions,
    chart_severity_distribution,
)
from sentinel.app.dashboard.components.ui import (
    render_kpi_card,
    render_score_distinction_cards,
    render_section_title,
    render_source_banner,
)
from sentinel.app.dashboard.services.query_service import DashboardQueryService
from sentinel.app.dashboard.styles import SOC_COLORS, inject_soc_theme
from sentinel.app.perception import DetectorConfig, FrameExtractionConfig
from sentinel.app.perception.integration import VideoIntelligencePipeline
from sentinel.app.schemas import ZoneId
from sentinel.app.storage import DatabaseManager


def _sources() -> dict[str, Path]:
    settings = load_settings()
    real_db = PROJECT_ROOT / "data" / "processing" / "real_video_experiment.db"
    out: dict[str, Path] = {}
    if real_db.is_file():
        out["Real Video Experiment (YOLO11n)"] = real_db
    out["Synthetic Regression Dataset"] = settings.database_path
    return out


def _render_overview(service: DashboardQueryService) -> None:
    st.title("Overview")
    one_liner = summarize_video_one_sentence(service)
    st.markdown(f'<div class="soc-summary-box">{one_liner}</div>', unsafe_allow_html=True)

    kpis = service.get_kpis()
    vkpis = service.get_video_summary_kpis()
    cols = st.columns(4)
    with cols[0]:
        render_kpi_card("Frames", vkpis["frames_processed"] if vkpis["has_video_data"] else kpis["total_frames"])
    with cols[1]:
        render_kpi_card("Detections / Obs", vkpis["detection_instances"] if vkpis["has_video_data"] else kpis["total_observations"], SOC_COLORS["info"])
    with cols[2]:
        render_kpi_card("Events", kpis["total_events"], SOC_COLORS["accent"])
    with cols[3]:
        render_kpi_card("Alerts", kpis["total_alerts"], SOC_COLORS["high"] if kpis["high_severity_alerts"] else SOC_COLORS["normal"])

    events = service.list_events()
    vf = service.list_video_frames_with_detections()
    c1, c2 = st.columns(2)
    with c1:
        if vf:
            st.plotly_chart(chart_detections_over_time(vf), width="stretch")
        else:
            st.plotly_chart(chart_severity_distribution(events), width="stretch")
    with c2:
        st.plotly_chart(chart_severity_distribution(events), width="stretch")

    render_section_title("Alerts & Recommended Actions")
    alerts = service.list_alerts()
    if alerts:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Alert ID": a["alert_id"],
                        "Rule": a["rule_id"],
                        "Severity": str(a["severity"]).upper(),
                        "SPS (0-1)": round(float(a["sps"]) / 100.0, 2) if a["sps"] is not None else None,
                        "ECS (0-1)": round(float(a["ecs"]) / 100.0, 2) if a["ecs"] is not None else None,
                        "Recommended Action": recommend_action_for_alert(a),
                    }
                    for a in alerts[:10]
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No alerts raised under existing rules for this dataset.")

    render_section_title("Upload Video or Try Sample Scenarios")
    uploaded = st.file_uploader("Upload MP4/AVI/MOV video (simulated telemetry attached)", type=["mp4", "avi", "mov", "mkv"])
    u1, u2, u3 = st.columns(3)
    with u1:
        interval = st.number_input("Frame interval (s)", 0.5, 10.0, 2.0, 0.5)
    with u2:
        zone_str = st.selectbox("Zone (simulated telemetry)", [z.value for z in ZoneId], index=1)
    with u3:
        track = st.checkbox("Enable YOLO11n tracking", value=False)
    if uploaded is not None and st.button("Process Uploaded Video", type="primary"):
        if uploaded.size > 50 * 1024 * 1024:
            st.error("File exceeds 50 MB limit.")
        else:
            with tempfile.NamedTemporaryFile(suffix=Path(uploaded.name).suffix, delete=False) as tmp:
                tmp.write(uploaded.getbuffer())
                tmp_path = Path(tmp.name)
            try:
                with st.spinner("Extracting frames, running YOLO11n, and scoring..."):
                    pipe = VideoIntelligencePipeline(
                        DatabaseManager(service.db_path),
                        data_root=PROJECT_ROOT / "data",
                        detector_config=DetectorConfig(enable_tracking=track),
                        extraction_config=FrameExtractionConfig(sampling_interval_seconds=float(interval), max_frames=30),
                    )
                    res = pipe.process_video_end_to_end(tmp_path, original_filename=uploaded.name, zone=ZoneId(zone_str))
                st.success(f"Run `{res.processing.processing_id}`: {res.processing.total_processed_frames} frames, {res.processing.total_detection_instances} detections.")
                st.rerun()
            finally:
                tmp_path.unlink(missing_ok=True)


def _render_investigate(service: DashboardQueryService) -> None:
    st.title("Investigate")
    render_score_distinction_cards()

    search = st.text_input("Search frame ID / description / activity", placeholder="e.g., truck, person, FRM-0001")
    zones = st.multiselect("Filter by zone", service.get_zone_options(), default=[])
    frames = service.list_frames(zones=zones or None, text_search=search or None)
    st.write(f"Showing **{len(frames)}** frame(s).")
    if frames:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Frame ID": f["frame_id"],
                        "Timestamp": f["timestamp"],
                        "Zone": f["zone"],
                        "Category": f["object_category"] or "unclassified",
                        "Activity": f["activity"],
                        "Event ID": f["event_id"] or "—",
                        "Description": f["description"],
                    }
                    for f in frames[:50]
                ]
            ),
            width="stretch",
            hide_index=True,
        )

    vf = service.list_video_frames_with_detections(only_with_detections=True)
    if vf:
        render_section_title("Annotated Visual Frames & Bounding Boxes")
        fid = st.selectbox("Select video frame", [f["frame_id"] for f in vf])
        sel = next(f for f in vf if f["frame_id"] == fid)
        c1, c2 = st.columns(2)
        with c1:
            if sel.get("original_path") and Path(sel["original_path"]).is_file():
                st.image(sel["original_path"], caption="Original frame", width="stretch")
        with c2:
            if sel.get("annotated_path") and Path(sel["annotated_path"]).is_file():
                st.image(sel["annotated_path"], caption="Annotated YOLO11n frame", width="stretch")
        if sel["detections"]:
            st.dataframe(pd.DataFrame(sel["detections"]), width="stretch", hide_index=True)

    alerts = service.list_alerts()
    if alerts:
        render_section_title("Alert Rule & Score Breakdown")
        aid = st.selectbox("Inspect alert", [a["alert_id"] for a in alerts])
        detail = service.get_alert_detail(aid)
        if detail and detail.get("evidence_bundle"):
            b = detail["evidence_bundle"]
            st.write(f"**Rule fired:** `{detail['rule_id']}` | **SPS:** `{detail['sps']}` (`{detail['sps']/100:.2f}`) | **ECS:** `{detail['ecs']}` (`{detail['ecs']/100:.2f}`)")
            c1, c2 = st.columns(2)
            with c1:
                if b.get("sps_breakdown", {}).get("contributions"):
                    st.plotly_chart(chart_factor_contributions("SPS Breakdown", b["sps_breakdown"]["contributions"], SOC_COLORS["elevated"]), width="stretch")
            with c2:
                if b.get("ecs_breakdown", {}).get("contributions"):
                    st.plotly_chart(chart_factor_contributions("ECS Breakdown", b["ecs_breakdown"]["contributions"], SOC_COLORS["info"]), width="stretch")


def _render_ask_sentinel(db_path: Path) -> None:
    st.title("Ask Sentinel")
    st.caption("Read-only query agent. Every answer cites stored frame IDs and states when data is absent.")
    agent = SentinelAnalystAgent(db_path)

    if "sentinel_chat" not in st.session_state:
        st.session_state["sentinel_chat"] = []

    for msg in st.session_state["sentinel_chat"]:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    prompt = st.chat_input("Ask e.g. 'What did Sentinel detect?', 'Show truck sightings', 'Any alerts?'")
    if prompt:
        st.session_state["sentinel_chat"].append({"role": "user", "content": prompt})
        ans = agent.ask(prompt)
        citation = ""
        if ans.cited_frame_ids:
            citation = f"\n\n**Cited frames:** `{', '.join(ans.cited_frame_ids[:8])}`"
        elif ans.cited_event_ids:
            citation = f"\n\n**Cited events:** `{', '.join(ans.cited_event_ids[:8])}`"
        st.session_state["sentinel_chat"].append({"role": "assistant", "content": ans.answer + citation})
        st.rerun()


def main() -> None:
    st.set_page_config(page_title="Sentinel — Drone Security Analyst", layout="wide")
    inject_soc_theme()
    sources = _sources()
    with st.sidebar:
        st.markdown("## SENTINEL")
        st.caption("3-Page Drone Security Analyst")
        label = st.selectbox("Dataset", list(sources.keys()), index=0)
        page = st.radio("Page", ["Overview", "Investigate", "Ask Sentinel"], index=0)
    db_path = sources[label]
    service = DashboardQueryService(db_path)
    vkpis = service.get_video_summary_kpis()
    render_source_banner(vkpis["has_video_data"], label)
    if page == "Overview":
        _render_overview(service)
    elif page == "Investigate":
        _render_investigate(service)
    else:
        _render_ask_sentinel(db_path)


if __name__ == "__main__":
    main()
