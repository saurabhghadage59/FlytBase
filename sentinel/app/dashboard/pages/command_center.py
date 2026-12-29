"""Page 1: Command Center — self-explanatory SOC situation overview."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from sentinel.app.dashboard.components.charts import (
    chart_detections_over_time,
    chart_lifecycle_distribution,
    chart_severity_distribution,
)
from sentinel.app.dashboard.components.ui import (
    render_kpi_card,
    render_score_distinction_cards,
    render_section_title,
)
from sentinel.app.dashboard.services.query_service import DashboardQueryService
from sentinel.app.dashboard.styles import SOC_COLORS


def render_command_center(
    service: DashboardQueryService,
    zone_filter: list[str],
    category_filter: list[str],
    band_filter: list[str],
) -> None:
    """Render an immediately understandable Security Operations Center overview."""
    kpis = service.get_kpis()
    vkpis = service.get_video_summary_kpis()
    events = service.list_events(
        zones=zone_filter or None,
        categories=category_filter or None,
        bands=band_filter or None,
    )
    alerts = service.list_alerts(zones=zone_filter or None)
    latest_run = vkpis.get("latest_run")

    st.markdown(
        """
        <div class="soc-hero">
            <div class="soc-hero-title">SENTINEL — Security Command Center</div>
            <div class="soc-hero-sub">
                Video-first, context-aware drone security analyst. Every metric, event, score,
                and alert below is derived deterministically from stored SQLite evidence.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Auto-generated Security Situation Summary strictly from live DB metrics
    if vkpis["has_video_data"]:
        class_parts = [
            f"{cnt} {name}" for name, cnt in vkpis["class_counts"].items()
        ]
        class_text = ", ".join(class_parts) if class_parts else "zero supported objects"
        summary_text = (
            f"Sentinel processed <strong>{vkpis['videos_processed']}</strong> video file(s), "
            f"extracted <strong>{vkpis['frames_extracted']}</strong> sampled frame(s), "
            f"and generated <strong>{vkpis['detection_instances']}</strong> object detection "
            f"instance(s) ({class_text}). Across <strong>{kpis['total_events']}</strong> stored "
            f"event(s), <strong>{kpis['total_alerts']}</strong> alert(s) were raised under "
            f"unchanged deterministic rules. Detections represent per-frame instances only "
            f"and do <strong>not</strong> imply confirmed threats or unique tracked identities."
        )
    else:
        summary_text = (
            f"Active synthetic regression dataset contains <strong>{kpis['total_frames']}</strong> "
            f"simulated textual frame observation(s), <strong>{kpis['total_events']}</strong> "
            f"event(s) ({kpis['active_events']} active, {kpis['resolved_events']} resolved), "
            f"and <strong>{kpis['total_alerts']}</strong> alert(s) ({kpis['high_severity_alerts']} "
            f"high-severity). Switch to the <strong>Real Video</strong> dataset in the sidebar "
            f"or upload a clip in <strong>Video Intelligence</strong> to inspect actual images."
        )
    st.markdown(f'<div class="soc-summary-box">{summary_text}</div>', unsafe_allow_html=True)

    # Focused, non-overcrowded KPI strip
    if vkpis["has_video_data"]:
        r1 = st.columns(5)
        with r1[0]:
            render_kpi_card("Videos", vkpis["videos_processed"])
        with r1[1]:
            render_kpi_card("Frames Processed", f"{vkpis['frames_processed']}/{vkpis['frames_extracted']}")
        with r1[2]:
            render_kpi_card("Detection Instances", vkpis["detection_instances"], SOC_COLORS["info"], "per-frame count")
        with r1[3]:
            render_kpi_card("Events", kpis["total_events"], SOC_COLORS["accent"], f"{kpis['active_events']} active")
        with r1[4]:
            render_kpi_card("Alerts", kpis["total_alerts"], SOC_COLORS["high"] if kpis["high_severity_alerts"] else SOC_COLORS["normal"], f"{kpis['high_severity_alerts']} high")
    else:
        r1 = st.columns(5)
        with r1[0]:
            render_kpi_card("Frames", kpis["total_frames"])
        with r1[1]:
            render_kpi_card("Observations", kpis["total_observations"])
        with r1[2]:
            render_kpi_card("Events", kpis["total_events"], SOC_COLORS["info"], f"{kpis['active_events']} active")
        with r1[3]:
            render_kpi_card("Resolved", kpis["resolved_events"], SOC_COLORS["normal"])
        with r1[4]:
            render_kpi_card("Alerts", kpis["total_alerts"], SOC_COLORS["watch"], f"{kpis['review_required_events']} review-flagged")

    # Recent Visual Evidence thumbnails (ONLY when genuine annotated images exist!)
    if vkpis["has_video_data"]:
        render_section_title("Recent Annotated Visual Evidence")
        det_frames = service.list_video_frames_with_detections(only_with_detections=True)
        if det_frames:
            cols = st.columns(4)
            for idx, frame in enumerate(det_frames[:4]):
                ann = Path(frame["annotated_path"]) if frame.get("annotated_path") else None
                labels = ", ".join(
                    f"{d['class_name']} {d['confidence']*100:.0f}%"
                    for d in frame["detections"][:3]
                )
                ts_s = (frame["source_timestamp_ms"] or 0.0) / 1000.0
                with cols[idx]:
                    if ann and ann.is_file():
                        st.image(str(ann), width="stretch")
                    st.caption(
                        f"**{ts_s:.1f}s** · {labels}  \n"
                        f"Event: `{frame.get('event_id') or '—'}`"
                    )
        else:
            st.info("No detections recorded in the active video run.")

        c1, c2 = st.columns(2)
        with c1:
            all_vf = service.list_video_frames_with_detections()
            st.plotly_chart(chart_detections_over_time(all_vf), width="stretch")
        with c2:
            st.plotly_chart(chart_severity_distribution(events), width="stretch")
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(chart_severity_distribution(events), width="stretch")
        with c2:
            st.plotly_chart(chart_lifecycle_distribution(events), width="stretch")

    render_score_distinction_cards()

    if latest_run is not None:
        render_section_title("Latest Processing Run")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Run ID": latest_run["processing_id"],
                        "Video ID": latest_run["video_id"],
                        "Model": latest_run["model_name"],
                        "Device": str(latest_run["execution_device"]).upper(),
                        "Status": latest_run["status"],
                        "Interval (s)": latest_run["sampling_interval_seconds"],
                        "Conf Thresh": latest_run["confidence_threshold"],
                        "Duration (s)": latest_run["processing_duration_seconds"],
                    }
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    elif alerts:
        render_section_title("Recent Alerts")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Alert ID": a["alert_id"],
                        "Event ID": a["event_id"],
                        "Severity": str(a["severity"]).upper(),
                        "Zone": a["zone"],
                        "SPS": a["sps"],
                        "ECS": a["ecs"],
                        "Rule": a["rule_id"],
                    }
                    for a in alerts[:8]
                ]
            ),
            width="stretch",
            hide_index=True,
        )
