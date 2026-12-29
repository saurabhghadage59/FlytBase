"""Page 3: Security Analytics — real distributions with honest empty states."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from sentinel.app.dashboard.components.charts import (
    chart_activity_by_zone,
    chart_activity_over_time,
    chart_detection_class_counts,
    chart_detections_over_time,
    chart_ecs_histogram,
    chart_lifecycle_distribution,
    chart_severity_distribution,
    chart_sps_vs_ecs_scatter,
)
from sentinel.app.dashboard.components.ui import render_section_title
from sentinel.app.dashboard.services.query_service import DashboardQueryService


def render_security_analytics(
    service: DashboardQueryService,
    zone_filter: list[str],
    category_filter: list[str],
    band_filter: list[str],
) -> None:
    """Render grounded analytics without fabricating unsupported charts."""
    st.title("Security Analytics")
    st.caption(
        "Real distributions derived strictly from persisted SQLite observations, "
        "detections, events, and SPS/ECS scores. Detection instances are not unique objects."
    )

    events = service.list_events(
        zones=zone_filter or None,
        categories=category_filter or None,
        bands=band_filter or None,
    )
    class_counts = service.get_detection_class_counts()
    video_frames = service.list_video_frames_with_detections()

    if class_counts or video_frames:
        render_section_title("Real-Video Detection Analytics")
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(chart_detection_class_counts(class_counts), width="stretch")
        with c2:
            st.plotly_chart(chart_detections_over_time(video_frames), width="stretch")
    else:
        st.info("No real-video detection records in the active dataset (showing event/score analytics below).")

    if not events:
        st.info("No events match the current filters.")
        return

    render_section_title("Event & Score Distributions")
    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(chart_severity_distribution(events), width="stretch")
    with c4:
        st.plotly_chart(chart_ecs_histogram(events), width="stretch")

    st.plotly_chart(chart_sps_vs_ecs_scatter(events), width="stretch")

    c5, c6 = st.columns(2)
    with c5:
        st.plotly_chart(chart_lifecycle_distribution(events), width="stretch")
    with c6:
        zones_present = {e.get("zone") for e in events if e.get("zone")}
        if zones_present:
            st.plotly_chart(chart_activity_by_zone(events), width="stretch")
        else:
            st.info("No zone metadata available for zone-wise chart.")

    st.plotly_chart(chart_activity_over_time(events), width="stretch")

    if video_frames:
        render_section_title("Frame-Level Detection Table")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Frame ID": f["frame_id"],
                        "Timestamp (s)": round((f["source_timestamp_ms"] or 0.0) / 1000.0, 2),
                        "Detections": f["detection_count"],
                        "Classes": ", ".join(d["class_name"] for d in f["detections"]) or "none",
                        "Event ID": f.get("event_id") or "—",
                    }
                    for f in video_frames
                ]
            ),
            width="stretch",
            hide_index=True,
        )
