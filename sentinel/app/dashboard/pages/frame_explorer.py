"""Page 4: Frame Explorer — searchable simulated textual frame history."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from sentinel.app.dashboard.services.query_service import DashboardQueryService


def render_frame_explorer(
    service: DashboardQueryService,
    zone_filter: list[str],
    category_filter: list[str],
) -> None:
    """Render searchable frame history without fabricating images or thumbnails."""
    st.title("Frame Explorer")
    st.caption(
        "Simulated textual frame observations (no video images or thumbnails in Stage 4; "
        "layout ready for future real-frame media)."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        text_search = st.text_input("Text / Frame ID search", placeholder="e.g., dark sedan")
    with c2:
        event_search = st.text_input("Linked Event ID", placeholder="e.g., EVT-0063")
    with c3:
        activities = service.get_distinct_activities()
        activity_filter = st.multiselect("Activity", options=activities, default=[])
    with c4:
        tel_filter = st.multiselect(
            "Telemetry status",
            options=["present", "partial", "missing"],
            default=[],
        )

    frames = service.list_frames(
        zones=zone_filter or None,
        categories=category_filter or None,
        activities=activity_filter or None,
        telemetry_statuses=tel_filter or None,
        event_id_search=event_search,
        text_search=text_search,
    )

    st.write(f"Showing **{len(frames)}** simulated textual frame observation(s).")
    if not frames:
        st.info("No frame records match the selected filters.")
        return

    df = pd.DataFrame(
        [
            {
                "Frame ID": f["frame_id"],
                "Timestamp (UTC)": f["timestamp"],
                "Zone": f["zone"],
                "Category": f["object_category"] or "unclassified",
                "Activity": f["activity"],
                "Telemetry": f["telemetry_status"] or "missing",
                "Quality": f["quality"] or "—",
                "Event ID": f["event_id"] or "—",
                "Description (Simulated Text)": f["description"],
            }
            for f in frames
        ]
    )
    st.dataframe(df, width="stretch", hide_index=True)
