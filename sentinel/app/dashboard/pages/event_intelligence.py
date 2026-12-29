"""Page 4: Event Intelligence — events, lifecycle timeline, and visual evidence."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from sentinel.app.dashboard.components.ui import render_section_title, severity_badge_html
from sentinel.app.dashboard.services.query_service import DashboardQueryService


def render_event_intelligence(
    service: DashboardQueryService,
    zone_filter: list[str],
    category_filter: list[str],
    band_filter: list[str],
) -> None:
    """Render filterable event table, lifecycle timeline, and linked visual frames."""
    st.title("Event Intelligence")
    st.caption(
        "Inspect temporally correlated events, exact lifecycle transition records, "
        "correlation audit decisions, and supporting video frames where available."
    )

    f1, f2 = st.columns(2)
    with f1:
        event_search = st.text_input("Search Event ID", placeholder="e.g., EVT-0002")
    with f2:
        status_filter = st.multiselect(
            "Lifecycle Status",
            options=["observed", "monitoring", "escalated", "resolved", "archived"],
            default=[],
        )

    events = service.list_events(
        event_id_search=event_search,
        zones=zone_filter or None,
        categories=category_filter or None,
        statuses=status_filter or None,
        bands=band_filter or None,
    )
    if not events:
        st.info("No events match the selected filters.")
        return

    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Event ID": e["event_id"],
                    "Zone": e["zone"],
                    "Category": e["object_category"] or "unclassified",
                    "Status": e["status"],
                    "Obs": e["observation_count"],
                    "SPS": e["sps"],
                    "ECS": e["ecs"],
                    "Band": e["severity_band"],
                    "First Seen (UTC)": e["first_seen"],
                    "Last Seen (UTC)": e["last_seen"],
                    "Alerts": e["alert_count"],
                }
                for e in events
            ]
        ),
        width="stretch",
        hide_index=True,
    )

    selected_id = st.selectbox("Select event to inspect", options=[e["event_id"] for e in events])
    detail = service.get_event_detail(selected_id)
    if detail is None:
        return

    score = detail.get("score") or {}
    st.markdown(
        f"### `{detail['event_id']}` — {detail['zone']}  {severity_badge_html(score.get('severity_band'))}",
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        render_section_title("Event Summary")
        st.write(f"**Summary:** {detail.get('summary')}")
        st.write(f"**Lifecycle Status:** `{detail.get('status')}`")
        st.write(f"**First Seen (UTC):** `{detail.get('first_seen') or detail.get('start_timestamp')}`")
        st.write(f"**Last Seen (UTC):** `{detail.get('last_seen') or detail.get('end_timestamp')}`")
        st.write(f"**Observation Count:** `{detail.get('observation_count')}`")
        st.write(f"**Supporting Frames:** `{detail.get('source_frame_ids')}`")
        st.write(f"**Telemetry Refs:** `{detail.get('telemetry_ids') or ['none (missing telemetry)']}`")
    with c2:
        render_section_title("Scores & Related Alerts")
        if score:
            st.write(f"**SPS:** `{score.get('sps')}` (`{score.get('severity_band')}`)")
            st.write(f"**ECS:** `{score.get('ecs')}`")
            st.write(f"**Movement Rules:** `{score.get('movement_rules') or ['none']}`")
        related_alerts = detail.get("alerts") or []
        if related_alerts:
            st.dataframe(pd.DataFrame(related_alerts), width="stretch", hide_index=True)
        else:
            st.caption("No alerts raised for this event under existing deterministic rules.")

    # Inline real visual evidence when available
    visual_paths = service.get_frame_visual_paths(detail.get("source_frame_ids") or [])
    if visual_paths:
        render_section_title("Supporting Visual Evidence")
        vp = visual_paths[0]
        vc1, vc2 = st.columns(2)
        with vc1:
            if vp.get("original_path") and Path(vp["original_path"]).is_file():
                st.caption(f"Original — `{vp['frame_id']}` ({vp['source_timestamp_ms']:.0f} ms)")
                st.image(vp["original_path"], width="stretch")
        with vc2:
            if vp.get("annotated_path") and Path(vp["annotated_path"]).is_file():
                st.caption(f"Annotated — `{vp['frame_id']}`")
                st.image(vp["annotated_path"], width="stretch")

    render_section_title("Chronological Lifecycle Transitions")
    transitions = detail.get("lifecycle_transitions") or []
    if transitions:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Timestamp (UTC)": t["transitioned_at"],
                        "From": t["from_status"] or "START",
                        "To": t["to_status"],
                        "Rule": t["trigger_rule"],
                        "Observation": t["supporting_observation_id"] or "—",
                        "Rationale": t["rationale"],
                    }
                    for t in transitions
                ]
            ),
            width="stretch",
            hide_index=True,
        )

    render_section_title("Correlation Decisions")
    decisions = detail.get("correlation_decisions") or []
    if decisions:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Decided (UTC)": d["decided_at"],
                        "Observation": d["observation_id"],
                        "Decision": d["decision"],
                        "Candidate Event": d["candidate_event_id"] or "—",
                        "Rationale": d["rationale"],
                    }
                    for d in decisions
                ]
            ),
            width="stretch",
            hide_index=True,
        )
