"""Page 6: Analyst Interface — deterministic, evidence-grounded SQL query assistant."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from sentinel.app.dashboard.services.query_service import DashboardQueryService


PRESET_QUERIES: dict[str, str] = {
    "video_all_detections": "What did Sentinel detect in real video frames?",
    "video_person_detections": "Which person detection instances were recorded?",
    "video_vehicle_detections": "Show vehicle detection instances.",
    "highest_sps": "Which events have the highest Security Pressure Score (SPS)?",
    "high_sps_low_ecs": "Show elevated/high SPS events with low ECS (< 50).",
    "repeated_vehicles": "Which vehicle-category events were observed repeatedly?",
    "unresolved_restricted_gate": "Show unresolved events near the restricted gate.",
    "main_gate_after_midnight": "What happened near the main gate after midnight (00:00–05:59 UTC)?",
}


def render_analyst_interface(service: DashboardQueryService) -> None:
    """Render deterministic grounded queries with explicit source references."""
    st.title("Analyst Interface")
    st.caption(
        "Deterministic, evidence-grounded SQL queries over persisted Sentinel records. "
        "No external LLM API key is required, and no answers are fabricated."
    )

    preset_id = st.selectbox(
        "Choose a structured investigative question",
        options=list(PRESET_QUERIES.keys()),
        format_func=lambda k: PRESET_QUERIES[k],
    )

    if st.button("Run Grounded Query", type="primary"):
        result = service.run_video_analyst_query(preset_id)
        st.subheader(result["title"])
        st.info(result["summary"])
        rows = result.get("rows") or []
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        else:
            st.caption("No matching records exist in the active database for this query.")

    st.markdown("---")
    st.subheader("Explain a Specific Alert")
    alerts = service.list_alerts()
    if alerts:
        aid = st.selectbox("Select alert ID", options=[a["alert_id"] for a in alerts])
        if st.button("Why was this alert generated?"):
            detail = service.get_alert_detail(aid)
            if detail:
                st.write(f"**Rule:** `{detail.get('rule_id')}`")
                st.write(f"**Explanation:** {detail.get('rationale')}")
                st.write(f"**Recommended Action:** {detail.get('recommended_action')}")
                st.write(f"**Supporting Frames:** `{detail.get('evidence_frame_ids')}`")
    else:
        st.caption("No alerts exist in the active database.")
