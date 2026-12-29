"""Page 5: Alert Investigation — evidence-first SPS/ECS breakdown + visual proof."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from sentinel.app.dashboard.components.charts import chart_factor_contributions
from sentinel.app.dashboard.components.ui import (
    render_kpi_card,
    render_score_distinction_cards,
    render_section_title,
    severity_badge_html,
)
from sentinel.app.dashboard.services.query_service import DashboardQueryService
from sentinel.app.dashboard.styles import SOC_COLORS


def render_alert_investigation(
    service: DashboardQueryService,
    zone_filter: list[str],
) -> None:
    """Render detailed alert investigation with SPS vs ECS charts and image evidence."""
    st.title("Alert Investigation")
    st.caption(
        "Trace every alert back to deterministic rules, SPS/ECS breakdowns, "
        "stored observations, and original/annotated visual evidence where available."
    )
    render_score_distinction_cards()

    f1, f2 = st.columns(2)
    with f1:
        sev_filter = st.multiselect(
            "Filter by alert severity",
            options=["HIGH", "MEDIUM", "LOW", "INFO"],
            default=[],
        )
    alerts = service.list_alerts(
        zones=zone_filter or None,
        severities=sev_filter or None,
    )
    with f2:
        all_rules = sorted({a["rule_id"] for a in alerts if a.get("rule_id")})
        rule_filter = st.multiselect("Filter by triggered rule", options=all_rules, default=[])

    if rule_filter:
        alerts = [a for a in alerts if a.get("rule_id") in rule_filter]

    if not alerts:
        st.info(
            "No alerts were triggered under the existing deterministic rules for the "
            "selected dataset/filters. A valid real-video run may produce observations "
            "and events without alerts when activity remains NORMAL."
        )
        return

    options = {
        a["alert_id"]: (
            f"{a['alert_id']} | {str(a['severity']).upper()} | "
            f"SPS={a['sps']} | ECS={a['ecs']} | {a['zone']}"
        )
        for a in alerts
    }
    selected_id = st.selectbox(
        "Select alert to investigate",
        options=list(options.keys()),
        format_func=lambda aid: options[aid],
    )
    detail = service.get_alert_detail(selected_id)
    if detail is None:
        st.error("Unable to load details for the selected alert.")
        return

    bundle = detail.get("evidence_bundle") or {}
    sps_breakdown = bundle.get("sps_breakdown") or {}
    ecs_breakdown = bundle.get("ecs_breakdown") or {}

    st.markdown(
        f"### {detail['title']}  {severity_badge_html(detail.get('severity'))}",
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Alert Status", str(detail.get("status", "")).upper())
    with k2:
        render_kpi_card(
            "Security Pressure (SPS)",
            f"{detail.get('sps', 0):.2f}" if detail.get("sps") is not None else "N/A",
            SOC_COLORS["elevated"],
        )
    with k3:
        render_kpi_card(
            "Evidence Confidence (ECS)",
            f"{detail.get('ecs', 0):.2f}" if detail.get("ecs") is not None else "N/A",
            SOC_COLORS["info"],
        )
    with k4:
        render_kpi_card("Severity Band", str(detail.get("band") or "N/A"))

    meta_left, meta_right = st.columns(2)
    with meta_left:
        render_section_title("Alert Metadata")
        st.write(f"**Alert ID:** `{detail['alert_id']}`")
        st.write(f"**Event ID:** `{detail.get('event_id')}`")
        st.write(f"**Triggered Rule:** `{detail.get('rule_id')}`")
        st.write(f"**Zone:** `{detail.get('zone')}`")
        st.write(f"**Object Category:** `{detail.get('object_category') or 'unclassified'}`")
        st.write(f"**Activity:** `{detail.get('activity_summary') or 'N/A'}`")
    with meta_right:
        render_section_title("Timeline & Operator Action")
        st.write(f"**First Seen (UTC):** `{detail.get('first_seen')}`")
        st.write(f"**Last Seen (UTC):** `{detail.get('last_seen')}`")
        st.write(f"**Alert Created (UTC):** `{detail.get('created_at')}`")
        st.write(f"**Explanation:** {detail.get('rationale')}")
        st.info(
            f"**Recommended Operator Action:** {detail.get('recommended_action') or 'Manual review.'}"
        )

    c_sps, c_ecs = st.columns(2)
    with c_sps:
        render_section_title("SPS Factor Contributions")
        if sps_breakdown.get("contributions"):
            st.plotly_chart(
                chart_factor_contributions(
                    "SPS Weighted Contributions",
                    sps_breakdown["contributions"],
                    SOC_COLORS["elevated"],
                ),
                width="stretch",
            )
        for line in sps_breakdown.get("explanation", []):
            st.write(f"- {line}")
    with c_ecs:
        render_section_title("ECS Factor Contributions")
        if ecs_breakdown.get("contributions"):
            st.plotly_chart(
                chart_factor_contributions(
                    "ECS Weighted Contributions",
                    ecs_breakdown["contributions"],
                    SOC_COLORS["info"],
                ),
                width="stretch",
            )
        for line in ecs_breakdown.get("explanation", []):
            st.write(f"- {line}")

    frame_ids = bundle.get("frame_ids") or detail.get("evidence_frame_ids") or []
    visual_paths = service.get_frame_visual_paths(frame_ids)
    if visual_paths:
        render_section_title("Visual Evidence Frames")
        vp = visual_paths[0]
        vc1, vc2 = st.columns(2)
        with vc1:
            if vp.get("original_path") and Path(vp["original_path"]).is_file():
                st.caption(f"Original — `{vp['frame_id']}`")
                st.image(vp["original_path"], width="stretch")
        with vc2:
            if vp.get("annotated_path") and Path(vp["annotated_path"]).is_file():
                st.caption(f"Annotated — `{vp['frame_id']}`")
                st.image(vp["annotated_path"], width="stretch")

    render_section_title("Supporting Evidence Bundle")
    e1, e2, e3 = st.columns(3)
    with e1:
        st.write("**Supporting Frame IDs**")
        st.code("\n".join(frame_ids or ["None"]))
    with e2:
        st.write("**Supporting Observation IDs**")
        obs_ids = bundle.get("observation_ids") or detail.get("metadata", {}).get("observation_ids") or []
        st.code("\n".join(obs_ids or ["None"]))
    with e3:
        st.write("**Telemetry References**")
        tel_ids = bundle.get("telemetry_ids") or detail.get("metadata", {}).get("telemetry_ids") or []
        st.code("\n".join(tel_ids or ["None (missing telemetry)"]))

    limitations = bundle.get("limitations") or detail.get("metadata", {}).get("limitations") or []
    if limitations:
        st.warning("**Evidence Limitations:** " + " | ".join(limitations))
    if detail.get("correlation_rationale"):
        st.write(f"**Correlation Rationale:** {detail['correlation_rationale']}")
    if bundle.get("identity_disclaimer"):
        st.caption(bundle["identity_disclaimer"])
