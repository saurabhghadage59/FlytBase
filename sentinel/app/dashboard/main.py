"""Sentinel Stage 7 Modern SOC Dashboard Entrypoint.

Launch command:
    streamlit run sentinel/app/dashboard/main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import streamlit as st

from sentinel.app.config import PROJECT_ROOT, load_settings
from sentinel.app.dashboard.components.ui import render_source_banner
from sentinel.app.dashboard.pages.alert_investigation import render_alert_investigation
from sentinel.app.dashboard.pages.analyst_interface import render_analyst_interface
from sentinel.app.dashboard.pages.command_center import render_command_center
from sentinel.app.dashboard.pages.event_intelligence import render_event_intelligence
from sentinel.app.dashboard.pages.security_analytics import render_security_analytics
from sentinel.app.dashboard.pages.video_intelligence import render_video_intelligence
from sentinel.app.dashboard.services.query_service import DashboardQueryService
from sentinel.app.dashboard.styles import inject_soc_theme


PAGES = [
    "Command Center",
    "Video Intelligence",
    "Security Analytics",
    "Event Intelligence",
    "Alert Investigation",
    "Analyst Interface",
]


@st.cache_resource
def get_query_service(db_path: str) -> DashboardQueryService:
    """Return a cached read-only query service bound to ``db_path``."""
    return DashboardQueryService(db_path)


def _available_databases() -> dict[str, Path]:
    settings = load_settings()
    real_db = PROJECT_ROOT / "data" / "processing" / "real_video_experiment.db"
    synth_db = settings.database_path
    sources: dict[str, Path] = {}
    if real_db.is_file():
        sources["Real Video Experiment (YOLO11n)"] = real_db
    sources["Synthetic Regression Dataset"] = synth_db
    return sources


def main() -> None:
    """Configure Streamlit, dataset switcher, navigation, filters, and active page."""
    st.set_page_config(
        page_title="Sentinel — Drone Security Operations Center",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_soc_theme()

    sources = _available_databases()

    with st.sidebar:
        st.markdown("## SENTINEL")
        st.caption("Video-First Drone Security SOC")

        selected_label = st.selectbox(
            "Active Dataset",
            options=list(sources.keys()),
            index=0,
        )
        active_db_path = sources[selected_label]
        service = get_query_service(str(active_db_path))

        page = st.radio("Navigation", options=PAGES, index=0)

        st.markdown("---")
        ok, status_msg = service.health_check()
        if ok:
            st.success(f"DB: {status_msg}")
        else:
            st.error(f"DB: {status_msg}")

        if st.button("Refresh database data", width="stretch"):
            st.cache_resource.clear()
            st.rerun()

        st.markdown("---")
        st.markdown("### Global Filters")
        zone_filter = st.multiselect("Zones", options=service.get_zone_options(), default=[])
        category_filter = st.multiselect(
            "Object Categories",
            options=["person", "vehicle", "drone", "animal", "unclassified"],
            default=[],
        )
        band_filter = st.multiselect(
            "SPS Severity Bands",
            options=["NORMAL", "WATCH", "ELEVATED", "HIGH"],
            default=[],
        )

    vkpis = service.get_video_summary_kpis()
    render_source_banner(vkpis["has_video_data"], selected_label)

    if page == "Command Center":
        render_command_center(service, zone_filter, category_filter, band_filter)
    elif page == "Video Intelligence":
        render_video_intelligence(service)
    elif page == "Security Analytics":
        render_security_analytics(service, zone_filter, category_filter, band_filter)
    elif page == "Event Intelligence":
        render_event_intelligence(service, zone_filter, category_filter, band_filter)
    elif page == "Alert Investigation":
        render_alert_investigation(service, zone_filter)
    elif page == "Analyst Interface":
        render_analyst_interface(service)


if __name__ == "__main__":
    main()
