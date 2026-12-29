"""Reusable UI components for Sentinel's Stage 7 SOC dashboard."""

from __future__ import annotations

import html
import streamlit as st

from sentinel.app.dashboard.styles import SEVERITY_COLOR_MAP, SOC_COLORS


def render_source_banner(has_video_data: bool, source_label: str) -> None:
    """Explicitly indicate whether the active view is real video or synthetic text."""
    if has_video_data:
        st.markdown(
            f'<div class="soc-banner-video">'
            f"<strong>REAL VIDEO PERCEPTION DATA</strong> — Active source: "
            f"<code>{html.escape(source_label)}</code>. Offline uploaded footage processed "
            f"by Ultralytics YOLO11n into validated visual observations (not a live camera "
            f"feed; no cross-frame identity or tracking claimed)."
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="soc-banner">'
            f"<strong>SYNTHETIC REGRESSION DATASET</strong> — Active source: "
            f"<code>{html.escape(source_label)}</code>. Simulated textual frame observations "
            f"and telemetry used for Stage 1–4 validation (not live drone telemetry or imagery)."
            f"</div>",
            unsafe_allow_html=True,
        )


def render_kpi_card(
    label: str,
    value: int | str,
    accent: str | None = None,
    subtitle: str | None = None,
) -> None:
    """Render a clean dark SOC KPI card with optional subtitle."""
    color_style = f"color: {accent};" if accent else ""
    sub_html = f'<div class="soc-kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="soc-card">
            <div class="soc-kpi-label">{html.escape(label)}</div>
            <div class="soc-kpi-value" style="{color_style}">{html.escape(str(value))}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def severity_badge_html(label: str | None) -> str:
    text = (label or "UNKNOWN").upper()
    bg = SEVERITY_COLOR_MAP.get(text, SOC_COLORS["muted"])
    return (
        f'<span class="soc-badge" style="background-color:{bg};">'
        f"{html.escape(text)}</span>"
    )


def render_section_title(title: str) -> None:
    st.markdown(
        f'<div class="soc-section-title">{html.escape(title)}</div>',
        unsafe_allow_html=True,
    )


def render_score_distinction_cards() -> None:
    """Clearly distinguish SPS, ECS, and raw Detector Confidence."""
    st.markdown(
        """
        <div class="soc-concept-grid">
            <div class="soc-concept-card">
                <strong style="color:#F97316;">SPS — Security Pressure</strong><br/>
                Rule-based contextual pressure (persistence, zone sensitivity, time risk,
                repetition, deterministic movement rules). <em>Not proof of a threat.</em>
            </div>
            <div class="soc-concept-card">
                <strong style="color:#38BDF8;">ECS — Evidence Confidence</strong><br/>
                Quality & completeness of supporting evidence (quality, consistency,
                telemetry/timestamp, structured fields). <em>Not danger probability.</em>
            </div>
            <div class="soc-concept-card">
                <strong style="color:#22C55E;">Detector Confidence</strong><br/>
                Raw YOLO model score for a single frame bounding box.
                <em>Distinct from ECS and security threat risk.</em>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
