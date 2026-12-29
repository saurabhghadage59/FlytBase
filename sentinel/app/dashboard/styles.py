"""Modern dark Security Operations Center (SOC) CSS theme for Sentinel Stage 7."""

from __future__ import annotations

import streamlit as st

SOC_COLORS = {
    "bg": "#070D19",
    "sidebar": "#050A14",
    "surface": "#0F172A",
    "surface_alt": "#162238",
    "border": "#1E293B",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
    "normal": "#22C55E",
    "watch": "#F59E0B",
    "elevated": "#F97316",
    "high": "#EF4444",
    "info": "#38BDF8",
    "accent": "#60A5FA",
}

SEVERITY_COLOR_MAP = {
    "NORMAL": SOC_COLORS["normal"],
    "INFO": SOC_COLORS["info"],
    "LOW": SOC_COLORS["normal"],
    "WATCH": SOC_COLORS["watch"],
    "MEDIUM": SOC_COLORS["watch"],
    "ELEVATED": SOC_COLORS["elevated"],
    "HIGH": SOC_COLORS["high"],
    "CRITICAL": SOC_COLORS["high"],
}


def inject_soc_theme() -> None:
    """Apply cohesive dark SOC visual design tokens across all pages."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {SOC_COLORS["bg"]};
            color: {SOC_COLORS["text"]};
            font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }}
        section[data-testid="stSidebar"] {{
            background-color: {SOC_COLORS["sidebar"]};
            border-right: 1px solid {SOC_COLORS["border"]};
        }}
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1400px;
        }}
        .soc-hero {{
            background: linear-gradient(135deg, #0F172A 0%, #111F38 100%);
            border: 1px solid {SOC_COLORS["border"]};
            border-radius: 12px;
            padding: 20px 24px;
            margin-bottom: 18px;
        }}
        .soc-hero-title {{
            font-size: 1.45rem;
            font-weight: 700;
            color: {SOC_COLORS["text"]};
            margin-bottom: 4px;
            letter-spacing: -0.01em;
        }}
        .soc-hero-sub {{
            font-size: 0.9rem;
            color: {SOC_COLORS["muted"]};
            line-height: 1.5;
        }}
        .soc-banner {{
            background: rgba(56, 189, 248, 0.08);
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 8px;
            padding: 9px 14px;
            font-size: 0.82rem;
            color: #CBD5E1;
            margin-bottom: 14px;
        }}
        .soc-banner-video {{
            background: rgba(34, 197, 94, 0.08);
            border: 1px solid rgba(34, 197, 94, 0.30);
            border-radius: 8px;
            padding: 9px 14px;
            font-size: 0.82rem;
            color: #D1FAE5;
            margin-bottom: 14px;
        }}
        .soc-card {{
            background-color: {SOC_COLORS["surface"]};
            border: 1px solid {SOC_COLORS["border"]};
            border-radius: 10px;
            padding: 15px 17px;
            margin-bottom: 12px;
        }}
        .soc-summary-box {{
            background-color: {SOC_COLORS["surface_alt"]};
            border-left: 3px solid {SOC_COLORS["info"]};
            border-radius: 8px;
            padding: 14px 18px;
            color: #E2E8F0;
            font-size: 0.94rem;
            line-height: 1.55;
            margin-bottom: 16px;
        }}
        .soc-kpi-label {{
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: {SOC_COLORS["muted"]};
            margin-bottom: 6px;
        }}
        .soc-kpi-value {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {SOC_COLORS["text"]};
            line-height: 1.1;
        }}
        .soc-kpi-sub {{
            font-size: 0.75rem;
            color: {SOC_COLORS["muted"]};
            margin-top: 4px;
        }}
        .soc-badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #070D19;
        }}
        .soc-section-title {{
            font-size: 0.98rem;
            font-weight: 600;
            color: #E2E8F0;
            margin: 18px 0 10px 0;
            border-bottom: 1px solid {SOC_COLORS["border"]};
            padding-bottom: 6px;
            letter-spacing: 0.01em;
        }}
        .soc-concept-grid {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 10px;
            margin: 12px 0;
        }}
        .soc-concept-card {{
            background-color: {SOC_COLORS["surface"]};
            border: 1px solid {SOC_COLORS["border"]};
            border-radius: 8px;
            padding: 12px 14px;
            font-size: 0.8rem;
            color: #CBD5E1;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
