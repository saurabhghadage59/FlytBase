"""Dark-themed Plotly charts driven strictly by real SQLite records."""

from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from sentinel.app.dashboard.styles import SEVERITY_COLOR_MAP, SOC_COLORS


def _apply_dark_layout(fig: go.Figure, title: str, height: int = 300) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(color=SOC_COLORS["text"], size=14)),
        paper_bgcolor=SOC_COLORS["surface"],
        plot_bgcolor=SOC_COLORS["surface"],
        font=dict(color=SOC_COLORS["muted"], size=11),
        height=height,
        margin=dict(l=24, r=18, t=44, b=28),
        xaxis=dict(gridcolor=SOC_COLORS["border"], zerolinecolor=SOC_COLORS["border"]),
        yaxis=dict(gridcolor=SOC_COLORS["border"], zerolinecolor=SOC_COLORS["border"]),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def chart_severity_distribution(events: list[dict[str, Any]]) -> go.Figure:
    bands = ["NORMAL", "WATCH", "ELEVATED", "HIGH"]
    counts = Counter((e.get("severity_band") or "UNKNOWN") for e in events)
    values = [counts.get(b, 0) for b in bands]
    colors = [SEVERITY_COLOR_MAP[b] for b in bands]
    fig = go.Figure(
        data=[go.Bar(x=bands, y=values, marker_color=colors, text=values, textposition="auto")]
    )
    return _apply_dark_layout(fig, "SPS Severity Distribution (Synthetic Events)")


def chart_ecs_histogram(events: list[dict[str, Any]]) -> go.Figure:
    vals = [e["ecs"] for e in events if e.get("ecs") is not None]
    fig = go.Figure(
        data=[go.Histogram(x=vals, nbinsx=10, marker_color=SOC_COLORS["info"])]
    )
    fig.update_xaxes(title_text="Evidence Confidence Score (0–100)")
    fig.update_yaxes(title_text="Event Count")
    return _apply_dark_layout(fig, "ECS Distribution (Evidence Quality)")


def chart_sps_vs_ecs_scatter(events: list[dict[str, Any]]) -> go.Figure:
    rows = [e for e in events if e.get("sps") is not None and e.get("ecs") is not None]
    df = pd.DataFrame(rows)
    if df.empty:
        return _apply_dark_layout(go.Figure(), "SPS vs ECS (No scored events)")
    fig = px.scatter(
        df,
        x="ecs",
        y="sps",
        color="severity_band",
        hover_data=["event_id", "zone", "object_category", "status"],
        color_discrete_map=SEVERITY_COLOR_MAP,
        labels={"ecs": "Evidence Confidence Score (ECS)", "sps": "Security Pressure Score (SPS)"},
    )
    fig.update_traces(marker=dict(size=9, opacity=0.88))
    return _apply_dark_layout(fig, "Security Pressure (SPS) vs Evidence Confidence (ECS)", height=340)


def chart_lifecycle_distribution(events: list[dict[str, Any]]) -> go.Figure:
    order = ["observed", "monitoring", "escalated", "resolved", "archived"]
    counts = Counter((e.get("status") or "unknown").lower() for e in events)
    values = [counts.get(s, 0) for s in order]
    fig = go.Figure(
        data=[
            go.Bar(
                x=[s.upper() for s in order],
                y=values,
                marker_color=SOC_COLORS["info"],
                text=values,
                textposition="auto",
            )
        ]
    )
    return _apply_dark_layout(fig, "Event Lifecycle Distribution")


def chart_activity_by_zone(events: list[dict[str, Any]]) -> go.Figure:
    counts = Counter(e.get("zone") or "unknown" for e in events)
    items = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    fig = go.Figure(
        data=[
            go.Bar(
                x=[k for k, _ in items],
                y=[v for _, v in items],
                marker_color="#60A5FA",
                text=[v for _, v in items],
                textposition="auto",
            )
        ]
    )
    return _apply_dark_layout(fig, "Events by Zone")


def chart_activity_over_time(events: list[dict[str, Any]]) -> go.Figure:
    if not events:
        return _apply_dark_layout(go.Figure(), "Event Activity Over Time (No events)")
    df = pd.DataFrame(events)
    df["hour_bucket"] = pd.to_datetime(df["first_seen"], utc=True).dt.floor("h")
    grouped = df.groupby("hour_bucket").size().reset_index(name="event_count")
    fig = go.Figure(
        data=[
            go.Scatter(
                x=grouped["hour_bucket"],
                y=grouped["event_count"],
                mode="lines+markers",
                line=dict(color=SOC_COLORS["info"], width=2),
                marker=dict(size=7),
            )
        ]
    )
    fig.update_xaxes(title_text="UTC Hour")
    fig.update_yaxes(title_text="Events Started")
    return _apply_dark_layout(fig, "Event Activity Over Time (Synthetic Dataset, UTC)")


def chart_factor_contributions(title: str, contributions: dict[str, float], color: str) -> go.Figure:
    keys = list(contributions.keys())
    vals = [float(contributions[k]) for k in keys]
    fig = go.Figure(
        data=[
            go.Bar(
                x=vals,
                y=[k.replace("_", " ").title() for k in keys],
                orientation="h",
                marker_color=color,
                text=[f"{v:.2f}" for v in vals],
                textposition="auto",
            )
        ]
    )
    fig.update_xaxes(title_text="Weighted Contribution (pts)")
    return _apply_dark_layout(fig, title, height=250)


def chart_detection_class_counts(class_counts: dict[str, int]) -> go.Figure:
    if not class_counts:
        return _apply_dark_layout(go.Figure(), "Object Detection Instances (No detections)")
    items = sorted(class_counts.items(), key=lambda kv: kv[1], reverse=True)
    fig = go.Figure(
        data=[
            go.Bar(
                x=[k.title() for k, _ in items],
                y=[v for _, v in items],
                marker_color=SOC_COLORS["accent"],
                text=[v for _, v in items],
                textposition="auto",
            )
        ]
    )
    fig.update_yaxes(title_text="Detection Instances (per-frame)")
    return _apply_dark_layout(fig, "Detection Instances by Class (Not Unique Objects)")


def chart_detections_over_time(video_frames: list[dict[str, Any]]) -> go.Figure:
    if not video_frames:
        return _apply_dark_layout(go.Figure(), "Detections Over Video Time (No frames)")
    xs = [
        round((f["source_timestamp_ms"] or 0.0) / 1000.0, 2)
        for f in video_frames
    ]
    ys = [int(f.get("detection_count", 0)) for f in video_frames]
    fig = go.Figure(
        data=[
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                line=dict(color=SOC_COLORS["normal"], width=2),
                marker=dict(size=6),
                fill="tozeroy",
                fillcolor="rgba(34, 197, 94, 0.12)",
            )
        ]
    )
    fig.update_xaxes(title_text="Video Timestamp (seconds)")
    fig.update_yaxes(title_text="Detection Instances")
    return _apply_dark_layout(fig, "Object Detection Activity Over Video Timeline")
