"""Sentinel — Tactical SOC Streamlit Dashboard (matching the React SOC design).

Displays precomputed sample video results from ``data/demo_data/`` alongside
a clearly labelled simulated text-frame scenario evaluated by the real rule engine.

Launch:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pandas as pd
import streamlit as st

from sentinel.app.perception.frame_search import (
    index_video_frames_fts,
    search_video_frames_fts,
)
from sentinel.app.perception.upload_alerts import (
    evaluate_upload_alerts,
    load_upload_alert_config,
)

DEMO_DATA_DIR = Path(_REPO_ROOT) / "data" / "demo_data"

SOC_CSS = """
<style>
  .stApp {
    background-color: #050912 !important;
    color: #E2E8F0 !important;
  }
  header[data-testid="stHeader"] {
    background-color: #050912 !important;
  }
  section[data-testid="stSidebar"] {
    background-color: #080E1C !important;
    border-right: 1px solid #1E293B !important;
  }
  .block-container {
    padding-top: 3.8rem !important;
    padding-bottom: 2rem !important;
    max-width: 1440px !important;
  }
  .soc-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 12px 18px;
    margin-bottom: 14px;
    border-radius: 10px;
    background: #080E1C;
    border: 1px solid #1E293B;
  }
  .soc-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #38BDF8;
    letter-spacing: 0.05em;
  }
  .soc-pill {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 6px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.72rem;
    background: #0E1729;
    border: 1px solid rgba(56,189,248,0.35);
    color: #7DD3FC;
  }
  .soc-panel {
    background: #0A1120;
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 14px;
  }
  .soc-sec-title {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 8px;
  }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(7, minmax(0, 1fr));
    gap: 8px;
    margin-top: 10px;
  }
  @media (max-width: 900px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  .kpi-card {
    background: #060B16;
    border: 1px solid #1E293B;
    border-radius: 8px;
    padding: 10px 8px;
    text-align: center;
  }
  .kpi-lbl { font-size: 0.68rem; color: #94A3B8; font-weight: 600; }
  .kpi-val { font-size: 1.1rem; font-weight: 700; margin-top: 2px; }
  .kpi-sub { font-size: 0.68rem; color: #94A3B8; margin-top: 2px; }
  .alert-card {
    background: #060B16;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 14px;
    margin-bottom: 10px;
  }
  .badge {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
  }
  .sev-high { background: rgba(244,63,94,0.18); color: #FDA4AF; border: 1px solid rgba(244,63,94,0.4); }
  .sev-med  { background: rgba(245,158,11,0.18); color: #FCD34D; border: 1px solid rgba(245,158,11,0.4); }
  .sev-low  { background: rgba(100,116,139,0.28); color: #E2E8F0; border: 1px solid #475569; }
  .badge-met { background: rgba(244,63,94,0.18); color: #FDA4AF; border: 1px solid rgba(244,63,94,0.35); }
  .badge-dis { background: rgba(245,158,11,0.15); color: #FCD34D; border: 1px solid rgba(245,158,11,0.35); }
  .badge-nc  { background: rgba(245,158,11,0.15); color: #FCD34D; border: 1px solid rgba(245,158,11,0.35); }
  .badge-nm  { background: #1E293B; color: #94A3B8; border: 1px solid #334155; }
  .bar-bg {
    width: 100%; height: 6px; border-radius: 999px; background: #1E293B; overflow: hidden; margin-top: 4px;
  }
  .bar-sps { height: 100%; background: #FB923C; border-radius: 999px; }
  .bar-ecs { height: 100%; background: #38BDF8; border-radius: 999px; }
  .action-box {
    background: rgba(14,165,233,0.10);
    border: 1px solid rgba(14,165,233,0.25);
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 0.78rem;
    color: #BAE6FD;
    margin-top: 8px;
  }
  table.soc-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.76rem;
    background: #060B16;
    border-radius: 8px;
    overflow: hidden;
  }
  table.soc-table th {
    text-align: left;
    padding: 8px 10px;
    color: #94A3B8;
    background: #080E1C;
    border-bottom: 1px solid #1E293B;
  }
  table.soc-table td {
    padding: 8px 10px;
    color: #E2E8F0;
    border-bottom: 1px solid rgba(30,41,59,0.6);
  }
</style>
"""

RULE_NAMES = {
    "A": "Rule A · Night Person",
    "B": "Rule B · Gate / Restricted",
    "C": "Rule C · Person Near Vehicle",
    "D": "Rule D · Group Running",
    "E": "Rule E · Repeat Vehicle",
}


def _load_demo_runs() -> dict[str, dict[str, Any]]:
    runs: dict[str, dict[str, Any]] = {}
    if DEMO_DATA_DIR.is_dir():
        for p in sorted(DEMO_DATA_DIR.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                label = f"{p.stem} — {data.get('video_name', p.stem)}"
                runs[label] = data
            except Exception:
                continue
    return runs


def _build_simulated_text_frame_result() -> dict[str, Any]:
    """Build a clearly labelled simulated text-frame scenario evaluated by real rules."""
    cfg = load_upload_alert_config()
    sim_tracks = [
        {
            "video_id": "SIM-TEXT-001",
            "track_id": "SIM-T1",
            "type": "person",
            "colour": "dark",
            "activity": "loitering (stationary)",
            "movement": "stationary",
            "is_wandering": False,
            "speed_px_s": 4.2,
            "description": "Simulated text-frame: person loitering near the main gate.",
            "first_seen": "00:00.0",
            "last_seen": "00:25.0",
            "first_seen_seconds": 0.0,
            "last_seen_seconds": 25.0,
            "duration": 25.0,
            "visits": 1,
            "nearby": [],
            "nearby_track_ids": [],
            "location": "main gate",
            "altitude": "20 m",
            "start_time": "00:01",
            "mean_confidence": 0.85,
            "majority_class_share": 1.0,
            "mean_box_height": 64.0,
            "frame_ids": ["SIM-F0001", "SIM-F0025", "SIM-F0050"],
            "best_frame": "SIM-F0025",
            "best_frame_url": None,
            "score_history": [
                {"frame_id": "SIM-F0001", "time": "00:00.0", "sps": 0.55, "ecs": 0.94},
                {"frame_id": "SIM-F0050", "time": "00:25.0", "sps": 0.70, "ecs": 0.94},
            ],
        }
    ]
    eval_res = evaluate_upload_alerts("SIM-TEXT-001", sim_tracks, cfg=cfg)
    for al in eval_res["alerts"]:
        al["time_seconds"] = 0.0
    frame_index = [
        {
            "video_id": "SIM-TEXT-001",
            "frame_id": "SIM-F0001",
            "time": "00:01 (00:00.0)",
            "time_seconds": 0.0,
            "objects": [{"track_id": "SIM-T1", "type": "person", "colour": "dark", "activity": "loitering (stationary)"}],
            "object_count": 1,
            "why_saved": "First appearance (#SIM-T1); Alert",
            "image_saved": False,
            "thumbnail_path": "",
        },
        {
            "video_id": "SIM-TEXT-001",
            "frame_id": "SIM-F0050",
            "time": "00:01 (00:25.0)",
            "time_seconds": 25.0,
            "objects": [{"track_id": "SIM-T1", "type": "person", "colour": "dark", "activity": "loitering (stationary)"}],
            "object_count": 1,
            "why_saved": "Alert; Clearest view",
            "image_saved": False,
            "thumbnail_path": "",
        },
    ]
    return {
        "run_id": "SIM-TEXT-001",
        "video_id": "SIM-TEXT-001",
        "video_name": "Simulated Text-Frame Scenario (No Video)",
        "is_simulated_text": True,
        "location": "main gate",
        "start_time": "00:01",
        "altitude": "20 m",
        "counts": {
            "frames_processed": 2,
            "frame_images_saved": 0,
            "unique_tracks": 1,
            "class_counts": {
                "person": {"most_visible_at_once": 1, "estimated_unique": 1},
                "car": {"most_visible_at_once": 0, "estimated_unique": 0},
                "bike": {"most_visible_at_once": 0, "estimated_unique": 0},
                "truck": {"most_visible_at_once": 0, "estimated_unique": 0},
            },
            "alerts": len(eval_res["alerts"]),
        },
        "activity_log": sim_tracks,
        "frame_index": frame_index,
        "alerts": eval_res["alerts"],
        "decision_report": eval_res["decision_report"],
        "summary": "Simulated text-frame scenario: person loitering at the main gate at 00:01 for 25.0 s (evaluated by the real rule engine).",
        "annotated_video_path": "",
    }


def _mmss_to_int_sec(mmss: str) -> int:
    try:
        parts = str(mmss).strip().split(":")
        if len(parts) == 2:
            return max(0, int(float(parts[0]) * 60 + float(parts[1])))
    except Exception:
        pass
    return 0


def _alert_plain_title(al: dict[str, Any]) -> str:
    rule = str(al.get("rule", ""))
    tr = str(al.get("time_range", "")).replace(" -> ", "-")
    if rule == "A":
        return f"Person at night - {tr}"
    if rule == "B":
        return f"Person at gate or restricted area - {tr}"
    if rule == "C":
        return f"Person near vehicle - {tr}"
    if rule == "D":
        pk = al.get("peak_people_count") or len(al.get("track_ids") or [])
        return f"{pk} people running, {tr} (peak {pk})"
    if rule == "E":
        return f"Repeat vehicle visits - {tr}"
    return f"{RULE_NAMES.get(rule, 'Rule ' + rule)} - {tr}"


def main() -> None:
    st.set_page_config(page_title="Sentinel Tactical SOC", layout="wide")
    st.markdown(SOC_CSS, unsafe_allow_html=True)

    demo_runs = _load_demo_runs()
    sim_label = "Simulated text-frame scenario: person loitering at main gate (00:01)"
    options = list(demo_runs.keys()) + [sim_label]

    with st.sidebar:
        st.markdown("### Sentinel Controls")
        selected_label = st.selectbox("Select Video / Scenario", options)
        view_tab = st.radio("Dashboard View", ["Upload Drone Video (Real)", "Alerts & Evidence"])

    data = _build_simulated_text_frame_result() if selected_label == sim_label else demo_runs[selected_label]

    if "video_start_sec" not in st.session_state:
        st.session_state["video_start_sec"] = 0
    if st.session_state.get("last_selected") != selected_label:
        st.session_state["last_selected"] = selected_label
        st.session_state["video_start_sec"] = 0

    alerts = data.get("alerts", [])
    counts = data.get("counts", {})
    cc = counts.get("class_counts", {})
    dr = data.get("decision_report", {})

    # Top Tactical SOC Header Bar
    st.markdown(
        f"""
        <div class="soc-header">
          <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
            <span class="soc-title">SENTINEL TACTICAL SOC</span>
            <span class="soc-pill">REAL VIDEO · VISDRONE YOLO11M</span>
            <span class="soc-pill" style="border-color:rgba(245,158,11,0.4);color:#FCD34D;">
              Alerts ({len(alerts)})
            </span>
          </div>
          <div style="font-family:monospace;font-size:0.74rem;color:#94A3B8;">
            Run: <strong style="color:#E2E8F0;">{html.escape(str(data.get('run_id')))}</strong> ·
            Location: <strong style="color:#E2E8F0;">{html.escape(str(data.get('location', 'unknown')))}</strong> ·
            Time: <strong style="color:#E2E8F0;">{html.escape(str(data.get('start_time', 'unknown')))}</strong> ·
            Alt: <strong style="color:#E2E8F0;">{html.escape(str(data.get('altitude', 'unknown')))}</strong>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if data.get("is_simulated_text"):
        st.warning(
            "SIMULATED TEXT-FRAME SCENARIO — Person loitering at main gate at 00:01 (25 s). "
            "Processed by the real Sentinel rule engine (no video file)."
        )
    elif (
        str(data.get("location", "unknown")).lower() != "unknown"
        or str(data.get("start_time", "unknown")).lower() != "unknown"
        or str(data.get("altitude", "unknown")).lower() != "unknown"
    ):
        st.info(
            f"Simulated telemetry — Time: {data.get('start_time', 'unknown')} | "
            f"Location: {data.get('location', 'unknown')} | "
            f"Altitude: {data.get('altitude', 'unknown')}"
        )

    if view_tab == "Alerts & Evidence":
        st.markdown('<div class="soc-panel"><div class="soc-sec-title" style="color:#FDA4AF;">Alerts &amp; Evidence Workspace</div></div>', unsafe_allow_html=True)
        if not alerts:
            st.info(f"{dr.get('headline', 'No alert raised')}: " + " ".join(dr.get("sentences", [])))
        else:
            for idx, al in enumerate(alerts):
                sev = str(al.get("severity", "low")).lower()
                sev_cls = "sev-high" if sev == "high" else ("sev-med" if sev == "medium" else "sev-low")
                sps = float(al.get("peak_sps", al.get("sps", 0)))
                ecs = float(al.get("ecs", 0))
                tids = ", ".join(f"#{t}" for t in (al.get("track_ids") or []))
                st.markdown(
                    f"""
                    <div class="alert-card">
                      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
                        <div style="display:flex;align-items:center;gap:8px;">
                          <span class="badge {sev_cls}">{html.escape(sev)}</span>
                          <span class="soc-pill">{html.escape(RULE_NAMES.get(str(al.get('rule')), 'Rule'))}</span>
                          <span style="font-family:monospace;font-size:0.76rem;color:#94A3B8;">{html.escape(str(al.get('time_range')))}</span>
                        </div>
                        <span style="font-family:monospace;font-size:0.72rem;color:#34D399;">{html.escape(str(al.get('status', 'confirmed')))}</span>
                      </div>
                      <div style="font-size:0.95rem;font-weight:600;color:#F8FAFC;margin-bottom:4px;">{html.escape(_alert_plain_title(al))}</div>
                      <div style="font-size:0.82rem;color:#CBD5E1;"><strong>Why:</strong> {html.escape(str(al.get('reason', '')))}</div>
                      <div class="action-box"><strong>Recommended action:</strong> {html.escape(str(al.get('recommended_action', '')))}</div>
                      <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:10px;">
                        <div>
                          <div style="display:flex;justify-content:space-between;font-size:0.74rem;"><span style="color:#94A3B8;">Security Pressure (SPS)</span><strong style="color:#FDBA74;">{sps:.2f}</strong></div>
                          <div class="bar-bg"><div class="bar-sps" style="width:{min(100,int(sps*100))}%;"></div></div>
                        </div>
                        <div>
                          <div style="display:flex;justify-content:space-between;font-size:0.74rem;"><span style="color:#94A3B8;">Evidence Confidence (ECS)</span><strong style="color:#7DD3FC;">{ecs:.2f}</strong></div>
                          <div class="bar-bg"><div class="bar-ecs" style="width:{min(100,int(ecs*100))}%;"></div></div>
                        </div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                with st.expander(f"Details (track IDs & score terms) — {al.get('alert_id')}"):
                    st.write("**Track IDs:**", tids or "none")
                    st.json({"sps_terms": al.get("sps_terms", {}), "ecs_terms": al.get("ecs_terms", {})})
        return

    # MAIN VIEW: Video + Alerts side by side
    col_vid, col_al = st.columns([3, 2])
    with col_vid:
        demo_vid = DEMO_DATA_DIR / f"{data.get('run_id')}_annotated.mp4"
        vpath = demo_vid if demo_vid.is_file() else Path(str(data.get("annotated_video_path") or ""))
        if not vpath.is_file() and not data.get("is_simulated_text"):
            cand_samples = sorted((Path(_REPO_ROOT) / "data" / "samples").glob("*.mp4"))
            if cand_samples:
                vpath = cand_samples[0]
        if vpath.is_file():
            st.video(str(vpath), start_time=int(st.session_state["video_start_sec"]))
            st.caption(f"Video ID: {data.get('video_id')} · Playback start: {st.session_state['video_start_sec']}s · {counts.get('frames_processed', 0)} frames")
        else:
            st.info("Text-frame scenario only — no video file attached.")

    with col_al:
        st.markdown('<div class="soc-sec-title" style="color:#FDA4AF;">Alerts With Video</div>', unsafe_allow_html=True)
        if not alerts:
            st.info(f"**{dr.get('headline', 'No alert raised')}**")
            for s in dr.get("sentences", []):
                st.write(f"- {s}")
        else:
            for idx, al in enumerate(alerts):
                sev = str(al.get("severity", "low")).lower()
                sev_cls = "sev-high" if sev == "high" else ("sev-med" if sev == "medium" else "sev-low")
                sps = float(al.get("peak_sps", al.get("sps", 0)))
                ecs = float(al.get("ecs", 0))
                t_sec = int(al.get("time_seconds") or _mmss_to_int_sec(al.get("first_seen", "00:00.0")))
                st.markdown(
                    f"""
                    <div class="alert-card">
                      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:6px;">
                        <span class="badge {sev_cls}">{html.escape(sev)}</span>
                        <span class="soc-pill">{html.escape(RULE_NAMES.get(str(al.get('rule')), 'Rule'))}</span>
                        <span style="font-family:monospace;font-size:0.72rem;color:#94A3B8;">{html.escape(str(al.get('time_range')))}</span>
                      </div>
                      <div style="font-weight:600;color:#F8FAFC;font-size:0.86rem;margin-bottom:4px;">{html.escape(_alert_plain_title(al))}</div>
                      <div style="font-size:0.76rem;color:#CBD5E1;">{html.escape(str(al.get('reason', ''))[:220])}</div>
                      <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:8px;">
                        <div>
                          <div style="display:flex;justify-content:space-between;font-size:0.7rem;"><span style="color:#94A3B8;">SPS</span><strong style="color:#FDBA74;">{sps:.2f}</strong></div>
                          <div class="bar-bg"><div class="bar-sps" style="width:{min(100,int(sps*100))}%;"></div></div>
                        </div>
                        <div>
                          <div style="display:flex;justify-content:space-between;font-size:0.7rem;"><span style="color:#94A3B8;">ECS</span><strong style="color:#7DD3FC;">{ecs:.2f}</strong></div>
                          <div class="bar-bg"><div class="bar-ecs" style="width:{min(100,int(ecs*100))}%;"></div></div>
                        </div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(f"▶ Play from {al.get('first_seen', '00:00.0')}", key=f"play_{al.get('alert_id')}_{idx}"):
                    st.session_state["video_start_sec"] = t_sec
                    st.rerun()

    # 1. SUMMARY (7-card SOC grid)
    sev_high = sum(1 for a in alerts if str(a.get("severity", "")).lower() == "high")
    sev_med = sum(1 for a in alerts if str(a.get("severity", "")).lower() == "medium")
    sev_low = sum(1 for a in alerts if str(a.get("severity", "")).lower() == "low")
    p_cc = cc.get("person", {})
    b_cc = cc.get("bike", {})
    c_cc = cc.get("car", {})
    t_cc = cc.get("truck", {})
    st.markdown(
        f"""
        <div class="soc-panel">
          <div class="soc-sec-title" style="color:#7DD3FC;">1. Summary</div>
          <div style="font-size:0.82rem;color:#E2E8F0;">{html.escape(str(data.get('summary', '')))}</div>
          <div class="kpi-grid">
            <div class="kpi-card">
              <div class="kpi-lbl">People</div>
              <div class="kpi-val" style="color:#6EE7B7;">{p_cc.get('most_visible_at_once', 0)} <span style="font-size:0.65rem;font-weight:400;color:#94A3B8;">at once</span></div>
              <div class="kpi-sub">Est. unique: <strong style="color:#E2E8F0;">{p_cc.get('estimated_unique', 0)}</strong></div>
            </div>
            <div class="kpi-card">
              <div class="kpi-lbl">Bikes</div>
              <div class="kpi-val" style="color:#7DD3FC;">{b_cc.get('most_visible_at_once', 0)} <span style="font-size:0.65rem;font-weight:400;color:#94A3B8;">at once</span></div>
              <div class="kpi-sub">Est. unique: <strong style="color:#E2E8F0;">{b_cc.get('estimated_unique', 0)}</strong></div>
            </div>
            <div class="kpi-card">
              <div class="kpi-lbl">Cars</div>
              <div class="kpi-val" style="color:#FCD34D;">{c_cc.get('most_visible_at_once', 0)} <span style="font-size:0.65rem;font-weight:400;color:#94A3B8;">at once</span></div>
              <div class="kpi-sub">Est. unique: <strong style="color:#E2E8F0;">{c_cc.get('estimated_unique', 0)}</strong></div>
            </div>
            <div class="kpi-card">
              <div class="kpi-lbl">Trucks</div>
              <div class="kpi-val" style="color:#D8B4FE;">{t_cc.get('most_visible_at_once', 0)} <span style="font-size:0.65rem;font-weight:400;color:#94A3B8;">at once</span></div>
              <div class="kpi-sub">Est. unique: <strong style="color:#E2E8F0;">{t_cc.get('estimated_unique', 0)}</strong></div>
            </div>
            <div class="kpi-card" style="border-color:rgba(244,63,94,0.35);">
              <div class="kpi-lbl" style="color:#FDA4AF;">High Alerts</div>
              <div class="kpi-val" style="color:#FB7185;">{sev_high}</div>
            </div>
            <div class="kpi-card" style="border-color:rgba(245,158,11,0.35);">
              <div class="kpi-lbl" style="color:#FCD34D;">Medium Alerts</div>
              <div class="kpi-val" style="color:#FBBF24;">{sev_med}</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-lbl">Low Alerts</div>
              <div class="kpi-val" style="color:#E2E8F0;">{sev_low}</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. ALERT DECISION REPORT & ALL RULE EVALUATIONS
    sentences_html = "".join(
        f"<li style='margin-bottom:4px;color:#E2E8F0;'>{html.escape(str(s))}</li>"
        for s in (dr.get("sentences") or [])
    )
    table_rows_html = ""
    for re_item in (dr.get("rule_evaluations") or []):
        st_val = str(re_item.get("status", ""))
        if st_val == "passed":
            badge_cls, met_lbl = "badge-met", "MET"
        elif st_val == "disabled":
            badge_cls, met_lbl = "badge-dis", "DISABLED"
        elif st_val == "not checked":
            badge_cls, met_lbl = "badge-nc", "NOT CHECKED"
        else:
            badge_cls, met_lbl = "badge-nm", "NOT MET"
        sps_v = re_item.get("sps", "-")
        ecs_v = re_item.get("ecs", "-")
        score_txt = "-" if (st_val in {"not checked", "disabled"} or sps_v == "-") else f"{float(sps_v):.2f} / {float(ecs_v):.2f}"
        obj_txt = str(re_item.get("object_id", "none"))
        if len(obj_txt) > 28:
            obj_txt = obj_txt[:25] + "..."
        table_rows_html += (
            f"<tr>"
            f"<td><strong>{html.escape(RULE_NAMES.get(str(re_item.get('rule')), str(re_item.get('rule'))))}</strong></td>"
            f"<td><span class='badge {badge_cls}'>{met_lbl}</span></td>"
            f"<td>{html.escape(str(re_item.get('required_value', '')))}</td>"
            f"<td>{html.escape(str(re_item.get('actual_value', '')))}</td>"
            f"<td style='font-family:monospace;'>{html.escape(obj_txt)}</td>"
            f"<td style='font-family:monospace;'>{html.escape(str(re_item.get('time', '')))}</td>"
            f"<td style='font-family:monospace;text-align:right;'>{html.escape(score_txt)}</td>"
            f"</tr>"
        )
    st.markdown(
        f"""
        <div class="soc-panel">
          <div class="soc-sec-title" style="color:#E2E8F0;">2. Alert Decision Report — {html.escape(str(dr.get('headline', '')))}</div>
          <ul style="padding-left:18px;margin-bottom:12px;font-size:0.8rem;">{sentences_html}</ul>
          <table class="soc-table">
            <thead>
              <tr><th>Rule</th><th>Met?</th><th>Required</th><th>Observed / Actual</th><th>Object</th><th>Time</th><th style="text-align:right;">SPS / ECS</th></tr>
            </thead>
            <tbody>{table_rows_html}</tbody>
          </table>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 3. DETECTED OBJECTS
    act_log = data.get("activity_log", [])
    with st.expander(f"3. Detected Objects ({len(act_log)} unique tracks)", expanded=False):
        if act_log:
            obj_rows = [
                {
                    "ID": f"#{r.get('track_id')}",
                    "Type": r.get("type"),
                    "Activity": r.get("activity"),
                    "First Seen": r.get("first_seen"),
                    "Last Seen": r.get("last_seen"),
                    "Duration (s)": r.get("duration"),
                    "Confidence": r.get("mean_confidence"),
                }
                for r in act_log
            ]
            st.dataframe(pd.DataFrame(obj_rows), use_container_width=True, hide_index=True)

    # 4. FRAME INDEX & KEYWORD SEARCH
    st.markdown('<div class="soc-panel"><div class="soc-sec-title" style="color:#FCD34D;">4. Frame Index &amp; Keyword Search</div></div>', unsafe_allow_html=True)
    q = st.text_input("Search keywords (e.g. person, car, truck, 00:10-00:30)", key="fts_q")
    frame_index = data.get("frame_index", [])
    if q.strip():
        vid_id = str(data.get("video_id", ""))
        run_id = str(data.get("run_id", ""))
        index_video_frames_fts(vid_id, run_id, frame_index, act_log, alerts=alerts)
        sr = search_video_frames_fts(vid_id, q)
        st.caption(sr.get("message", ""))
        for m in sr.get("matches", [])[:12]:
            st.write(f"- **{m['frame_id']}** ({m['time']}): {m['why_matched']}")

    saved_frames = [f for f in frame_index if f.get("image_saved") and f.get("thumbnail_path") and Path(f["thumbnail_path"]).is_file()]
    st.caption(
        f"Text records indexed: {len(frame_index)} sampled frame(s) · "
        f"Key frames marked for save (first appearance, activity change, alert, clearest view, 5s interval): "
        f"{sum(1 for f in frame_index if f.get('image_saved'))}"
    )
    if saved_frames:
        cols = st.columns(4)
        for idx, fr in enumerate(saved_frames[:12]):
            with cols[idx % 4]:
                st.image(fr["thumbnail_path"], caption=f"{fr['frame_id']} ({fr['time']}) — {fr['why_saved']}")
    elif frame_index:
        idx_rows = [
            {
                "Frame": f.get("frame_id"),
                "Time": f.get("time"),
                "Objects": f.get("object_count", 0),
                "Why Saved": f.get("why_saved", ""),
            }
            for f in frame_index[:25]
        ]
        st.dataframe(pd.DataFrame(idx_rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
