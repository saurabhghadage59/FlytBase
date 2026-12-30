"""Sentinel — Drone Security Analyst Streamlit App.

Displays reprocessed sample video results from ``data/demo_data/`` alongside
a clearly labelled simulated text-frame scenario evaluated by the real rule engine.

Launch:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pandas as pd
import streamlit as st

from sentinel.app.dashboard.styles import inject_soc_theme
from sentinel.app.perception.frame_search import (
    index_video_frames_fts,
    search_video_frames_fts,
)
from sentinel.app.perception.upload_alerts import (
    evaluate_upload_alerts,
    load_upload_alert_config,
)

DEMO_DATA_DIR = Path(_REPO_ROOT) / "data" / "demo_data"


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
            "altitude": "25m",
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
        "altitude": "25m",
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


def main() -> None:
    st.set_page_config(page_title="Sentinel — Drone Security Analyst", layout="wide")
    inject_soc_theme()
    st.markdown(
        """
        <div style="display:flex;align-items:center;justify-content:space-between;
                    padding:12px 16px;margin-bottom:14px;border-radius:10px;
                    background:#080E1C;border:1px solid #1E293B;">
          <div>
            <span style="font-size:1.15rem;font-weight:700;color:#38BDF8;letter-spacing:0.04em;">
              SENTINEL TACTICAL SOC
            </span>
            <span style="margin-left:10px;font-size:0.78rem;color:#94A3B8;">
              Context-Aware Drone Security Analyst · VisDrone YOLO11m + Deterministic SPS/ECS
            </span>
          </div>
          <span style="font-size:0.75rem;padding:3px 10px;border-radius:999px;
                       background:#0F172A;border:1px solid #38BDF855;color:#7DD3FC;">
            PRECOMPUTED DEMO &amp; LIVE RULES
          </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    demo_runs = _load_demo_runs()
    sim_label = "Simulated text-frame scenario: person loitering at main gate (00:01)"
    options = list(demo_runs.keys()) + [sim_label]

    selected_label = st.sidebar.selectbox("Select Video / Scenario", options)
    if selected_label == sim_label:
        data = _build_simulated_text_frame_result()
    else:
        data = demo_runs[selected_label]

    if "video_start_sec" not in st.session_state:
        st.session_state["video_start_sec"] = 0
    if st.session_state.get("last_selected") != selected_label:
        st.session_state["last_selected"] = selected_label
        st.session_state["video_start_sec"] = 0

    if data.get("is_simulated_text"):
        st.warning(
            "SIMULATED TEXT-FRAME SCENARIO — Person loitering at main gate at 00:01 (25 s). "
            "Evaluated directly by the real Sentinel rule engine (no real video)."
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

    # Top Summary & Counts
    counts = data.get("counts", {})
    cc = counts.get("class_counts", {})
    st.caption(
        f"Run: {data.get('run_id')} | Video ID: {data.get('video_id')} | "
        f"Location: {data.get('location', 'unknown')} | Time: {data.get('start_time', 'unknown')} | "
        f"Frames: {counts.get('frames_processed', 0)} | Saved images: {counts.get('frame_images_saved', 0)}"
    )
    st.write(data.get("summary", ""))

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("People (at once / unique)", f"{cc.get('person', {}).get('most_visible_at_once', 0)} / {cc.get('person', {}).get('estimated_unique', 0)}")
    c2.metric("Cars (at once / unique)", f"{cc.get('car', {}).get('most_visible_at_once', 0)} / {cc.get('car', {}).get('estimated_unique', 0)}")
    c3.metric("Bikes (at once / unique)", f"{cc.get('bike', {}).get('most_visible_at_once', 0)} / {cc.get('bike', {}).get('estimated_unique', 0)}")
    c4.metric("Trucks (at once / unique)", f"{cc.get('truck', {}).get('most_visible_at_once', 0)} / {cc.get('truck', {}).get('estimated_unique', 0)}")
    c5.metric("Alerts", len(data.get("alerts", [])))

    # Video + Alerts side-by-side
    st.subheader("Video & Alerts")
    col_vid, col_al = st.columns([3, 2])
    with col_vid:
        vpath = Path(str(data.get("annotated_video_path") or ""))
        if not vpath.is_file() and not data.get("is_simulated_text"):
            # Fallback to original sample clip if annotated mp4 path isn't present
            cand_samples = sorted((Path(_REPO_ROOT) / "data" / "samples").glob("*.mp4"))
            if cand_samples:
                vpath = cand_samples[0]
        if vpath.is_file():
            st.video(str(vpath), start_time=int(st.session_state["video_start_sec"]))
            st.caption(f"Playback start: {st.session_state['video_start_sec']}s")
        else:
            st.info("Text-frame scenario only — no video file attached.")

    with col_al:
        alerts = data.get("alerts", [])
        dr = data.get("decision_report", {})
        if not alerts:
            st.info(f"**{dr.get('headline', 'No alert raised')}**")
            for s in dr.get("sentences", []):
                st.write(f"- {s}")
        else:
            for idx, al in enumerate(alerts):
                t_sec = int(al.get("time_seconds") or _mmss_to_int_sec(al.get("first_seen", "00:00.0")))
                with st.container(border=True):
                    st.markdown(
                        f"**[{al.get('severity', '').upper()}] Rule {al.get('rule')}** · `{al.get('time_range')}`"
                    )
                    st.write(al.get("reason", ""))
                    st.caption(
                        f"SPS: {al.get('peak_sps', al.get('sps', 0)):.2f} | "
                        f"ECS: {al.get('ecs', 0):.2f} | Status: {al.get('status', '')}"
                    )
                    st.write(f"**Action:** {al.get('recommended_action', '')}")
                    if st.button(f"Play from {al.get('first_seen', '00:00.0')}", key=f"play_{al.get('alert_id')}_{idx}"):
                        st.session_state["video_start_sec"] = t_sec
                        st.rerun()

    # Every Rule Evaluation Table (met or not, actual and required)
    st.subheader("Rule Evaluations (All Rules A–E)")
    rule_rows = []
    for re_item in (data.get("decision_report", {}).get("rule_evaluations") or []):
        st_val = str(re_item.get("status", ""))
        met_label = "MET" if st_val == "passed" else ("DISABLED" if st_val == "disabled" else ("NOT CHECKED" if st_val == "not checked" else "NOT MET"))
        rule_rows.append(
            {
                "Rule": re_item.get("rule"),
                "Met?": met_label,
                "Required": re_item.get("required_value"),
                "Actual": re_item.get("actual_value"),
                "Object": re_item.get("object_id"),
                "Time": re_item.get("time"),
                "SPS": re_item.get("sps"),
                "ECS": re_item.get("ecs"),
            }
        )
    if rule_rows:
        st.dataframe(pd.DataFrame(rule_rows), use_container_width=True, hide_index=True)

    # Keyword Search over stored frame text records + Saved Images
    st.subheader("Search Sampled Frames & Saved Key Images")
    q = st.text_input("Search keywords (e.g. person, car, truck, 00:10-00:30)", key="fts_q")
    frame_index = data.get("frame_index", [])
    if q.strip():
        vid_id = str(data.get("video_id", ""))
        run_id = str(data.get("run_id", ""))
        index_video_frames_fts(vid_id, run_id, frame_index, data.get("activity_log", []), alerts=alerts)
        sr = search_video_frames_fts(vid_id, q)
        st.caption(sr.get("message", ""))
        for m in sr.get("matches", [])[:12]:
            st.write(f"- **{m['frame_id']}** ({m['time']}): {m['why_matched']}")

    saved_frames = [f for f in frame_index if f.get("image_saved") and f.get("thumbnail_path") and Path(f["thumbnail_path"]).is_file()]
    st.caption(
        f"Text records indexed: {len(frame_index)} sampled frame(s) | "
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
