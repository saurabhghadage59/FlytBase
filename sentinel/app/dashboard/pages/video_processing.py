"""Minimal Stage 5 video-processing page preserving all Stage 4 pages."""

from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from sentinel.app.config import PROJECT_ROOT, load_settings
from sentinel.app.perception import (
    DetectorConfig,
    FrameExtractionConfig,
    VideoProcessingService,
)
from sentinel.app.schemas import ZoneId
from sentinel.app.storage import DatabaseManager


def _load_runs(db_path: Path) -> list[dict]:
    if not db_path.is_file():
        return []
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='processing_runs';"
        ).fetchone()
        if not exists:
            return []
        rows = conn.execute(
            "SELECT * FROM processing_runs ORDER BY started_at DESC;"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _load_frames_for_run(db_path: Path, run_id: str) -> list[dict]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT vf.*, o.observation_id
            FROM video_frames vf
            LEFT JOIN observations o ON o.frame_id = vf.frame_id
            WHERE vf.processing_run_id = ?
            ORDER BY vf.original_frame_index ASC;
            """,
            (run_id,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _load_detections_for_frame(db_path: Path, frame_id: str) -> list[dict]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT detection_id, class_name, confidence, x_min, y_min, x_max, y_max "
            "FROM detections WHERE frame_id = ? ORDER BY confidence DESC;",
            (frame_id,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def render_video_processing() -> None:
    """Render minimal upload, configure, run, and inspect UI for real videos."""
    st.title("Video Processing (Stage 5)")
    st.caption(
        "Upload a real video file, extract frames, run pretrained YOLO object detection, "
        "and inspect original vs annotated images with detection metadata."
    )

    settings = load_settings()
    db_path = settings.database_path

    uploaded = st.file_uploader(
        "Upload video file",
        type=["mp4", "avi", "mov", "mkv", "m4v", "webm"],
    )
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        sampling = st.number_input(
            "Sampling interval (s)", min_value=0.25, max_value=30.0, value=1.0, step=0.25
        )
    with c2:
        max_frames = st.number_input(
            "Max frames", min_value=1, max_value=300, value=30, step=5
        )
    with c3:
        conf = st.slider("Detection confidence", 0.05, 0.95, 0.25, 0.05)
    with c4:
        zone_str = st.selectbox(
            "Assigned zone", options=[z.value for z in ZoneId], index=4
        )

    if uploaded is not None and st.button("Process Video", type="primary"):
        with tempfile.NamedTemporaryFile(
            suffix=Path(uploaded.name).suffix, delete=False
        ) as tmp:
            tmp.write(uploaded.getbuffer())
            tmp_path = Path(tmp.name)

        try:
            with st.spinner("Validating, extracting frames, and running YOLO inference..."):
                service = VideoProcessingService(
                    DatabaseManager(db_path),
                    data_root=PROJECT_ROOT / "data",
                    detector_config=DetectorConfig(confidence_threshold=float(conf)),
                    extraction_config=FrameExtractionConfig(
                        sampling_interval_seconds=float(sampling),
                        max_frames=int(max_frames),
                    ),
                )
                result = service.process_video(
                    tmp_path,
                    original_filename=uploaded.name,
                    zone=ZoneId(zone_str),
                    persist_to_core_tables=True,
                )
            if result.status == "failed":
                st.error(f"Processing failed: {'; '.join(result.errors)}")
            else:
                st.success(
                    f"Run `{result.processing_id}` finished ({result.status}) on "
                    f"`{result.execution_device}` — {result.total_processed_frames} frames, "
                    f"{result.total_detection_instances} detection instances "
                    f"in {result.processing_duration_seconds:.2f}s."
                )
                if result.video_metadata:
                    st.json(result.video_metadata.model_dump(mode="json"))
        finally:
            tmp_path.unlink(missing_ok=True)

    st.markdown("---")
    st.subheader("Completed Processing Runs")
    runs = _load_runs(db_path)
    if not runs:
        st.info("No real video processing runs recorded yet.")
        return

    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Run ID": r["processing_id"],
                    "Video ID": r["video_id"],
                    "Model": r["model_name"],
                    "Device": r["execution_device"],
                    "Status": r["status"],
                    "Frames": r["total_processed_frames"],
                    "Detections": r["total_detection_instances"],
                    "Duration (s)": r["processing_duration_seconds"],
                }
                for r in runs
            ]
        ),
        width="stretch",
        hide_index=True,
    )

    selected_run = st.selectbox(
        "Inspect frames from run", options=[r["processing_id"] for r in runs]
    )
    frames = _load_frames_for_run(db_path, selected_run)
    if not frames:
        st.info("No extracted frames stored for this run.")
        return

    selected_frame_id = st.selectbox(
        "Select frame", options=[f["frame_id"] for f in frames]
    )
    frame = next(f for f in frames if f["frame_id"] == selected_frame_id)
    st.write(
        f"**Frame Index:** `{frame['original_frame_index']}` | "
        f"**Source Timestamp (ms):** `{frame['source_timestamp_ms']}` | "
        f"**Observation Ref:** `{frame.get('observation_id') or 'none'}`"
    )

    col_orig, col_ann = st.columns(2)
    orig_path = Path(frame["original_path"])
    ann_path = Path(frame["annotated_path"]) if frame.get("annotated_path") else None
    with col_orig:
        st.write("**Original Frame**")
        if orig_path.is_file():
            st.image(str(orig_path), width="stretch")
    with col_ann:
        st.write("**Annotated Frame**")
        if ann_path and ann_path.is_file():
            st.image(str(ann_path), width="stretch")

    dets = _load_detections_for_frame(db_path, selected_frame_id)
    if dets:
        st.dataframe(pd.DataFrame(dets), width="stretch", hide_index=True)
    else:
        st.caption("Zero supported objects detected in this frame.")
