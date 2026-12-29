"""Page 2: Video Intelligence — primary visual proof of real YOLO11n inference."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from sentinel.app.config import PROJECT_ROOT
from sentinel.app.dashboard.components.ui import render_kpi_card, render_section_title
from sentinel.app.dashboard.services.query_service import DashboardQueryService
from sentinel.app.perception import DetectorConfig, FrameExtractionConfig
from sentinel.app.perception.integration import VideoIntelligencePipeline
from sentinel.app.schemas import ZoneId
from sentinel.app.storage import DatabaseManager


def render_video_intelligence(service: DashboardQueryService) -> None:
    """Display video metadata, original vs annotated frames, and optional upload."""
    st.title("Video Intelligence")
    st.caption(
        "Inspect real extracted video frames, side-by-side YOLO11n bounding boxes, "
        "timestamps, detection confidences, and downstream event references."
    )

    runs = service.list_processing_runs()
    videos = service.list_videos()

    if runs:
        run_options = {
            r["processing_id"]: (
                f"{r['processing_id']} ({r['total_processed_frames']} frames, "
                f"{r['total_detection_instances']} dets, {r['execution_device']})"
            )
            for r in runs
        }
        selected_run_id = st.selectbox(
            "Select processing run",
            options=list(run_options.keys()),
            format_func=lambda rid: run_options[rid],
        )
        run = next(r for r in runs if r["processing_id"] == selected_run_id)
        vid = next((v for v in videos if v["video_id"] == run["video_id"]), None)

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Extracted / Processed", f"{run['total_processed_frames']}/{run['total_extracted_frames']}")
        with k2:
            render_kpi_card("Detection Instances", run["total_detection_instances"], subtitle="per-frame only")
        with k3:
            render_kpi_card("Inference Device", str(run["execution_device"]).upper())
        with k4:
            render_kpi_card("Duration (s)", f"{run['processing_duration_seconds']:.2f}s")

        if vid:
            with st.expander("Source Video Metadata & Processing Configuration", expanded=False):
                m1, m2 = st.columns(2)
                with m1:
                    st.write(f"**Video ID:** `{vid['video_id']}`")
                    st.write(f"**Original Filename:** `{vid['original_filename']}`")
                    st.write(f"**Resolution:** `{vid['width']} × {vid['height']}`")
                    st.write(f"**FPS:** `{vid['fps']}` | **Total Frames:** `{vid['total_frame_count']}`")
                    st.write(f"**Duration:** `{vid['duration_seconds']}s` | **Size:** `{vid['file_size_bytes']:,} bytes`")
                with m2:
                    st.write(f"**Model:** `{run['model_name']}`")
                    st.write(f"**Confidence Threshold:** `{run['confidence_threshold']}`")
                    st.write(f"**Inference Image Size:** `{run['img_size']}`")
                    st.write(f"**Sampling Interval:** `{run['sampling_interval_seconds']}s`")
                    st.write(f"**Status:** `{run['status']}`")

        only_det = st.checkbox("Show only frames with detections", value=False)
        frames = service.list_video_frames_with_detections(
            selected_run_id, only_with_detections=only_det
        )
        if not frames:
            st.info("No frames match this filter.")
        else:
            labels = {
                f["frame_id"]: (
                    f"{(f['source_timestamp_ms'] or 0.0)/1000.0:.1f}s — {f['frame_id']} "
                    f"({f['detection_count']} det{'s' if f['detection_count'] != 1 else ''})"
                )
                for f in frames
            }
            selected_fid = st.selectbox(
                "Select frame to inspect",
                options=list(labels.keys()),
                format_func=lambda fid: labels[fid],
            )
            frame = next(f for f in frames if f["frame_id"] == selected_fid)

            st.write(
                f"**Frame ID:** `{frame['frame_id']}` · "
                f"**Index:** `{frame['original_frame_index']}` · "
                f"**Timestamp:** `{(frame['source_timestamp_ms'] or 0.0):.0f} ms` · "
                f"**Observation:** `{frame.get('observation_id') or '—'}` · "
                f"**Event:** `{frame.get('event_id') or '—'}`"
            )

            col_orig, col_ann = st.columns(2)
            orig_path = Path(frame["original_path"])
            ann_path = Path(frame["annotated_path"]) if frame.get("annotated_path") else None
            with col_orig:
                render_section_title("Original Extracted Frame")
                if orig_path.is_file():
                    st.image(str(orig_path), width="stretch")
                else:
                    st.warning("Original image file not found on disk.")
            with col_ann:
                render_section_title("Annotated YOLO11n Frame")
                if ann_path and ann_path.is_file():
                    st.image(str(ann_path), width="stretch")
                else:
                    st.warning("Annotated image file not found on disk.")

            render_section_title("Detection Details")
            if frame["detections"]:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Detection ID": d["detection_id"],
                                "Class": d["class_name"],
                                "Confidence": f"{d['confidence']*100:.2f}%",
                                "x_min": d["x_min"],
                                "y_min": d["y_min"],
                                "x_max": d["x_max"],
                                "y_max": d["y_max"],
                            }
                            for d in frame["detections"]
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("Zero supported objects detected in this frame (legitimate empty result).")
    else:
        st.info(
            "The currently selected database does not contain real video runs yet. "
            "Switch to the **Real Video** database in the sidebar or upload a video below."
        )

    st.markdown("---")
    with st.expander("Process a New Video Clip (Explicit User Action)", expanded=False):
        uploaded = st.file_uploader(
            "Upload video file (MP4, AVI, MOV, MKV, WEBM)",
            type=["mp4", "avi", "mov", "mkv", "m4v", "webm"],
        )
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            sampling = st.number_input("Sampling interval (s)", 0.5, 30.0, 2.0, 0.5)
        with c2:
            max_frames = st.number_input("Max frames", 1, 120, 30, 5)
        with c3:
            conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
        with c4:
            zone_str = st.selectbox("Assigned zone", [z.value for z in ZoneId], index=1)

        if uploaded is not None and st.button("Run End-to-End Video Intelligence", type="primary"):
            max_bytes = 50 * 1024 * 1024
            if uploaded.size > max_bytes:
                st.error("Uploaded file exceeds the 50 MB prototype safety limit.")
                return
            with tempfile.NamedTemporaryFile(
                suffix=Path(uploaded.name).suffix, delete=False
            ) as tmp:
                tmp.write(uploaded.getbuffer())
                tmp_path = Path(tmp.name)
            try:
                with st.spinner("Running extraction, YOLO11n detection, temporal memory, and SPS/ECS..."):
                    pipe = VideoIntelligencePipeline(
                        DatabaseManager(service.db_path),
                        data_root=PROJECT_ROOT / "data",
                        detector_config=DetectorConfig(confidence_threshold=float(conf)),
                        extraction_config=FrameExtractionConfig(
                            sampling_interval_seconds=float(sampling),
                            max_frames=int(max_frames),
                        ),
                    )
                    res = pipe.process_video_end_to_end(
                        tmp_path,
                        original_filename=uploaded.name,
                        zone=ZoneId(zone_str),
                    )
                if res.processing.status == "failed":
                    st.error(f"Processing failed: {'; '.join(res.processing.errors)}")
                else:
                    st.success(
                        f"Completed `{res.processing.processing_id}`: "
                        f"{res.processing.total_processed_frames} frames, "
                        f"{res.processing.total_detection_instances} detections, "
                        f"{res.temporal.events_created if res.temporal else 0} events created."
                    )
                    st.cache_resource.clear()
                    st.rerun()
            finally:
                tmp_path.unlink(missing_ok=True)
