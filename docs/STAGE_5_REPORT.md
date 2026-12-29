# Sentinel — Stage 5 Implementation Report

**Stage:** 5 — Real Video Perception Engine  
**Status:** Complete  
**Date:** 2026-12-28

---

## 1. Summary

Implemented a modular, video-first computer vision perception pipeline under `sentinel/app/perception/` with OpenCV frame extraction, pretrained Ultralytics `yolo11n.pt` object detection, annotated preview generation, validated Pydantic contracts, SQLite persistence (`videos`, `processing_runs`, `video_frames`, `detections`), a minimal `Video Processing` dashboard page, unit/integration tests, and a **genuine end-to-end inference run** on real video footage.

**Architectural boundary preserved:** Stage 2 correlation rules, Stage 3 SPS/ECS formulas (`SPS = 0.30P + 0.25Z + 0.20T + 0.15R + 0.10M`, `ECS = 0.40V + 0.30C + 0.20T + 0.10Q`), and all alert rules remain untouched.

## 2. Dependencies Added

- `opencv-python-headless 5.1.0.95`
- `ultralytics 8.4.264` (installed `torch 2.16.0+cpu`, `torchvision 0.29.2+cpu`)

Note: Verified `torch.cuda.is_available() == False` with the default PyTorch CPU wheel. Inference executed on **`cpu`** and is reported honestly as CPU.

## 3. Genuine Video Experiment Results

- **Source:** `person-bicycle-car-detection.mp4` (`intel-iot-devkit/sample-videos`, `768×432`, `12.0 FPS`, `53.917s`, `647` frames)
- **Run ID:** `RUN-VID-452B11B7E0EF-yolo11n_pt-c25-i640-s20`
- **Frames extracted / processed:** `27 / 27` (`2.0s` sampling interval)
- **Execution device:** `cpu` | **Duration:** `7.355s`
- **Detection instances:** `13` (`person: 8`, `car: 4`, `bicycle: 1`) | **Zero-detection frames:** `17`
- **Database isolation:** Saved to `data/processing/real_video_experiment.db` (synthetic `data/sentinel.db` untouched).

## 4. Known Limitations

- No ground-truth labels for the sample video → no precision/recall/mAP/accuracy claimed.
- Per-frame detection instances only (no cross-frame object tracking / re-identification).
- CPU inference wheel installed (`torch 2.16.0+cpu`).
- Full intelligence integration (feeding real video detections through Stage 2/3 end-to-end) and modern SOC dashboard redesign belong to subsequent stages.
