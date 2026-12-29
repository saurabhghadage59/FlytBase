# SENTINEL — Final Technical Report
## Video-First Context-Aware Drone Security Analyst

**Assignment:** FlytBase Agentic AI Engineer Hiring Assignment  
**Date:** 29 December 2026  
**Repository Root:** `C:\Users\ASUS\Desktop\FlytBase`

---

## 1. Executive Summary

Sentinel is an end-to-end, modular Python prototype that processes real drone/camera video footage into validated object detections, structured observations, temporally correlated events, explainable **Security Pressure Scores (SPS)**, independent **Evidence Confidence Scores (ECS)**, and evidence-backed operator alerts — surfaced through a dark **Security Operations Center (SOC)** Streamlit dashboard.

Key engineering outcomes:
- **End-to-end real video perception:** OpenCV validation & frame extraction + pretrained **Ultralytics YOLO11n** inference (`yolo11n.pt`, `ultralytics 8.4.264`, `torch 2.16.0+cpu`, `cv2 5.1.0`) on `person-bicycle-car-detection.mp4` (`768×432`, `12 FPS`, `53.917s`).
- **Strictly preserved intelligence engine:** SPS (`0.30P + 0.25Z + 0.20T + 0.15R + 0.10M`), ECS (`0.40V + 0.30C + 0.20T + 0.10Q`), temporal correlation thresholds, lifecycle rules, and alert rules remained unchanged across Stages 3–10.
- **Honest, evidence-first results:** Real video run processed **`27/27` frames** in **`7.355s`** on CPU, producing **`13` detection instances** (`person: 8`, `car: 4`, `bicycle: 1`), **`17` zero-detection frames**, **`27` events** (`SPS=13.75 NORMAL`, `ECS=80.5`), **`27` evidence bundles**, and **`0` manufactured alerts**.
- **Synthetic regression dataset verified separately:** `132` input frame records (`128` unique + `4` duplicates), `118` telemetry snapshots, `118` events, `12` alerts (`6 RULE_C`, `6 RULE_E`).
- **Automated quality verification:** **`56/56` pytest tests passing in `4.06s`** and **`12/12` Streamlit `AppTest` page renders** (6 pages × 2 datasets) with **zero exceptions**.

---

## 2. Problem Statement & Objectives

Raw object detectors generate frame-by-frame bounding boxes without temporal context, zone sensitivity, time-of-day risk, or evidence completeness — leading to alert fatigue and opaque decisions. Sentinel addresses this by separating:

1. **Detector confidence** (raw neural-network box probability in one frame)
2. **Evidence Confidence Score (ECS)** (quality, consistency, timestamp/telemetry completeness, and structured fields)
3. **Security Pressure Score (SPS)** (rule-based contextual pressure over time, zone, schedule, repetition, and deterministic movement rules)

No detection is treated as an automatic threat, no identity is fabricated, and no autonomous security action is taken.

---

## 3. System Architecture

```text
REAL VIDEO -> VideoValidator -> VideoReader -> FrameExtractor (disk JPG/PNG)
           -> YoloObjectDetector (yolo11n.pt, CPU)
              ├── FrameAnnotator (separate annotated previews)
              └── PerceptionAdapter (Frame + Observation contracts)
           -> SQLite Persistence (videos, runs, video_frames, detections,
                                  frames, observations, telemetry)
           -> Stage 2 Temporal Intelligence (correlation, memory, lifecycle)
           -> Stage 3 Security Intelligence (SPS, ECS, evidence bundles, alerts)
           -> Stage 7 Modern Dark SOC Dashboard (Streamlit + Plotly, read-only)
```

---

## 4. Protected Scoring Formulas

- **SPS:** `SPS = 0.30*P + 0.25*Z + 0.20*T + 0.15*R + 0.10*M`
  - `P`: Persistence (`0–300s` linear `0–100`)
  - `Z`: Zone sensitivity (single authoritative `ZONE_REGISTRY`)
  - `T`: Time risk (`10` operating / `50` outside / `100` restricted, `ZoneInfo`-aware)
  - `R`: Repetition (unique obs count within `900s`, cap `5`)
  - `M`: Deterministic movement rules (`M1–M4`; missing telemetry never penalized)
- **Bands:** `0–24 NORMAL`, `25–49 WATCH`, `50–74 ELEVATED`, `75–100 HIGH` (prototype hypotheses)
- **ECS:** `ECS = 0.40*V + 0.30*C + 0.20*T + 0.10*Q`
  - `V`: Observation quality (`complete=100`, `incomplete=40`, `conflicting=20`)
  - `C`: Consistency across observations (single-obs baseline `75`)
  - `T`: Timestamp validity (`40%`) + telemetry completeness (`60%`)
  - `Q`: Structured evidence completeness (`6` canonical fields)

---

## 5. Real-Video Experiment Results (`real_video_experiment.db`)

| Metric | Value |
| --- | --- |
| Source video | `person-bicycle-car-detection.mp4` (`intel-iot-devkit/sample-videos`) |
| Video ID / Run ID | `VID-452B11B7E0EF` / `RUN-VID-452B11B7E0EF-yolo11n_pt-c25-i640-s20` |
| Resolution / FPS / Duration | `768×432` / `12.0 FPS` / `53.917s` (`647` frames) |
| Model / Device | `yolo11n.pt (ultralytics 8.4.264)` / `cpu` (`torch 2.16.0+cpu`) |
| Config | `conf=0.25`, `imgsz=640`, `sampling_interval=2.0s` |
| Frames extracted / processed | `27 / 27` in **`7.355s`** (~`0.27s`/frame) |
| Detection instances | **`13`** (`person: 8`, `car: 4`, `bicycle: 1`) |
| Zero-detection frames | `17` |
| Downstream Stage 2/3 | `27` events (`observed`), `27` bundles, `135` rule evals, **`0` alerts** |
| Representative scores | `SPS = 13.75 (NORMAL)`, `ECS = 80.50` |

Representative detections:
- `VID-452B11B7E0EF-F00002` (`2000ms`): `person` (`90.81%`, bbox `[520.53, 325.14, 579.39, 432.0]`)
- `VID-452B11B7E0EF-F00010` (`18000ms`): `car` (`90.73%`, bbox `[0.30, 105.33, 158.81, 239.12]`)
- `VID-452B11B7E0EF-F00025` (`48000ms`): `car` (`87%`), `bicycle` (`61.52%`), `person` (`51.66%`)

---

## 6. Synthetic Regression Results (`sentinel.db`)

- **Ingestion:** `132` input frames → `128` stored, `4` duplicates skipped, `118` telemetry records, `0` invalid.
- **Temporal correlation:** `118` events (`observed: 80`, `monitoring: 36`, `resolved: 2`), `10` linked observations, `12` uncertain splits, `158` lifecycle transitions.
- **Scoring & alerts:** SPS `13.75–50.50` (mean `27.60`), ECS `44.00–100.00` (mean `87.54`), bands `NORMAL: 67`, `WATCH: 45`, `ELEVATED: 6`, `HIGH: 0`, alerts `12` (`RULE_C: 6`, `RULE_E: 6`).

---

## 7. Verification & Testing

- **`python -m pytest -v`:** **`56 passed in 4.06s`** across all test modules (`test_config`, `test_schemas`, `test_dataset`, `test_ingestion`, `test_database`, `test_temporal_intelligence`, `test_scoring_and_alerts`, `test_dashboard_service`, `test_perception`, `test_video_integration`).
- **Streamlit `AppTest`:** `12/12` page renders (6 pages × 2 datasets) returned `exceptions=[]`.

---

## 8. Limitations & Future Work

- **No cross-frame object tracking / re-ID:** Detection counts are per-frame instances only; adding ByteTrack/OC-SORT would enable genuine multi-frame persistence on real videos.
- **No ground-truth annotations on the sample video:** Precision, recall, mAP, and accuracy are intentionally **not** claimed.
- **CPU execution:** Default PyTorch pip wheel installed `torch 2.16.0+cpu` (`cuda_available=False`); CUDA wheel enables GPU acceleration on RTX 3050.
- **Encryption at rest:** Standard Python `sqlite3` is used for zero-native-friction prototyping; SQLCipher (AES-256) or disk encryption is recommended in production.
- **External deployment & voiceover:** Public cloud URL and 5–8 min voiceover video require user authentication/recording (`docs/DEPLOYMENT_GUIDE.md`, `docs/DEMO_VIDEO_SCRIPT.md`).
