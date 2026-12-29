# Sentinel — 7-Minute Demo Video Script (Student Voiceover)

> **Important:** The assignment requires a **5–8 minute video with your own voiceover**. This script is written as a natural ~7-minute walkthrough matched to the actual implemented system.

---

### 0:00–0:40 — Introduction & Problem Statement
- **Screen:** Sentinel **Command Center** (Real Video Experiment selected).
- **Voiceover:** Introduce Sentinel as a context-aware drone security analyst prototype built for the FlytBase Agentic AI Engineer assignment. Explain the core problem: raw object detections alone cause alert fatigue — an analyst needs temporal context, transparent security pressure scoring, independent evidence confidence, and traceable visual proof.

### 0:40–1:30 — Architecture Overview
- **Screen:** `docs/SYSTEM_ARCHITECTURE.md` diagram (or Page 1 hero & score cards).
- **Voiceover:** Walk through the modular Python pipeline: Real Video → OpenCV Validation & Frame Extraction → Pretrained Ultralytics YOLO11n → Visual Perception Adapter → SQLite → Unchanged Temporal Correlation & Event Memory → Unchanged SPS & ECS Scoring → Evidence Bundles & Deterministic Alert Rules → Modern Dark SOC Dashboard. Highlight that we **kept the intelligence engine strictly unchanged** when adding real video perception.

### 1:30–2:45 — Video Intelligence (Real Computer Vision Proof)
- **Screen:** **Video Intelligence** page.
- **Voiceover:** Show the real video metadata (`person-bicycle-car-detection.mp4`, `768×432`, `12 FPS`, `53.9s`). Select frames with detections (`2.0s` person `90.8%`, `18.0s` car `90.7%`, `48.0s` car + bicycle + person) and compare **Original Extracted Frame** vs **Annotated YOLO11n Frame**. Also select one zero-detection frame to prove empty frames are handled honestly. Mention CPU execution (`torch 2.16.0+cpu`, `7.355s` for `27` frames) and no tracking/identity claims.

### 2:45–4:15 — Observations, Event Memory, SPS & ECS
- **Screen:** **Event Intelligence** and **Security Analytics** pages.
- **Voiceover:** Show how each video frame maps cleanly to an `Observation`, an `Event`, an `EventScore`, and an `EvidenceBundle`. Explain why the real-video run produced `27` separate `NORMAL` events (`SPS=13.75`, `ECS=80.5`, `0` alerts): we refuse to force-merge frames without corroborating tracking attributes, and missing telemetry lowers `ECS` completeness rather than inventing fake GPS or anomalous movement.

### 4:15–5:30 — Alert Investigation (Synthetic Regression Dataset)
- **Screen:** Switch sidebar dataset to **Synthetic Regression Dataset** → **Alert Investigation**.
- **Voiceover:** Show the `12` evidence-backed alerts (`6` `RULE_C` elevated+strong evidence, `6` `RULE_E` evidence limitations). Pick an alert (e.g., `EVT-0063`) and show the separate **SPS** (`0.30P + 0.25Z + 0.20T + 0.15R + 0.10M`) and **ECS** (`0.40V + 0.30C + 0.20T + 0.10Q`) weighted contribution charts, frame/observation/telemetry IDs, and operator recommendation.

### 5:30–6:30 — Analyst Interface & Reliability
- **Screen:** **Analyst Interface** page.
- **Voiceover:** Run two deterministic grounded SQL queries (`What did Sentinel detect in real video frames?` and `Which events have the highest SPS?`). Emphasize zero hallucination and zero paid LLM API dependency. Mention the **56 passing pytest tests** and **12/12 clean AppTest page renders**.

### 6:30–7:00 — Limitations & Conclusion
- **Screen:** Back to **Command Center**.
- **Voiceover:** Summarize honest limitations (no cross-frame object tracking/re-ID yet, CPU wheel instead of CUDA, no ground-truth mAP evaluation claimed on the sample clip, prototype zone weights). Mention next steps (ByteTrack/OC-SORT tracking, CUDA wheel support, optional grounded LLM narration over retrieved evidence bundles). Close cleanly.

---

## Recording Checklist
- [ ] Record at 1080p, 16:9, clear microphone with your own voiceover.
- [ ] Target **5:30 – 7:30 minutes** (within the 5–8 min requirement).
- [ ] Start Streamlit cleanly with `$env:PYTHONPATH="."; streamlit run sentinel/app/dashboard/main.py`.
- [ ] Upload to YouTube (Unlisted) or Google Drive (Anyone with link can view) and add URL to `SUBMISSION_CHECKLIST.md`.
