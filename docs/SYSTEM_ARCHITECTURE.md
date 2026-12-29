# Sentinel System Architecture

```text
REAL VIDEO (.mp4/.avi/...)
       │
       ▼
VideoValidator  ──►  VideoReader  ──►  FrameExtractor (disk JPG/PNG)
                                              │
                                              ▼
                               YoloObjectDetector (yolo11n.pt, CPU)
                                  ┌───────────┴───────────┐
                                  ▼                       ▼
                           FrameAnnotator         PerceptionAdapter
                       (annotated preview)     (Frame + Observation)
                                                          │
                                                          ▼
                                             SQLite Persistence Layer
                                       (videos, runs, video_frames, detections,
                                        frames, observations, telemetry)
                                                          │
                                                          ▼
                                    Stage 2 Temporal Intelligence Engine
                                    (UNCHANGED correlation & lifecycle)
                                                          │
                                                          ▼
                                     Stage 3 Security Intelligence
                                     (UNCHANGED SPS / ECS / Evidence / Alerts)
                                                          │
                                                          ▼
                                     Stage 7 Modern SOC Dashboard
                                       (Streamlit + Plotly, read-only)
```

## Protected Intelligence Formulas (Unchanged Across Stages 3–10)

- **Security Pressure Score (SPS):** `0.30*P + 0.25*Z + 0.20*T + 0.15*R + 0.10*M`
- **Evidence Confidence Score (ECS):** `0.40*V + 0.30*C + 0.20*T + 0.10*Q`
- **Zone Sensitivity Source of Truth:** `ZONE_REGISTRY` in `sentinel/app/config.py`
- **Alert Rules:** `RULE_A` through `RULE_E` in `sentinel/app/scoring/alerts.py`
