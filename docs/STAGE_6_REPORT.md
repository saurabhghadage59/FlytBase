# Stage 6 Report — End-to-End Video Intelligence Integration

- **Module added:** `sentinel/app/perception/integration.py` (`VideoIntelligencePipeline`, `build_video_traceability_report`).
- **Script added:** `scripts/run_stage6_real_video_integration.py`.
- **Tests added:** `tests/test_video_integration.py`.
- **Protected logic:** Stage 2 correlation rules, Stage 3 SPS/ECS formulas, and alert rules remained **100% unchanged**.

## Actual Real-Video End-to-End Execution (`real_video_experiment.db`)

- **Video:** `VID-452B11B7E0EF` (`person-bicycle-car-detection.mp4`, `27` sampled frames, `13` detections)
- **Temporal Intelligence Output:** `27` observations considered → `27` events created (`status=observed`), `0` linked, `0` uncertain splits, `27` lifecycle transitions recorded.
- **Scoring & Alert Output:** `27` events scored, `27` evidence bundles saved, `135` alert rule evaluations (`27 × 5`), **`0` alerts raised** (honest outcome — all events remained `NORMAL`).
- **Representative Traceable Scores (Detection Frames):**
  - `VID-452B11B7E0EF-F00002` (`2000ms`, `person 0.91`) → `OBS-VID-452B11B7E0EF-F00002` → `EVT-0002` → `SPS=13.75 (NORMAL)` | `ECS=80.5` | `BND-EVT-0002`
  - `VID-452B11B7E0EF-F00010` (`18000ms`, `car 0.91`) → `OBS-VID-452B11B7E0EF-F00010` → `EVT-0010` → `SPS=13.75 (NORMAL)` | `ECS=80.5` | `BND-EVT-0010`
  - `VID-452B11B7E0EF-F00025` (`48000ms`, `car 0.87, bicycle 0.62, person 0.52`) → `OBS-VID-452B11B7E0EF-F00025` → `EVT-0025` → `SPS=13.75 (NORMAL)` | `ECS=80.5` | `BND-EVT-0025`

Why `SPS = 13.75` and `ECS = 80.5`?
- `SPS`: `P=0` (0s duration), `Z=35` (`parking`, ×0.25=8.75), `T=10` (operating hours, ×0.20=2.0), `R=20` (1 obs/5 cap, ×0.15=3.0), `M=0` → `13.75`.
- `ECS`: `V=100` (×0.40=40.0), `C=75` (single-obs baseline, ×0.30=22.5), `T=40` (valid timestamp, missing telemetry, ×0.20=8.0), `Q=100` (×0.10=10.0) → `80.5`.
- **Database isolation:** Synthetic `data/sentinel.db` remained completely untouched.
