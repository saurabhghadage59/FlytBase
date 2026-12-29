# Sentinel — Drone Security Analyst Agent

Sentinel is a deployable, video-first drone security analyst prototype that transforms **real video footage** (and optional text-frame scenarios with simulated telemetry) into validated detections, temporally correlated events, explainable **Security Pressure Scores (SPS)**, independent **Evidence Confidence Scores (ECS)**, traceable evidence bundles, and rule-based alerts — surfaced in Streamlit dashboards with a read-only analyst agent.

> **Key Principle:** Plain deterministic code decides alerts — never an LLM. The full demo runs cleanly **without any API key**.

## Architecture

```text
  Video (.mp4/.avi)  OR  Text Scenario ("blue truck at gate")
         │                       │
         ▼                       ▼
   OpenCV Extraction      Simulated Telemetry (labelled)
         │
         ▼
   YOLO11n + Tracking (person, bicycle, car, motorcycle, bus, truck)
         ├──► Annotated Frames (disk JPG/PNG)
         ├──► Optional Cached VLM (colour, type, activity JSON; no key needed)
         ▼
   Perception Adapter  ──►  Pydantic Contracts (Frame, Telemetry, Observation, Event, Evidence, Alert)
         │
         ▼
   SQLite Index (videos, runs, frames, detections, observations, events, scores, evidence, alerts)
         │
         ▼
   Event Memory & Lifecycle (correlation audit log, repeat visits, first/last seen)
         │
         ▼
   SPS = 0.30P + 0.25Z + 0.20T + 0.15R + 0.10M   (0–1 normalized & 0–100)
   ECS = 0.40V + 0.30C + 0.20T + 0.10Q           (0–1 normalized & 0–100)
         │
         ▼
   Rules A–E  ──►  LOG / VERIFY (extra frames & weak-evidence flag) / ALERT (deduplicated)
         │
         ├──► Read-Only Chat Agent (frame-ID citations, one-sentence summary, actions)
         └──► Streamlit Dashboards (3-page v2_app.py  |  6-page SOC main.py)
```

## Quick Start

```powershell
pip install -r requirements.txt

# 3-page focused dashboard (Overview, Investigate, Ask Sentinel)
$env:PYTHONPATH="."; streamlit run sentinel/app/dashboard/v2_app.py

# Full 6-page SOC dashboard
$env:PYTHONPATH="."; streamlit run sentinel/app/dashboard/main.py

# Run full pytest suite
python -m pytest -v

# Run 25-scenario evaluation benchmark
$env:PYTHONPATH="."; python -m scripts.run_eval_25
```

## Optional Environment Variables (Demo Works Without Any Key)

- `SENTINEL_VLM_API_KEY`, `SENTINEL_VLM_MODEL`, `SENTINEL_VLM_BASE_URL` — Enables cached Vision-Language Model frame description (`colour`, `vehicle_type`, `activity` JSON; never guesses make/model).
- `SENTINEL_LLM_API_KEY`, `SENTINEL_LLM_MODEL` — Optional LLM key (not required for deterministic read-only agent queries).
- `SENTINEL_DATABASE_PATH` — Custom SQLite path (default: `data/sentinel.db`).

## Configuration

Authoritative zones, sensitivities, operating/restricted hours, and `LOG`/`VERIFY`/`ALERT` thresholds live in [`config/zones.yaml`](config/zones.yaml).

## Scaling Notes

- Single-node SQLite with WAL mode handles prototype-scale offline video analysis comfortably (`~0.27s/frame` on CPU with `yolo11n.pt`).
- For multi-camera / fleet deployment: swap SQLite for PostgreSQL, move frame inference onto a GPU worker queue (Celery/Redis or Triton), store images in S3/GCS with signed URLs, and add ByteTrack/OC-SORT persistence across overlapping camera feeds.

## Limitations

- Default PyTorch pip wheel runs on **CPU** (`torch 2.16.0+cpu`, `cuda_available=False`).
- Optional tracking uses Ultralytics `model.track(persist=True)` when enabled; without it, counts represent per-frame detection instances only.
- Sample video has no ground-truth bounding boxes — no mAP/precision/recall is claimed on the video itself.
- Simulated telemetry is explicitly labelled as simulated; never mistaken for real flight GPS.
- No identity recognition or autonomous drone control.

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub (excluding `.env` and caches via `.gitignore`).
2. Visit `https://share.streamlit.io` → **New app**.
3. Set **Main file path** to `sentinel/app/dashboard/v2_app.py` (or `sentinel/app/dashboard/main.py` for the 6-page SOC).
4. Streamlit Cloud installs `requirements.txt`, `packages.txt` (`libgl1`, `libglib2.0-0`), and `.streamlit/config.toml` automatically.

## Acknowledgements & Third-Party Licences

- **Ultralytics YOLO (`ultralytics==8.4.264`)**: Object detection (`yolo11n.pt`) and ByteTrack multi-object tracking (`bytetrack.yaml`) are powered by Ultralytics, licensed under the **AGPL-3.0** licence.
