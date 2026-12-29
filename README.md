# Drone Security Analyst Agent

A simple, self-contained **Drone Security Analyst Agent** built with **Python, Streamlit, and SQLite**.

## Feature Spec

- **Simulated Input & Live UI Entry**: Loads 20 simulated frames (`data/simulated_frames_20.json`) with timestamps, locations, `(x, y, altitude)` telemetry, and descriptions (e.g. `"Blue Ford F150 at garage"`), plus an interactive form in Streamlit to add new frames.
- **Frame Analysis**: Extracts `object`, `colour`, `activity`, and `location`. Uses an OpenAI-compatible LLM when `SENTINEL_LLM_API_KEY` or `OPENAI_API_KEY` is set in `.env`, otherwise falls back to deterministic parsing and displays which analyzer was used.
- **History-Aware Logs**: Generates readable logs (e.g. `"Blue Ford F150 spotted at garage, 12:00. (entered twice today)"`).
- **Deterministic Alert Rules** (with `reason` and `recommended_action`, no scores or escalation levels):
  1. Person loitering at the main gate across several frames.
  2. Person at a gate or restricted area between `22:00` and `06:00`.
  3. Same vehicle entering 3 or more times in a day.
  - Normal daytime activity raises no alert.
- **SQLite Frame Index & Q&A**: Stores every frame, supports filtering by object and `HH:MM` time range, generates a one-sentence summary, and answers follow-up questions strictly from stored SQLite data.

## Architecture

```text
Simulated Frames (JSON / Streamlit Form)
        │
        ▼
  analyze_frame() ──► LLM (.env key) OR Simple Parser
        │
        ▼
  SQLite Index (frames + alerts tables)
        ├──► History Logs ("entered twice today")
        ├──► 3 Alert Rules (loitering, 22:00-06:00, 3x vehicle)
        ├──► Object & Time Search
        └──► One-Sentence Summary + Grounded Follow-Up Q&A
```

## Quick Start

```powershell
pip install -r requirements.txt
python -m pytest tests/test_simple_drone_agent.py -v
streamlit run app.py
```

## Limitations

- Processes simulated textual descriptions and telemetry rather than real video pixels or live drone feeds.
- When no LLM API key is configured in `.env`, extraction relies on deterministic keyword rules.
- Vehicle repeat matching relies on extracted vehicle label strings (colour + type), not license-plate recognition.

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub (excluding `.env` and `*.db`).
2. Open `https://share.streamlit.io` → **New app**.
3. Set **Main file path** to `app.py`.
4. (Optional) Add `SENTINEL_LLM_API_KEY` under **App settings → Secrets**.
5. Click **Deploy**.
