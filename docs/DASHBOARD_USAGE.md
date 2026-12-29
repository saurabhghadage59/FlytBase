# Dashboard Usage Guide (Stage 4)

## Prerequisites

1. Python `3.10+` with dependencies installed:
   ```bash
   pip install -r requirements.txt
   ```
2. Ensure the SQLite database (`data/sentinel.db`) has been populated by the Stage 1–3 pipeline:
   - Ingestion (`IngestionPipeline`)
   - Temporal correlation (`EventMemoryService`)
   - Scoring & alerts (`ScoringAndAlertService`)

*(The dashboard handles an empty or missing database gracefully without crashing.)*

## Launch Command

From the repository root (`C:\Users\ASUS\Desktop\FlytBase`):

**Windows PowerShell:**
```powershell
$env:PYTHONPATH="."; streamlit run sentinel/app/dashboard/main.py
```

**Linux / macOS:**
```bash
PYTHONPATH=. streamlit run sentinel/app/dashboard/main.py
```

By default, Streamlit opens at `http://localhost:8501`.

## Environment Overrides

- `SENTINEL_DATABASE_PATH`: Path to the SQLite database (default: `data/sentinel.db`).

## Using the Interface

- **Sidebar Navigation:** Switch between Command Center, Alert Investigation, Event Intelligence, Frame Explorer, and Analyst Interface.
- **DB Health Indicator:** Displays `DB: Connected (read-only)` when SQLite is available.
- **Refresh Database Data:** Clears Streamlit's cached query service and reloads fresh data from disk.
- **Global Filters:** Zone, Object Category, and SPS Severity Band filters dynamically scope charts and tables.
- **Page-Specific Filters:** Severity/rule selectors on Alert Investigation, Event ID search & lifecycle status on Event Intelligence, and text/activity/telemetry-status filters on Frame Explorer.
