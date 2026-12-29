# Dashboard Design (Stage 4)

Sentinel's Stage 4 UI is a modular **Drone Security Operations Centre (SOC)** dashboard built with Streamlit and Plotly.

## Design Principles

- **Dark SOC Palette (`styles.py`):** Deep navy-charcoal background (`#0B1120`), elevated surface cards (`#111827`), restrained borders (`#1F2937`), and semantic accents:
  - Green (`#22C55E`) — `NORMAL`
  - Amber (`#F59E0B`) — `WATCH`
  - Orange (`#F97316`) — `ELEVATED`
  - Red (`#EF4444`) — `HIGH`
  - Blue (`#38BDF8`) — informational / ECS
- **No Fabricated Visuals or Telemetry:** Explicitly displays a `SIMULATED DATASET MODE` banner on every page. Uses no fake maps, no fake live streams, and no fake video thumbnails.
- **Zero Business Logic Duplication:** The dashboard never reimplements correlation, SPS/ECS scoring, or alert rules. All views read persisted SQLite records via `DashboardQueryService` using read-only SQLite URI mode (`?mode=ro`) and parameterized queries.

## Application Structure

```text
sentinel/app/dashboard/
├── __init__.py
├── main.py                       # App config, navigation, global filters, DB health, cache refresh
├── styles.py                     # Dark SOC CSS and color palette
├── services/
│   └── query_service.py          # Read-only parameterized SQLite query service
├── components/
│   ├── charts.py                 # Plotly dark-theme visualizations
│   └── ui.py                     # KPI cards, severity badges, banners
└── pages/
    ├── command_center.py         # Page 1: Overview KPIs & distributions
    ├── alert_investigation.py    # Page 2: SPS vs ECS breakdowns & evidence bundles
    ├── event_intelligence.py     # Page 3: Events, lifecycle timeline & correlation audit
    ├── frame_explorer.py         # Page 4: Searchable simulated textual frames
    └── analyst_interface.py      # Page 5: Deterministic grounded SQL queries (no LLM)
```

## Five Pages

1. **Command Center:** Real KPIs (`Frames`, `Observations`, `Total/Active/Resolved Events`, `Alerts`, `High-Severity Alerts`, `Review Required`), SPS severity bar chart, ECS histogram, SPS vs ECS scatter plot, lifecycle distribution, zone activity, hourly activity timeline, recent alerts, and recent events.
2. **Alert Investigation:** Interactive alert selector, clear visual separation between SPS and ECS KPIs, horizontal weighted-contribution charts for every SPS and ECS component, supporting frame/observation/telemetry IDs, evidence limitations, correlation rationale, and recommended operator action.
3. **Event Intelligence:** Multi-filter event table, event summary, scores, related alerts, chronological `event_lifecycle_transitions` table, and `correlation_decisions` audit log.
4. **Frame Explorer:** Searchable simulated textual observations with zone, category, activity, telemetry status, text, and linked event filters. Clearly notes that video thumbnails are not fabricated and reserves the layout for future media input.
5. **Analyst Interface:** Deterministic grounded SQL presets (e.g., main gate after midnight, highest SPS, high SPS + low ECS, repeated vehicles, unresolved restricted-gate events) plus single-alert explanation lookup. No external LLM API key is required.
