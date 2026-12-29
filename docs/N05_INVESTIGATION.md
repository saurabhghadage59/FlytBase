# Investigation: Animal False Positive (`N05`)

## Observation
In the original 25-scenario evaluation (`data/eval/scenarios_25.json`), scenario **`N05`** (*"small animal near perimeter fence at 02:30 UTC"*, `category=animal`, `zone=perimeter`, `count=2`, `duration_s=60`, `quality=complete`, `telemetry=present`) was flagged as a false positive (`ALERT`) under `RULE_C_ELEVATED_SPS_STRONG_EVIDENCE`.

The exact same generalizable pattern appeared independently in the **held-out 10-scenario set** on **`H06`** (*"Dog/wildlife crossing perimeter path at 01:30 UTC"*).

## Root Cause (No Hard-Coding)
- `RULE_B_REPEATED_RESTRICTED_HOURS` explicitly checks `non_wildlife` (`person`, `vehicle`, `drone`).
- `RULE_C_ELEVATED_SPS_STRONG_EVIDENCE` checks **only** `sps >= 50` and `ecs >= 70` — it does **not** distinguish `animal` / wildlife from `person`/`vehicle`/`drone` outside restricted zones.
- Exact score calculation on `N05` (and `H06`):
  - `P = 20.0 × 0.30 = 6.00` (`60s / 300s`)
  - `Z = 75.0 × 0.25 = 18.75` (`perimeter`)
  - `T = 100.0 × 0.20 = 20.00` (restricted hours)
  - `R = 40.0 × 0.15 = 6.00` (`2 / 5`)
  - `M = 0.0 × 0.10 = 0.00`
  - **`SPS = 50.75 (ELEVATED)`**, **`ECS = 100.0`** → triggers `RULE_C`.

## Decision & Principled Fix Proposal
Per instructions (*"Preserve SPS, ECS, correlation rules and all passing tests"*), `sentinel/app/scoring/alerts.py` was **not altered** and `N05` was **not hard-coded**. A future approved policy update should generalize `RULE_C` to either:
1. Require `non_wildlife` when `zone.is_restricted == False`, or
2. Route `animal` events in non-restricted zones to `LOG` / `VERIFY` instead of `ALERT`.
