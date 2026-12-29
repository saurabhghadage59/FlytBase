# Event Lifecycle Specification (Stage 2)

## Directed State Graph

```text
OBSERVED ──► MONITORING ──► ESCALATED ──► RESOLVED ──► ARCHIVED
                 │                            ▲
                 └────────────────────────────┘
```

Implemented in `sentinel/app/intelligence/lifecycle.py` (`EventLifecycleManager`), strictly separated from correlation logic.

Legacy Stage 1 enum values (`OPEN`, `CLOSED`) remain readable for backward compatibility but cannot jump arbitrarily into Stage 2 lifecycle states.

## Allowed Transitions

| From | Allowed Next States |
| --- | --- |
| `None` (creation) | `OBSERVED` |
| `OBSERVED` | `MONITORING` |
| `MONITORING` | `ESCALATED`, `RESOLVED` |
| `ESCALATED` | `RESOLVED` |
| `RESOLVED` | `ARCHIVED` |
| `ARCHIVED` | *(terminal — none)* |

Any attempt to execute a disallowed transition (e.g., `OBSERVED → ESCALATED`, `OBSERVED → RESOLVED`, `MONITORING → ARCHIVED`, `ARCHIVED → MONITORING`) raises `InvalidLifecycleTransitionError`.

## Deterministic Transition Rules

All thresholds are configurable via `LifecyclePolicy`. No SPS or ECS score is used.

| Transition | Trigger Rule | Condition |
| --- | --- | --- |
| `None → OBSERVED` | `initial_observation` | First unlinked observation initializes a new event. |
| `OBSERVED → MONITORING` | `repeated_observation_count` | `observation_count >= 2` |
| `OBSERVED → MONITORING` | `restricted_zone_observation` | Person, vehicle, or drone observed in a zone marked `is_restricted=True` in `ZONE_REGISTRY` (`restricted_gate`, `control_room_exterior`). |
| `OBSERVED → MONITORING` | `restricted_hours_observation` | Person, vehicle, or drone observed during configured restricted hours (`20:00–06:00 UTC`). |
| `MONITORING → ESCALATED` | `sustained_restricted_zone_activity` | `observation_count >= 3` for non-wildlife subject in a restricted zone. |
| `MONITORING → ESCALATED` | `sustained_restricted_hours_activity` | `observation_count >= 2` for non-wildlife subject during restricted hours. |
| `MONITORING / ESCALATED → RESOLVED` | `explicit_departure_evidence` | A correlated observation carries an explicit departure activity (`departing_site`, `exiting_parking`, `moving_away`, `departing_dock`, `turning_away`). |
| `RESOLVED → ARCHIVED` | `resolved_retention_elapsed` | `reference_time - last_seen >= 3600s` (configurable retention window). |

## Key Safety Guarantees

- **Absence is not departure:** An object disappearing from a single frame never resolves an event.
- **No skipped states:** If a single event satisfies both monitoring and escalation rules, each legal step (`OBSERVED → MONITORING`, then `MONITORING → ESCALATED`) is explicitly validated and recorded separately.
- **Immutable audit log:** Every transition is persisted in `event_lifecycle_transitions` with `from_status`, `to_status`, `trigger_rule`, `rationale`, optional `supporting_observation_id`, and UTC `transitioned_at`.
