"""Stage 2 deterministic temporal intelligence package.

Contains correlation, event memory, and event lifecycle management only.
Security Pressure Score (SPS), Evidence Confidence Score (ECS), alert scoring,
LLM integration, and dashboard features are strictly excluded.
"""

from sentinel.app.intelligence.correlation import (
    CorrelationDecision,
    TemporalCorrelationEngine,
    extract_explicit_attributes,
)
from sentinel.app.intelligence.lifecycle import (
    ALLOWED_TRANSITIONS,
    EventLifecycleManager,
    InvalidLifecycleTransitionError,
    LifecycleTransition,
)
from sentinel.app.intelligence.memory import (
    EventMemoryService,
    TemporalProcessingReport,
)
from sentinel.app.intelligence.policy import (
    CorrelationPolicy,
    LifecyclePolicy,
    ObservationContext,
)

__all__ = [
    "ALLOWED_TRANSITIONS",
    "CorrelationDecision",
    "CorrelationPolicy",
    "EventLifecycleManager",
    "EventMemoryService",
    "InvalidLifecycleTransitionError",
    "LifecyclePolicy",
    "LifecycleTransition",
    "ObservationContext",
    "TemporalCorrelationEngine",
    "TemporalProcessingReport",
    "extract_explicit_attributes",
]
