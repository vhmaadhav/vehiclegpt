"""VehicleGPT EAVR-Adapt Temporal Progressive Fault Detection Package (WP4)."""
from __future__ import annotations

from .detection_delay import (
    compute_detection_delay,
    first_watch_or_escalate_delay,
    summarize_detection_delays,
)
from .progressive_faults import (
    SCENARIO_FAMILIES,
    VARIANTS,
    ProgressiveTrajectory,
    generate_progressive_suite,
)
from .state_machine import (
    STATE_CONFIRMED_EVIDENCE,
    STATE_INDETERMINATE,
    STATE_INVESTIGATE,
    STATE_NORMAL,
    STATE_SUSPECTED_FAULT,
    STATE_WATCH,
    TEMPORAL_STATES,
    TemporalDiagnosticTracker,
    TemporalStateSnapshot,
)

__all__ = [
    "STATE_NORMAL",
    "STATE_WATCH",
    "STATE_INVESTIGATE",
    "STATE_SUSPECTED_FAULT",
    "STATE_CONFIRMED_EVIDENCE",
    "STATE_INDETERMINATE",
    "TEMPORAL_STATES",
    "TemporalStateSnapshot",
    "TemporalDiagnosticTracker",
    "SCENARIO_FAMILIES",
    "VARIANTS",
    "ProgressiveTrajectory",
    "generate_progressive_suite",
    "compute_detection_delay",
    "first_watch_or_escalate_delay",
    "summarize_detection_delays",
]
