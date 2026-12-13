"""Detection delay & false-alarm-per-vehicle-hour metrics for WP4.

Pure Python stdlib (zero external dependencies).
"""
from __future__ import annotations

import statistics
from typing import Any

from .state_machine import (
    STATE_CONFIRMED_EVIDENCE,
    STATE_INVESTIGATE,
    STATE_SUSPECTED_FAULT,
    STATE_WATCH,
    TemporalStateSnapshot,
)


def compute_detection_delay(
    history: list[TemporalStateSnapshot],
    fault_onset_ts: int | None,
    *,
    trigger_states: tuple[str, ...] = (STATE_INVESTIGATE, STATE_SUSPECTED_FAULT, STATE_CONFIRMED_EVIDENCE),
) -> int | None:
    """Return D = t_detection - t_fault_onset (seconds) >= 0, or None if never detected."""
    if fault_onset_ts is None:
        return None
    for snap in history:
        if snap.timestamp_s >= fault_onset_ts and snap.state in trigger_states:
            return int(snap.timestamp_s - fault_onset_ts)
    return None


def summarize_detection_delays(
    delays_s: list[int],
    clean_false_trigger_count: int,
    clean_total_hours: float,
) -> dict[str, Any]:
    s = sorted(delays_s)
    p95 = None
    if s:
        idx = min(len(s) - 1, int(0.95 * (len(s) - 1)))
        p95 = float(s[idx])
    return {
        "detected_count": len(s),
        "median_delay_s": round(float(statistics.median(s)), 1) if s else None,
        "p95_delay_s": round(p95, 1) if p95 is not None else None,
        "false_alarms_per_vehicle_hour": round(clean_false_trigger_count / max(clean_total_hours, 1e-6), 4),
    }


def first_watch_or_escalate_delay(history: list[TemporalStateSnapshot], fault_onset_ts: int | None) -> int | None:
    return compute_detection_delay(
        history,
        fault_onset_ts,
        trigger_states=(STATE_WATCH, STATE_INVESTIGATE, STATE_SUSPECTED_FAULT, STATE_CONFIRMED_EVIDENCE),
    )
