"""Compact tool catalogue for the static system channel.

Generated from demo.tools (the argument names, required and optional, and the date and enum rules)
and demo.catalogue (the signal and event enums). Each tool line stays within the contract budget of
about 25 tokens; ``check_budget`` enforces it in the tests.
"""
from __future__ import annotations

from demo import catalogue as cat
from demo import tools as T

# The contract's tool names are the executable names in demo.tools.FUNCS (see LLM_CONTRACT.md s.3).
PURPOSE = {
    "signal_daily_mean": "daily mean of a signal",
    "largest_daily_drop": "day of largest daily fall or rise",
    "find_events": "list events of a type",
    "signal_before_event": "signal before event",
    "compare_modes": "signal in city vs highway",
    "explain_change": "why a signal changed",
    "pre_event_replay": "telemetry before an event",
    "list_anomalies": "detected anomalies over dates",
    "trip_summary": "trip count, distance and highway share over dates",
    "list_dtcs": "diagnostic trouble codes over dates",
    "service_availability": "SOME/IP service outages over dates",
    "system_log_errors": "QNX system log errors over dates",
}

# Argument shorthands shown to the model. The grammar (grammar.py) uses the same names.
ARG_SHORT = {
    "signal": "signal",
    "event_type": "event",
    "start_day": "from",
    "end_day": "to",
    "day": "day",
    "minutes_before": "minutes",
    "window_s": "seconds",
}


def tool_names() -> tuple[str, ...]:
    return tuple(T.REQUIRED)


def required_args(tool: str) -> tuple[str, ...]:
    return tuple(T.REQUIRED[tool])


def tool_line(tool: str) -> str:
    """One catalogue line: name(required args) - purpose. Argument types come from ARG_SHORT and the
    enum list in the static text, so the line stays short."""
    args = ", ".join(ARG_SHORT.get(a, a) for a in T.REQUIRED[tool])
    return f"{tool}({args}) - {PURPOSE[tool]}"


def catalogue_text() -> str:
    return "\n".join(tool_line(t) for t in tool_names())


def enum_text() -> str:
    """Signal and event enums with what they measure. Part of the static system text."""
    sig = "\n".join(f"- {s.signal_id}: {s.label} ({s.unit})" for s in cat.SIGNALS)
    ev = "\n".join(f"- {e.event_id}: {e.label}" for e in cat.EVENTS)
    return f"Signals (signal values):\n{sig}\nEvents (event values):\n{ev}"


def check_budget(max_tokens: int = 25) -> list[str]:
    """Lines over budget, using a conservative estimate of 3 characters per token."""
    return [t for t in tool_names() if len(tool_line(t)) / 3 > max_tokens]
