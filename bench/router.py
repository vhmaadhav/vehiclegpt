"""Rule-based intent router and argument extractor (used by arm C and the rules baseline R).

The keyword lists below were written from the *development* phrasings only. The test set
uses different natural phrasings for signals and events (see make_dataset.TEST_*), so the
rules are expected to generalise worse than the LLM. That gap is the point of the test.
"""
from __future__ import annotations

import re

from vehicle_tools import EVENT_TYPES, SIGNALS, TOOL_ARGS

DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
MINUTES_RE = re.compile(r"\b(\d{1,3})\s*(?:minutes|min)\b", re.IGNORECASE)

# Development phrasings only (deliberately not the held-out test phrasings).
DEV_SIGNAL_PHRASES = {
    "state of charge": "soc_pct",
    "battery temperature": "battery_temp_c",
    "energy consumption": "energy_kwh_100km",
    "driving range": "range_km",
    "average speed": "speed_kmh",
}
DEV_EVENT_PHRASES = {
    "adas disengagement": "ADAS_DISENGAGE",
    "battery overheating warning": "BATTERY_OVERHEAT_WARN",
}
EVENT_KEYWORDS = ("disengagement", "overheat", "warning", "event")


def route(question: str) -> str:
    q = question.lower()
    if "before" in q or "leading up" in q:
        return "signal_before_event"
    if "compare" in q or ("city" in q and "highway" in q) or "differ" in q:
        return "compare_modes"
    if any(k in q for k in ("drop", "decline", "biggest", "largest")):
        return "largest_daily_drop"
    if any(k in q for k in EVENT_KEYWORDS):
        return "find_events"
    return "signal_daily_mean"


def _find_signal(question: str):
    q = question.lower()
    for name in SIGNALS:
        if re.search(rf"\b{re.escape(name)}\b", q):
            return name
    for phrase, name in DEV_SIGNAL_PHRASES.items():
        if phrase in q:
            return name
    return None


def _find_event(question: str):
    q = question.upper()
    for name in EVENT_TYPES:
        if name in q:
            return name
    lq = question.lower()
    for phrase, name in DEV_EVENT_PHRASES.items():
        if phrase in lq:
            return name
    return None


def extract(question: str, tool: str):
    """Return an arguments dict for `tool`, or None when a required slot is not found."""
    dates = DATE_RE.findall(question)
    args = {}
    if tool in ("signal_daily_mean", "largest_daily_drop", "compare_modes"):
        args["signal"] = _find_signal(question)
        if len(dates) >= 2:
            args["start_day"], args["end_day"] = dates[0], dates[1]
    elif tool == "find_events":
        args["event_type"] = _find_event(question)
        if len(dates) >= 2:
            args["start_day"], args["end_day"] = dates[0], dates[1]
    elif tool == "signal_before_event":
        args["event_type"] = _find_event(question)
        args["signal"] = _find_signal(question)
        m = MINUTES_RE.search(question)
        args["minutes_before"] = int(m.group(1)) if m else None
        args["day"] = dates[0] if dates else None
    else:
        return None
    required = TOOL_ARGS[tool]["required"]
    if any(args.get(k) in (None, "") for k in required):
        return None
    return {k: args[k] for k in required}
