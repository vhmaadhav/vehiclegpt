"""Vehicle query tools executed against the local SQLite store.

Five tool families mirror the question types in the Tata Elxsi case-study PDF:
  signal_daily_mean      - "trend" questions (range, energy, battery temp over days)
  largest_daily_drop     - "when did X show the largest drop" questions
  find_events            - "show all ADAS disengagements" questions
  signal_before_event    - "what happened before the overheating warning" questions
  compare_modes          - "compare energy city vs highway" questions

Everything here is deterministic. Gold answers are produced by running these same
functions on gold arguments, so answer correctness is measured against code, not prose.
"""
from __future__ import annotations

import datetime as dt
import sqlite3

START = dt.date(2026, 10, 1)  # day index 0
NUM_DAYS = 21

SIGNALS = ["speed_kmh", "soc_pct", "battery_temp_c", "energy_kwh_100km", "range_km"]
EVENT_TYPES = ["ADAS_DISENGAGE", "BATTERY_OVERHEAT_WARN"]
MODES = ["city", "highway"]
TOOLS = [
    "signal_daily_mean",
    "largest_daily_drop",
    "find_events",
    "signal_before_event",
    "compare_modes",
]

# Required and optional argument names per tool (flat, no nesting).
TOOL_ARGS = {
    "signal_daily_mean": {"required": ["signal", "start_day", "end_day"], "optional": []},
    "largest_daily_drop": {"required": ["signal", "start_day", "end_day"], "optional": []},
    "find_events": {"required": ["event_type", "start_day", "end_day"], "optional": []},
    "signal_before_event": {
        "required": ["event_type", "day", "minutes_before", "signal"],
        "optional": [],
    },
    "compare_modes": {"required": ["signal", "start_day", "end_day"], "optional": []},
}

DATE_RE = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"


class ToolError(ValueError):
    pass


def day_index(date_str: str) -> int:
    try:
        d = dt.date.fromisoformat(date_str)
    except (TypeError, ValueError) as exc:
        raise ToolError(f"bad date {date_str!r}") from exc
    idx = (d - START).days
    if not 0 <= idx < NUM_DAYS:
        raise ToolError(f"date {date_str} outside dataset range")
    return idx


def day_str(idx: int) -> str:
    return (START + dt.timedelta(days=idx)).isoformat()


def _check_signal(signal: str) -> None:
    if signal not in SIGNALS:
        raise ToolError(f"unknown signal {signal!r}")


def _check_event(event_type: str) -> None:
    if event_type not in EVENT_TYPES:
        raise ToolError(f"unknown event_type {event_type!r}")


def signal_daily_mean(conn: sqlite3.Connection, signal: str, start_day: str, end_day: str):
    _check_signal(signal)
    a, b = day_index(start_day), day_index(end_day)
    if a > b:
        raise ToolError("start_day after end_day")
    rows = conn.execute(
        f"SELECT day, AVG({signal}) FROM samples WHERE day BETWEEN ? AND ? "
        "GROUP BY day ORDER BY day",
        (a, b),
    ).fetchall()
    return [[day_str(d), round(v, 2)] for d, v in rows]


def largest_daily_drop(conn: sqlite3.Connection, signal: str, start_day: str, end_day: str):
    series = signal_daily_mean(conn, signal, start_day, end_day)
    best = None
    for (d0, v0), (d1, v1) in zip(series, series[1:]):
        drop = round(v0 - v1, 2)
        if best is None or drop > best["drop"]:
            best = {"day": d1, "drop": drop}
    return best  # None when fewer than two days of data


def find_events(conn: sqlite3.Connection, event_type: str, start_day: str, end_day: str):
    _check_event(event_type)
    a, b = day_index(start_day), day_index(end_day)
    rows = conn.execute(
        "SELECT ts FROM events WHERE type = ? AND day BETWEEN ? AND ? ORDER BY ts",
        (event_type, a, b),
    ).fetchall()
    return [_ts_to_str(ts) for (ts,) in rows]


def signal_before_event(
    conn: sqlite3.Connection, event_type: str, day: str, minutes_before: int, signal: str
):
    _check_event(event_type)
    _check_signal(signal)
    d = day_index(day)
    if not isinstance(minutes_before, int) or not 1 <= minutes_before <= 240:
        raise ToolError("minutes_before must be an integer 1..240")
    ev = conn.execute(
        "SELECT ts FROM events WHERE type = ? AND day = ? ORDER BY ts LIMIT 1",
        (event_type, d),
    ).fetchone()
    if ev is None:
        return None
    (ts,) = ev
    (mean,) = conn.execute(
        f"SELECT AVG({signal}) FROM samples WHERE ts >= ? AND ts < ?",
        (ts - minutes_before, ts),
    ).fetchone()
    return {"event_time": _ts_to_str(ts), "mean": None if mean is None else round(mean, 2)}


def compare_modes(conn: sqlite3.Connection, signal: str, start_day: str, end_day: str):
    _check_signal(signal)
    a, b = day_index(start_day), day_index(end_day)
    out = {}
    for mode in MODES:
        (mean,) = conn.execute(
            f"SELECT AVG({signal}) FROM samples WHERE mode = ? AND day BETWEEN ? AND ?",
            (mode, a, b),
        ).fetchone()
        out[mode] = None if mean is None else round(mean, 2)
    return out


def _ts_to_str(ts: int) -> str:
    base = dt.datetime(START.year, START.month, START.day)
    return (base + dt.timedelta(minutes=ts)).strftime("%Y-%m-%d %H:%M")


def run_tool(conn: sqlite3.Connection, tool: str, arguments: dict):
    """Execute a tool with validated arguments. Raises ToolError on bad input."""
    if tool not in TOOLS:
        raise ToolError(f"unknown tool {tool!r}")
    if not isinstance(arguments, dict):
        raise ToolError("arguments must be an object")
    spec = TOOL_ARGS[tool]
    allowed = set(spec["required"]) | set(spec["optional"])
    missing = [k for k in spec["required"] if k not in arguments]
    extra = [k for k in arguments if k not in allowed]
    if missing or extra:
        raise ToolError(f"missing={missing} extra={extra}")
    fn = globals()[tool]
    return fn(conn, **arguments)
