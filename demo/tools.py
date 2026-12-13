"""Five query families over the demo store. Every call returns a typed envelope.

The envelope is the only thing the renderer reads. The model never writes numbers.

Status rules, in order (first match wins):
  unsupported        the vehicle has no data the family needs (e.g. no city/highway label)
  signal_unavailable no source of the vehicle records the signal or event type
  outside_retention  the requested window does not overlap any logged period
  no_data_in_window  logged, but no samples in the covered window
  partial_coverage   only part of the requested window is logged
  ok                 otherwise

Coverage is the fraction of the requested interval inside the declared logged periods of the
contributing sources (``sources.logged_from`` .. ``logged_to``). It is not sample density: the
synthetic fleet records driving minutes only, and ``count`` shows how many samples were used.

Values use the bench's conventions (2-decimal rounding; ``YYYY-MM-DD HH:MM`` timestamps) so the
benchmark's gold results can be reproduced from this store.
"""
from __future__ import annotations

import datetime as dt
import json
import re
from typing import Any

from . import analytics
from . import catalogue as cat
from . import physics_cache
from .store import Reader

TEMPLATES = {
    "signal_daily_mean": "rollup_daily_mean",
    "largest_daily_drop": "rollup_daily_drop",
    "find_events": "events_in_window",
    "signal_before_event": "pre_event_mean",
    "compare_modes": "mode_mean",
    "explain_change": "trip_attribution_ols",
    "pre_event_replay": "pre_event_buffer_replay",
    "list_anomalies": "detected_anomalies_window",
    "trip_summary": "trip_segmentation_summary",
    "list_dtcs": "dtc_events_window",
    "service_availability": "someip_outages_window",
    "system_log_errors": "qnx_error_events_window",
}
REQUIRED = {
    "signal_daily_mean": ("signal", "start_day", "end_day"),
    "largest_daily_drop": ("signal", "start_day", "end_day"),
    "find_events": ("event_type", "start_day", "end_day"),
    "signal_before_event": ("event_type", "day", "minutes_before", "signal"),
    "compare_modes": ("signal", "start_day", "end_day"),
    "explain_change": ("signal", "start_day", "end_day"),
    "pre_event_replay": ("event_type", "day", "window_s"),
    "list_anomalies": ("start_day", "end_day"),
    "trip_summary": ("start_day", "end_day"),
    "list_dtcs": ("start_day", "end_day"),
    "service_availability": ("start_day", "end_day"),
    "system_log_errors": ("start_day", "end_day"),
}
OPTIONAL = {
    "signal_daily_mean": ("start_ts", "end_ts"),
    "find_events": ("start_ts", "end_ts"),
    "compare_modes": ("start_ts", "end_ts"),
    "list_anomalies": ("start_ts", "end_ts"),
    "trip_summary": ("start_ts", "end_ts"),
    "pre_event_replay": ("chain_window_s",),
    "system_log_errors": ("subsystem",),
    "largest_daily_drop": ("direction",),
}
CHAIN_WINDOW_S = 3600          # default look-back for the pre-event chain (DTCs, outages, QNX)


class ToolArgError(ValueError):
    """Arguments are not valid for the tool (wrong names, types, dates or enum values)."""


def _iso(ts: float | None) -> str | None:
    return None if ts is None else cat.fmt_ts(ts)


def _parse_day(value: Any) -> dt.date:
    if not isinstance(value, str):
        raise ToolArgError(f"date must be a string, got {value!r}")
    try:
        return dt.date.fromisoformat(value)
    except ValueError as exc:
        raise ToolArgError(f"bad date {value!r}") from exc


def validate_args(tool: str, args: dict) -> dict:
    """Check names, types and enum values. Returns a clean copy. Raises ToolArgError."""
    if tool not in TEMPLATES:
        raise ToolArgError(f"unknown tool {tool!r}")
    if not isinstance(args, dict):
        raise ToolArgError("arguments must be an object")
    required = REQUIRED[tool]
    optional = OPTIONAL.get(tool, ())
    allowed_keys = set(required) | set(optional)
    missing = [k for k in required if k not in args]
    extra = [k for k in args if k not in allowed_keys]
    if missing or extra:
        raise ToolArgError(f"missing={missing} extra={extra}")
    clean = {}
    for key in required:
        val = args[key]
        if key in ("signal",):
            if val not in cat.SIGNAL_BY_ID:
                raise ToolArgError(f"unknown signal {val!r}")
        elif key == "event_type":
            if val not in cat.EVENT_BY_ID:
                raise ToolArgError(f"unknown event_type {val!r}")
        elif key in ("start_day", "end_day", "day"):
            _parse_day(val)
        elif key == "minutes_before":
            if isinstance(val, bool) or not isinstance(val, int) or not 1 <= val <= 240:
                raise ToolArgError("minutes_before must be an integer 1..240")
        elif key == "window_s":
            if isinstance(val, bool) or not isinstance(val, int) or not 10 <= val <= 3600:
                raise ToolArgError("window_s must be an integer 10..3600")
        clean[key] = val
    if "start_ts" in args or "end_ts" in args:
        if "start_ts" not in args or "end_ts" not in args:
            raise ToolArgError("start_ts and end_ts must be provided together")
        s_ts, e_ts = args["start_ts"], args["end_ts"]
        if isinstance(s_ts, bool) or isinstance(e_ts, bool) or not isinstance(s_ts, int) or not isinstance(e_ts, int):
            raise ToolArgError("start_ts and end_ts must be integers")
        if s_ts >= e_ts:
            raise ToolArgError("start_ts must be before end_ts")
        clean["start_ts"] = s_ts
        clean["end_ts"] = e_ts
    if "start_day" in clean and "end_day" in clean:
        if _parse_day(clean["start_day"]) > _parse_day(clean["end_day"]):
            raise ToolArgError("start_day after end_day")
    if "chain_window_s" in args:
        cw = args["chain_window_s"]
        if isinstance(cw, bool) or not isinstance(cw, int) or not 60 <= cw <= 86400:
            raise ToolArgError("chain_window_s must be an integer 60..86400")
        clean["chain_window_s"] = cw
    if "direction" in args:
        if args["direction"] not in DIRECTIONS:
            raise ToolArgError(f"direction must be one of {DIRECTIONS}")
        clean["direction"] = args["direction"]
    if "subsystem" in args:
        sub = args["subsystem"]
        if not isinstance(sub, str) or not sub or len(sub) > 40:
            raise ToolArgError("subsystem must be a short non-empty string")
        clean["subsystem"] = sub
    return clean


# ---------- window and coverage -------------------------------------------------

def _merge(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def coverage_of(req: tuple[int, int], spans: list[tuple[int, int]]):
    """Return (covered_start, covered_end, covered_len, fraction) of ``req`` inside ``spans``."""
    total = req[1] - req[0]
    pieces = []
    for a, b in _merge(spans):
        lo, hi = max(a, req[0]), min(b, req[1])
        if hi > lo:
            pieces.append((lo, hi))
    if not pieces:
        return None, None, 0, 0.0
    covered = sum(hi - lo for lo, hi in pieces)
    return pieces[0][0], pieces[-1][1], covered, covered / total


class Vehicle:
    """Sources of one vehicle selector entry, read from the store."""

    def __init__(self, reader: Reader, key: str):
        self.reader = reader
        self.key = key
        self.meta = cat.VEHICLES[key]
        placeholders = ",".join("?" * len(self.meta["sources"]))
        rows = reader.fetchall(
            "SELECT id, kind, name, licence, revision, sha256, decoder, logged_from, logged_to, "
            f"has_mode, notes FROM sources WHERE id IN ({placeholders}) ORDER BY id",
            tuple(self.meta["sources"]))
        self.sources = [
            {"id": r[0], "kind": r[1], "name": r[2], "licence": r[3], "revision": r[4],
             "sha256": r[5], "decoder": r[6], "logged_from": r[7], "logged_to": r[8],
             "has_mode": bool(r[9]), "notes": r[10]}
            for r in rows
        ]
        self.label = self.meta["label"]

    def _avail(self, table: str, key_col: str, key: str) -> dict[str, tuple[bool, str]]:
        rows = self.reader.fetchall(
            f"SELECT source_id, available, note FROM {table} WHERE {key_col} = ?", (key,))
        return {r[0]: (bool(r[1]), r[2]) for r in rows}

    def sources_for_signal(self, signal: str):
        avail = self._avail("signal_availability", "signal_id", signal)
        ok = [s for s in self.sources if avail.get(s["id"], (False, ""))[0]]
        notes = {s["id"]: avail.get(s["id"], (False, "not catalogued"))[1] for s in self.sources}
        return ok, notes

    def sources_for_event(self, event: str):
        avail = self._avail("event_availability", "event_id", event)
        ok = [s for s in self.sources if avail.get(s["id"], (False, ""))[0]]
        notes = {s["id"]: avail.get(s["id"], (False, "not catalogued"))[1] for s in self.sources}
        return ok, notes

    def ids(self, srcs) -> tuple:
        return tuple(s["id"] for s in srcs)

    def public_sources(self, srcs) -> list[dict]:
        keep = ("id", "kind", "name", "licence", "revision", "sha256", "decoder",
                "logged_from", "logged_to")
        out = []
        for s in srcs:
            d = {k: s[k] for k in keep}
            d["logged_from"] = _iso(s["logged_from"])
            d["logged_to"] = _iso(s["logged_to"])
            d["logged_first_day"] = cat.fmt_day(s["logged_from"])
            d["logged_last_day"] = cat.fmt_day(s["logged_to"] - 1)
            out.append(d)
        return out


def _envelope(tool, args, vehicle: Vehicle, *, status, message="", signal=None, event=None,
              requested=None, covered=None, coverage=0.0, count=0, count_kind="samples",
              value=None, aggregation="", sources=(), notes=()):
    env: dict[str, Any] = {
        "tool": tool,
        "status": status,
        "message": message,
        "args": dict(args),
        "vehicle_id": vehicle.meta["vehicle_id"],
        "vehicle_label": vehicle.label,
        "signal_id": signal.signal_id if signal else None,
        "signal_label": signal.label if signal else None,
        "unit": signal.unit if signal else None,
        "event_id": event.event_id if event else None,
        "event_label": event.label if event else None,
        "aggregation": aggregation,
        "sql_template": TEMPLATES[tool],
        "requested": {"start": _iso(requested[0]), "end": _iso(requested[1])}
        if requested else None,
        "covered": {"start": _iso(covered[0]), "end": _iso(covered[1])}
        if covered and covered[0] is not None else None,
        "coverage": round(float(coverage), 6),
        "covered_seconds": int(round(float(coverage) * (requested[1] - requested[0]))) if requested else 0,
        "count": int(count),
        "count_kind": count_kind,
        "value": value,
        "sources": vehicle.public_sources(sources),
        "notes": list(notes),
    }
    return env


def refusal(tool: str, message: str, vehicle: Vehicle | None = None, args=None,
            status: str = "unsupported"):
    """Envelope for a question the pipeline refuses before any query runs."""
    return {
        "tool": tool, "status": status, "message": message, "args": dict(args or {}),
        "vehicle_id": vehicle.meta["vehicle_id"] if vehicle else None,
        "vehicle_label": vehicle.label if vehicle else None,
        "signal_id": None, "signal_label": None, "unit": None,
        "event_id": None, "event_label": None, "aggregation": "", "sql_template": None,
        "requested": None, "covered": None, "coverage": 0.0, "covered_seconds": 0, "count": 0,
        "count_kind": "samples", "value": None, "sources": [], "notes": [],
    }


def _window(day_start: dt.date, day_end: dt.date) -> tuple[int, int]:
    a = cat.day_to_ts(day_start)
    b = cat.day_to_ts(day_end) + cat.DAY_S
    return a, b


def _window_from_args(args: dict, day_start: dt.date, day_end: dt.date) -> tuple[int, int]:
    if "start_ts" in args and "end_ts" in args:
        return int(args["start_ts"]), int(args["end_ts"])
    return _window(day_start, day_end)


def _status_for(vehicle_srcs, req, covered_len, count, count_ok_zero=False, partial_req=True):
    """Common status rules after availability is known. Returns status string."""
    if covered_len == 0:
        return "outside_retention"
    if count == 0 and not count_ok_zero:
        return "no_data_in_window"
    if covered_len < (req[1] - req[0]):
        return "partial_coverage"
    return "ok"


def _retention_message(label: str, srcs, requested) -> str:
    lo = min(s["logged_from"] for s in srcs)
    hi = max(s["logged_to"] for s in srcs)
    first = cat.fmt_day(lo)
    last = cat.fmt_day(hi - 1)
    return (f"{label} records cover {first} to {last}. "
            f"Nothing is logged for {cat.fmt_day(requested[0])} to {cat.fmt_day(requested[1] - 1)}.")


def _ensure_signal(vehicle: Vehicle, tool, args, signal_id):
    signal = cat.SIGNAL_BY_ID[signal_id]
    srcs, notes = vehicle.sources_for_signal(signal_id)
    if not srcs:
        env = _envelope(tool, args, vehicle, status="signal_unavailable", signal=signal,
                        message=f"{signal.label.capitalize()} is not recorded for {vehicle.label}.",
                        sources=vehicle.sources, notes=[f"{s['id']}: {notes[s['id']]}"
                                                       for s in vehicle.sources])
        return None, env
    return (signal, srcs), None


# ---------- tools ---------------------------------------------------------------

def _daily_means(reader: Reader, vehicle: Vehicle, signal, srcs, req):
    """Per-day means from the 1-minute rollups, restricted to the covered window."""
    covered = coverage_of(req, [(s["logged_from"], s["logged_to"]) for s in srcs])
    if covered[2] == 0:
        return None, covered, 0
    ids = vehicle.ids(srcs)
    ph = ",".join("?" * len(ids))
    # Floor to the UTC calendar day for any timestamp: C-style division truncates toward zero,
    # which folded the day before BASE into BASE's day. The remainder is made non-negative first.
    rows = reader.fetchall(
        "SELECT (minute_ts - ((minute_ts % 86400) + 86400) % 86400) / 86400 AS d, "
        "SUM(mean * n) / SUM(n), SUM(n) FROM rollups_1min "
        f"WHERE signal_id = ? AND source_id IN ({ph}) AND minute_ts >= ? AND minute_ts < ? "
        "GROUP BY d ORDER BY d",
        (signal.signal_id, *ids, covered[0] - covered[0] % 60, covered[1]),
    )
    return rows, covered, sum(r[2] for r in rows)


def signal_daily_mean(reader: Reader, vehicle: Vehicle, args: dict) -> dict:
    tool = "signal_daily_mean"
    a, b = _parse_day(args["start_day"]), _parse_day(args["end_day"])
    got, env = _ensure_signal(vehicle, tool, args, args["signal"])
    if env:
        return env
    signal, srcs = got
    is_subday = "start_ts" in args and "end_ts" in args
    req = _window_from_args(args, a, b)
    if is_subday:
        covered = coverage_of(req, [(s["logged_from"], s["logged_to"]) for s in srcs])
        if covered[2] == 0:
            return _envelope(tool, args, vehicle, status="outside_retention", signal=signal,
                             requested=req, message=_retention_message(signal.label.capitalize(), srcs, req),
                             sources=srcs, aggregation="window_mean")
        ids = vehicle.ids(srcs)
        ph = ",".join("?" * len(ids))
        row = reader.fetchall(
            "SELECT SUM(mean * n) / SUM(n), SUM(n) FROM rollups_1min "
            f"WHERE signal_id = ? AND source_id IN ({ph}) AND minute_ts >= ? AND minute_ts < ?",
            (signal.signal_id, *ids, covered[0], covered[1]),
        )[0]
        mean_val, count = row[0], int(row[1] or 0)
        values = [[f"{cat.fmt_ts(req[0])} to {cat.fmt_ts(req[1])}", round(float(mean_val), 2)]] if count > 0 else []
        status = _status_for(srcs, req, covered[2], count)
        message = ""
        if status == "outside_retention":
            message = _retention_message(signal.label.capitalize(), srcs, req)
        elif status == "no_data_in_window":
            message = f"No recorded {signal.label} from {cat.fmt_ts(req[0])} to {cat.fmt_ts(req[1])}."
        return _envelope(tool, args, vehicle, status=status, signal=signal, requested=req,
                         covered=(covered[0], covered[1]), coverage=covered[3], count=count,
                         value=values, aggregation="window_mean", sources=srcs, message=message)

    rows, covered, count = _daily_means(reader, vehicle, signal, srcs, req)
    if rows is None:
        return _envelope(tool, args, vehicle, status="outside_retention", signal=signal,
                         requested=req, message=_retention_message(signal.label.capitalize(), srcs, req),
                         sources=srcs, aggregation="daily_mean")
    values = [[cat.fmt_day(int(d) * cat.DAY_S), round(v, 2)] for d, v, _ in rows]
    status = _status_for(srcs, req, covered[2], count)
    message = ""
    if status == "outside_retention":
        message = _retention_message(signal.label.capitalize(), srcs, req)
    elif status == "no_data_in_window":
        message = f"No recorded {signal.label} between {a.isoformat()} and {b.isoformat()}."
    return _envelope(tool, args, vehicle, status=status, signal=signal, requested=req,
                     covered=(covered[0], covered[1]), coverage=covered[3], count=count,
                     value=values, aggregation="daily_mean", sources=srcs, message=message)


DIRECTIONS = ("fall", "rise")


def largest_daily_drop(reader: Reader, vehicle: Vehicle, args: dict) -> dict:
    """The day with the largest one-day change in the requested direction.

    ``direction`` defaults to "fall" (the bench's "decline" definition, which the gold results in
    data/queries.jsonl use for every signal). "rise" answers efficiency-loss questions on energy
    consumption, where a higher kWh/100 km is the worse direction. The day reported is the later
    day of the pair: the first day at the new level (the gold results and the range oracle agree)."""
    tool = "largest_daily_drop"
    env = signal_daily_mean(reader, vehicle, dict(args, **{}))  # same window and status rules
    env["tool"] = tool
    env["args"] = dict(args)
    env["sql_template"] = TEMPLATES[tool]
    env["aggregation"] = "daily_drop"
    direction = args.get("direction", "fall")
    sign = 1.0 if direction == "fall" else -1.0
    if "direction" in args:
        env["direction"] = direction
    if env["status"] in ("ok", "partial_coverage"):
        series = env["value"] or []
        best = None
        for (d0, v0), (d1, v1) in zip(series, series[1:]):
            drop = round(sign * (v0 - v1), 2)
            if best is None or drop > best["drop"]:
                best = {"day": d1, "drop": drop}
        if best is None:
            env["status"] = "no_data_in_window"
            env["message"] = "Need two days with data to compare."
            env["value"] = None
        else:
            env["value"] = best
    else:
        env["value"] = None
    return env


def find_events(reader: Reader, vehicle: Vehicle, args: dict) -> dict:
    tool = "find_events"
    a, b = _parse_day(args["start_day"]), _parse_day(args["end_day"])
    event = cat.EVENT_BY_ID[args["event_type"]]
    srcs, notes = vehicle.sources_for_event(event.event_id)
    if not srcs:
        return _envelope(tool, args, vehicle, status="signal_unavailable", event=event,
                         message=f"{event.label.capitalize()} are not recorded for {vehicle.label}.",
                         sources=vehicle.sources,
                         notes=[f"{s['id']}: {notes[s['id']]}" for s in vehicle.sources],
                         count_kind="events", aggregation="event_list")
    req = _window_from_args(args, a, b)
    covered = coverage_of(req, [(s["logged_from"], s["logged_to"]) for s in srcs])
    if covered[2] == 0:
        return _envelope(tool, args, vehicle, status="outside_retention", event=event,
                         requested=req, sources=srcs, count_kind="events",
                         aggregation="event_list",
                         message=_retention_message(event.label.capitalize(), srcs, req))
    rows = reader.fetchall(
        "SELECT ts FROM events WHERE type = ? AND source_id IN ("
        + ",".join("?" * len(srcs)) + ") AND ts >= ? AND ts < ? ORDER BY ts",
        (event.event_id, *vehicle.ids(srcs), covered[0], covered[1]))
    values = [cat.fmt_ts(ts) for (ts,) in rows]
    status = "partial_coverage" if covered[2] < (req[1] - req[0]) else "ok"
    return _envelope(tool, args, vehicle, status=status, event=event, requested=req,
                     covered=(covered[0], covered[1]), coverage=covered[3], count=len(values),
                     count_kind="events", value=values, aggregation="event_list", sources=srcs)


def signal_before_event(reader: Reader, vehicle: Vehicle, args: dict) -> dict:
    tool = "signal_before_event"
    day = _parse_day(args["day"])
    minutes = args["minutes_before"]
    event = cat.EVENT_BY_ID[args["event_type"]]
    got, env = _ensure_signal(vehicle, tool, args, args["signal"])
    if env:
        return env
    signal, sig_srcs = got
    ev_srcs, _ = vehicle.sources_for_event(event.event_id)
    if not ev_srcs:
        return _envelope(tool, args, vehicle, status="signal_unavailable", event=event, signal=signal,
                         message=f"{event.label.capitalize()} are not recorded for {vehicle.label}.",
                         sources=vehicle.sources, aggregation="pre_event_mean")
    day_req = _window(day, day)
    day_cov = coverage_of(day_req, [(s["logged_from"], s["logged_to"]) for s in ev_srcs])
    if day_cov[2] == 0:
        return _envelope(tool, args, vehicle, status="outside_retention", event=event, signal=signal,
                         requested=day_req, sources=ev_srcs, aggregation="pre_event_mean",
                         message=_retention_message(event.label.capitalize(), ev_srcs, day_req))
    row = reader.fetchall(
        "SELECT ts FROM events WHERE type = ? AND source_id IN ("
        + ",".join("?" * len(ev_srcs)) + ") AND ts >= ? AND ts < ? ORDER BY ts LIMIT 1",
        (event.event_id, *vehicle.ids(ev_srcs), day_cov[0], day_cov[1]))
    if not row:
        return _envelope(tool, args, vehicle, status="no_data_in_window", event=event, signal=signal,
                         requested=day_req, covered=(day_cov[0], day_cov[1]), coverage=day_cov[3],
                         sources=sig_srcs, aggregation="pre_event_mean",
                         message=f"No {event.label} on {day.isoformat()}.")
    ev_ts = row[0][0]
    pre_req = (ev_ts - minutes * 60, ev_ts)
    pre_cov = coverage_of(pre_req, [(s["logged_from"], s["logged_to"]) for s in sig_srcs])
    if pre_cov[2] == 0:
        return _envelope(tool, args, vehicle, status="outside_retention", event=event, signal=signal,
                         requested=pre_req, sources=sig_srcs, aggregation="pre_event_mean",
                         message=_retention_message(signal.label.capitalize(), sig_srcs, pre_req))
    mean, count = reader.fetchall(
        f"SELECT AVG({signal.signal_id}), COUNT({signal.signal_id}) FROM samples "
        f"WHERE source_id IN ({','.join('?' * len(sig_srcs))}) AND ts >= ? AND ts < ? "
        f"AND {signal.signal_id} IS NOT NULL",
        (*vehicle.ids(sig_srcs), pre_cov[0], pre_cov[1]))[0]
    if not count:
        status, msg = "no_data_in_window", f"No recorded {signal.label} in the {minutes} minutes before."
        value = None
    else:
        status = "partial_coverage" if pre_cov[2] < (pre_req[1] - pre_req[0]) else "ok"
        msg = ""
        value = {"event_time": cat.fmt_ts(ev_ts), "mean": round(mean, 2)}
    return _envelope(tool, args, vehicle, status=status, event=event, signal=signal,
                     requested=pre_req, covered=(pre_cov[0], pre_cov[1]), coverage=pre_cov[3],
                     count=count, value=value, aggregation="pre_event_mean", sources=sig_srcs,
                     message=msg)


def compare_modes(reader: Reader, vehicle: Vehicle, args: dict) -> dict:
    tool = "compare_modes"
    a, b = _parse_day(args["start_day"]), _parse_day(args["end_day"])
    got, env = _ensure_signal(vehicle, tool, args, args["signal"])
    if env:
        return env
    signal, srcs = got
    mode_srcs = [s for s in srcs if s["has_mode"]]
    if not mode_srcs:
        return _envelope(tool, args, vehicle, status="unsupported", signal=signal, sources=srcs,
                         aggregation="mode_mean",
                         message=(f"City and highway labels are not recorded for {vehicle.label}. "
                                  "Only the synthetic fleet has them."))
    req = _window_from_args(args, a, b)
    cov = coverage_of(req, [(s["logged_from"], s["logged_to"]) for s in mode_srcs])
    if cov[2] == 0:
        return _envelope(tool, args, vehicle, status="outside_retention", signal=signal,
                         requested=req, sources=mode_srcs, aggregation="mode_mean",
                         message=_retention_message(signal.label.capitalize(), mode_srcs, req))
    rows = reader.fetchall(
        f"SELECT mode, AVG({signal.signal_id}), COUNT({signal.signal_id}) FROM samples "
        f"WHERE source_id IN ({','.join('?' * len(mode_srcs))}) AND mode IS NOT NULL "
        f"AND {signal.signal_id} IS NOT NULL AND ts >= ? AND ts < ? GROUP BY mode",
        (*vehicle.ids(mode_srcs), cov[0], cov[1]))
    by_mode = {m: (round(v, 2), n) for m, v, n in rows}
    count = sum(n for _, n in by_mode.values())
    value = {m: (by_mode[m][0] if m in by_mode else None) for m in ("city", "highway")}
    status = _status_for(mode_srcs, req, cov[2], count)
    message = ""
    if status == "no_data_in_window":
        message = f"No recorded {signal.label} between {a.isoformat()} and {b.isoformat()}."
    elif status == "outside_retention":
        message = _retention_message(signal.label.capitalize(), mode_srcs, req)
    return _envelope(tool, args, vehicle, status=status, signal=signal, requested=req,
                     covered=(cov[0], cov[1]), coverage=cov[3], count=count, value=value,
                     aggregation="mode_mean", sources=mode_srcs, message=message)


HIGHWAY_KMH = 80.0   # a minute at or above this speed counts as highway driving


def attach_highway_share(reader: Reader, source_ids: tuple, trips: list[dict]) -> None:
    """Distance-weighted share of each trip driven at or above HIGHWAY_KMH.

    Uses the per-minute speed samples (speed x 1 min is the distance of that minute). Trips
    with no samples keep highway_share None. Written into each trip dict in place."""
    if not trips or not source_ids:
        return
    ph = ",".join("?" * len(source_ids))
    lo = min(int(t["start_ts"]) for t in trips)
    hi = max(int(t["end_ts"]) for t in trips)
    rows = reader.fetchall(
        f"SELECT source_id, ts, speed_kmh FROM samples WHERE source_id IN ({ph}) "
        "AND ts >= ? AND ts <= ? AND speed_kmh IS NOT NULL ORDER BY source_id, ts",
        (*source_ids, lo, hi))
    by_src: dict = {}
    for src, ts, v in rows:
        by_src.setdefault(src, []).append((ts, float(v)))
    import bisect
    for t in trips:
        series = by_src.get(t["source_id"], [])
        times = [x[0] for x in series]
        i = bisect.bisect_left(times, int(t["start_ts"]))
        j = bisect.bisect_right(times, int(t["end_ts"]))
        seg = series[i:j]
        total = sum(v for _, v in seg)
        high = sum(v for _, v in seg if v >= HIGHWAY_KMH)
        t["highway_share"] = round(high / total, 4) if total > 0 else None


def _fetch_trips(reader: Reader, source_ids: tuple) -> list[dict]:
    ph = ",".join("?" * len(source_ids))
    rows = reader.fetchall(
        "SELECT source_id, trip_id, day, start_ts, end_ts, duration_s, sample_count, speed_class, "
        "mean_speed_kmh, speed_std_kmh, ambient_temp_c, hvac_kw, mean_soc_pct, "
        "mean_energy_kwh_100km, mean_range_km, max_temp_c "
        f"FROM trips WHERE source_id IN ({ph}) ORDER BY start_ts",
        source_ids,
    )
    keys = ("source_id", "trip_id", "day", "start_ts", "end_ts", "duration_s", "sample_count",
            "speed_class", "mean_speed_kmh", "speed_std_kmh", "ambient_temp_c", "hvac_kw",
            "mean_soc_pct", "mean_energy_kwh_100km", "mean_range_km", "max_temp_c")
    return [dict(zip(keys, r)) for r in rows]


def explain_change(reader: Reader, vehicle: Vehicle, args: dict) -> dict:
    tool = "explain_change"
    a, b = _parse_day(args["start_day"]), _parse_day(args["end_day"])
    got, env = _ensure_signal(vehicle, tool, args, args["signal"])
    if env:
        return env
    signal, srcs = got
    if signal.signal_id not in ("range_km", "energy_kwh_100km"):
        return _envelope(tool, args, vehicle, status="unsupported", signal=signal, sources=srcs,
                         aggregation="ols_attribution",
                         message="Causal attribution explains driving range and energy consumption changes only.")
    energy_srcs, _ = vehicle.sources_for_signal("energy_kwh_100km")
    if not energy_srcs:
        return _envelope(tool, args, vehicle, status="unsupported", signal=signal, sources=srcs,
                         aggregation="ols_attribution",
                         message=(f"Range attribution requires multi-day trip and energy history; "
                                  f"{vehicle.label} does not record energy consumption."))
    req = _window(a, b)
    cov = coverage_of(req, [(s["logged_from"], s["logged_to"]) for s in srcs])
    if cov[2] == 0:
        return _envelope(tool, args, vehicle, status="outside_retention", signal=signal,
                         requested=req, sources=srcs, aggregation="ols_attribution",
                         message=_retention_message(signal.label.capitalize(), srcs, req))

    trips_all = _fetch_trips(reader, vehicle.ids(srcs))
    span_days = (b - a).days + 1
    if span_days >= 4:
        mid_day = a + dt.timedelta(days=span_days // 2)
        mid_ts = cat.day_to_ts(mid_day)
        period_a = (cov[0], mid_ts)
        period_b = (mid_ts, cov[1])
    else:
        lo = min(s["logged_from"] for s in srcs)
        period_a = (lo, cov[0])
        period_b = (cov[0], cov[1])

    try:
        if _physics_ready(reader, vehicle):
            decomp = _physics_attribution(reader, vehicle, trips_all, period_a, period_b, signal.signal_id)
        else:
            decomp = analytics.decompose_range_change(trips_all, period_a, period_b, target=signal.signal_id)
    except ValueError:
        return _envelope(tool, args, vehicle, status="no_data_in_window", signal=signal,
                         requested=req, covered=(cov[0], cov[1]), coverage=cov[3], sources=srcs,
                         aggregation="ols_attribution",
                         message="Need trips in both the baseline and comparison periods to attribute change.")

    for key, span in (("period_a", period_a), ("period_b", period_b)):
        decomp[key].update({"start": cat.fmt_day(span[0]), "end": cat.fmt_day(span[1] - 1)})
    status = "partial_coverage" if cov[2] < (req[1] - req[0]) else "ok"
    return _envelope(tool, args, vehicle, status=status, signal=signal, requested=req,
                     covered=(cov[0], cov[1]), coverage=cov[3], count=decomp["trip_count_total"],
                     count_kind="trips", value=decomp, aggregation="ols_attribution", sources=srcs)


PHYSICS_NAMES = ("speed_kmh", "accel_ms2", "hvac_kw", "ambient_c", "pack_temp_c", "tyre_kpa",
                 "pump_on", "soc_pct")
PHYSICS_REQUIRED = ("speed_kmh", "hvac_kw", "ambient_c", "soc_pct")


def _physics_ready(reader: Reader, vehicle: Vehicle) -> bool:
    """The physics energy model runs only when the store records the signals it needs at their
    emitted rate (the physics_signals table with speed, HVAC, ambient and SOC rows for this
    vehicle). Any other store keeps the trip-level OLS attribution, unchanged."""
    try:
        if reader.fetchall("SELECT 1 FROM sqlite_master WHERE type='table' AND name='physics_signals'") == []:
            return False
    except Exception:
        return False
    ids = vehicle.ids(vehicle.sources)
    if not ids:
        return False
    ph = ",".join("?" * len(ids))
    for name in PHYSICS_REQUIRED:
        rows = reader.fetchall(
            f"SELECT 1 FROM physics_signals WHERE source_id IN ({ph}) AND name = ? LIMIT 1", (*ids, name))
        if not rows:
            return False
    return True


def _physics_series(reader: Reader, ids: tuple, lo: int, hi: int) -> dict:
    """Signals at the rate the vehicle emits them, from the physics table. Each name maps to
    (times, values) sorted by time. Values are read from one hour before ``lo`` so a zero-order
    hold is defined at the start of the window. Missing signals are returned empty."""
    out: dict = {}
    ph = ",".join("?" * len(ids))
    for name in PHYSICS_NAMES:
        rows = reader.fetchall(
            f"SELECT ts, value FROM physics_signals WHERE source_id IN ({ph}) AND name = ? "
            "AND ts >= ? AND ts < ? ORDER BY ts",
            (*ids, name, lo - 3600, hi + 1))
        out[name] = ([float(r[0]) for r in rows], [float(r[1]) for r in rows])
    return out


def _cached_period_stats(reader: Reader, ids: tuple, period_a, period_b):
    """Period totals from the precomputed physics cache, or None (scan the samples instead) when the
    store has no cache for this vehicle, it has several sources, or a window is not whole days."""
    if len(ids) != 1 or not physics_cache.ready(reader.conn, ids[0]):
        return None
    ea = physics_cache.period_energy(reader.conn, ids[0], *period_a)
    eb = physics_cache.period_energy(reader.conn, ids[0], *period_b)
    if ea is None or eb is None:
        return None
    return {"a": ea, "b": eb, "hw_a": physics_cache.highway_share(reader.conn, ids[0], *period_a),
            "hw_b": physics_cache.highway_share(reader.conn, ids[0], *period_b)}


def _physics_attribution(reader: Reader, vehicle: Vehicle, trips_all: list[dict], period_a, period_b,
                         target: str) -> dict:
    """Headline: physics energy model from the emitted signals (see demo/analytics.py). The
    trip-level OLS is kept as a cross-check, never as the headline."""
    ids = vehicle.ids(vehicle.sources)
    trips_a = [t for t in trips_all if period_a[0] <= int(t["start_ts"]) < period_a[1]
               and t.get("mean_energy_kwh_100km") is not None]
    trips_b = [t for t in trips_all if period_b[0] <= int(t["start_ts"]) < period_b[1]
               and t.get("mean_energy_kwh_100km") is not None]
    stats = _cached_period_stats(reader, ids, period_a, period_b)
    if stats is not None:
        # precomputed per-sample totals (demo/physics_cache.py), the same numbers as the scan below
        out = analytics.physics_decomposition({}, period_a, period_b, trips_a, trips_b, target=target, stats=stats)
    else:
        series = _physics_series(reader, ids, period_a[0], period_b[1])
        if not series["speed_kmh"][0]:
            raise ValueError("no physics signals recorded")
        out = analytics.physics_decomposition(series, period_a, period_b, trips_a, trips_b, target=target)
    try:
        ols = analytics.decompose_range_change(trips_all, period_a, period_b, target=target)
        out["ols_crosscheck"] = {
            "r_squared_pct": ols["r_squared_pct"], "breakdown": ols["breakdown"],
            "unexplained_km": ols["unexplained_km"],
            "factors": [{"id": f["id"], "label": f["label"], "share_pct": f["share_pct"],
                         "delta": f["delta"]} for f in ols["factors"]],
        }
        out["r_squared"] = ols["r_squared"]
        out["r_squared_pct"] = ols["r_squared_pct"]
    except ValueError:
        out["ols_crosscheck"] = None
    return out


def pre_event_replay(reader: Reader, vehicle: Vehicle, args: dict) -> dict:
    tool = "pre_event_replay"
    day = _parse_day(args["day"])
    window_s = int(args["window_s"])
    event = cat.EVENT_BY_ID[args["event_type"]]
    ev_srcs, _ = vehicle.sources_for_event(event.event_id)
    if not ev_srcs:
        return _envelope(tool, args, vehicle, status="signal_unavailable", event=event,
                         message=f"{event.label.capitalize()} are not recorded for {vehicle.label}.",
                         sources=vehicle.sources, aggregation="pre_event_replay")
    day_req = _window(day, day)
    day_cov = coverage_of(day_req, [(s["logged_from"], s["logged_to"]) for s in ev_srcs])
    if day_cov[2] == 0:
        return _envelope(tool, args, vehicle, status="outside_retention", event=event,
                         requested=day_req, sources=ev_srcs, aggregation="pre_event_replay",
                         message=_retention_message(event.label.capitalize(), ev_srcs, day_req))
    ev_row = reader.fetchall(
        "SELECT ts, source_id FROM events WHERE type = ? AND source_id IN ("
        + ",".join("?" * len(ev_srcs)) + ") AND ts >= ? AND ts < ? ORDER BY ts LIMIT 1",
        (event.event_id, *vehicle.ids(ev_srcs), day_cov[0], day_cov[1]))
    if not ev_row:
        return _envelope(tool, args, vehicle, status="no_data_in_window", event=event,
                         requested=day_req, covered=(day_cov[0], day_cov[1]), coverage=day_cov[3],
                         sources=ev_srcs, aggregation="pre_event_replay",
                         message=f"No {event.label} on {day.isoformat()}.")
    ev_ts, src_id = int(ev_row[0][0]), ev_row[0][1]
    pre_req = (ev_ts - window_s, ev_ts)
    pre_cov = coverage_of(pre_req, [(s["logged_from"], s["logged_to"]) for s in ev_srcs if s["id"] == src_id])
    frames = reader.fetchall(
        "SELECT offset_s, ts, speed_kmh, soc_pct, battery_temp_c, compressor_power_w "
        "FROM pre_event_frames WHERE source_id = ? AND event_type = ? AND event_ts = ? "
        "AND offset_s >= ? AND offset_s <= 0 ORDER BY offset_s",
        (src_id, event.event_id, ev_ts, -window_s),
    )
    if not frames:
        return _envelope(tool, args, vehicle, status="no_data_in_window", event=event,
                         requested=pre_req, sources=ev_srcs, aggregation="pre_event_replay",
                         message=f"No pre-event buffer frames recorded before {cat.fmt_ts(ev_ts)}.")

    cadence_s = 1 if len(frames) >= 2 and abs(frames[1][0] - frames[0][0]) <= 2 else 60
    temps = [r[4] for r in frames if r[4] is not None]
    speeds = [r[2] for r in frames if r[2] is not None]
    socs = [r[3] for r in frames if r[3] is not None]
    comps = [r[5] for r in frames if r[5] is not None]
    step = max(1, len(frames) // 60)
    sampled = frames[::step]
    if sampled[-1][0] != frames[-1][0]:
        sampled.append(frames[-1])
    trace = [
        {
            "offset_s": int(r[0]),
            "speed_kmh": round(float(r[2]), 1) if r[2] is not None else None,
            "soc_pct": round(float(r[3]), 2) if r[3] is not None else None,
            "battery_temp_c": round(float(r[4]), 2) if r[4] is not None else None,
            "compressor_power_w": round(float(r[5]), 0) if r[5] is not None else None,
        }
        for r in sampled
    ]
    val = {
        "event_time": cat.fmt_ts(ev_ts),
        "window_s": window_s,
        "cadence_s": cadence_s,
        "frame_count": len(frames),
        "threshold_c": 55.0 if event.event_id == "BATTERY_OVERHEAT_WARN" else None,
        "start_temp_c": round(float(temps[0]), 1) if temps else None,
        "peak_temp_c": round(float(max(temps)), 1) if temps else None,
        "delta_temp_c": round(float(temps[-1] - temps[0]), 1) if len(temps) >= 2 else None,
        "mean_speed_kmh": round(sum(speeds) / len(speeds), 1) if speeds else None,
        "start_soc_pct": round(float(socs[0]), 1) if socs else None,
        "end_soc_pct": round(float(socs[-1]), 1) if socs else None,
        "peak_compressor_w": round(float(max(comps)), 0) if comps else None,
        "trace": trace,
    }
    status = "partial_coverage" if pre_cov[2] < (pre_req[1] - pre_req[0]) else "ok"
    env = _envelope(tool, args, vehicle, status=status, event=event,
                    signal=cat.SIGNAL_BY_ID["battery_temp_c"],
                    requested=pre_req, covered=(pre_cov[0], pre_cov[1]), coverage=pre_cov[3],
                    count=len(frames), count_kind="frames", value=val,
                    aggregation="pre_event_replay", sources=[s for s in ev_srcs if s["id"] == src_id])
    # The pre-event chain sits beside the value (not inside it), so the frame buffer's answer is unchanged.
    chain_s = int(args.get("chain_window_s", CHAIN_WINDOW_S))
    env["chain_window_s"] = chain_s
    env["chain"] = _pre_event_chain(reader, vehicle, ev_ts, chain_s)
    return env


def list_anomalies(reader: Reader, vehicle: Vehicle, args: dict) -> dict:
    tool = "list_anomalies"
    a, b = _parse_day(args["start_day"]), _parse_day(args["end_day"])
    srcs = vehicle.sources
    req = _window_from_args(args, a, b)
    cov = coverage_of(req, [(s["logged_from"], s["logged_to"]) for s in srcs])
    if cov[2] == 0:
        return _envelope(tool, args, vehicle, status="outside_retention", requested=req, sources=srcs,
                         count_kind="events", aggregation="anomaly_list",
                         message=_retention_message("Anomaly detection", srcs, req))
    ids = vehicle.ids(srcs)
    ph = ",".join("?" * len(ids))
    rows = reader.fetchall(
        "SELECT detector_version, detector_kind, metric, start_ts, end_ts, detected_ts, peak_value, threshold "
        f"FROM detected_anomalies WHERE source_id IN ({ph}) AND end_ts >= ? AND start_ts < ? ORDER BY start_ts",
        (*ids, cov[0], cov[1]),
    )
    items = [
        {
            "detector_version": r[0],
            "detector_kind": r[1],
            "category": DRIFT_CATEGORY if r[1] in DRIFT_KINDS else ANOMALY_CATEGORY,
            "metric": r[2],
            "start_time": cat.fmt_ts(r[3]),
            "end_time": cat.fmt_ts(r[4]),
            "detected_time": cat.fmt_ts(r[5]),
            "peak_value": round(float(r[6]), 1),
            "threshold": round(float(r[7]), 1),
        }
        for r in rows
    ]
    anomaly_events = [it for it in items if it["category"] == ANOMALY_CATEGORY]
    drift_trends = [it for it in items if it["category"] == DRIFT_CATEGORY]
    hyst_n = len(anomaly_events)
    cusum_n = len(drift_trends)
    trips_for_cusum = _fetch_trips(reader, ids)
    cusum_raw = analytics.compute_cusum_series(trips_for_cusum) if trips_for_cusum else []
    cusum_win = [p for p in cusum_raw if cov[0] <= p["ts"] < cov[1]]
    step = max(1, len(cusum_win) // 40) if cusum_win else 1
    cusum_pts = [{"day": cat.fmt_day(p["ts"]), "cusum_sigma": p["cusum_sigma"], "threshold": p["threshold"]}
                 for p in cusum_win[::step]]
    val = {
        "detector_version": analytics.DETECTOR_VERSION,
        "hysteresis_count": hyst_n,
        "cusum_count": cusum_n,
        "anomaly_events": anomaly_events,
        "drift_trends": drift_trends,
        "items": items,
        "cusum_series": cusum_pts,
    }
    status = "partial_coverage" if cov[2] < (req[1] - req[0]) else "ok"
    return _envelope(tool, args, vehicle, status=status, requested=req,
                     covered=(cov[0], cov[1]), coverage=cov[3], count=len(anomaly_events),
                     count_kind="events", value=val, aggregation="anomaly_list", sources=srcs)


def trip_summary(reader: Reader, vehicle: Vehicle, args: dict) -> dict:
    tool = "trip_summary"
    a, b = _parse_day(args["start_day"]), _parse_day(args["end_day"])
    srcs = vehicle.sources
    req = _window_from_args(args, a, b)
    cov = coverage_of(req, [(s["logged_from"], s["logged_to"]) for s in srcs])
    if cov[2] == 0:
        return _envelope(tool, args, vehicle, status="outside_retention", requested=req, sources=srcs,
                         count_kind="trips", aggregation="trip_segmentation",
                         message=_retention_message("Trip records", srcs, req))
    ids = vehicle.ids(srcs)
    ph = ",".join("?" * len(ids))
    rows = reader.fetchall(
        "SELECT speed_class, COUNT(*), AVG(mean_speed_kmh), AVG(duration_s) "
        f"FROM trips WHERE source_id IN ({ph}) AND end_ts >= ? AND start_ts < ? GROUP BY speed_class",
        (*ids, cov[0], cov[1]),
    )
    by_class = {
        cls: {"count": int(cnt), "mean_speed_kmh": round(float(spd), 1), "mean_duration_min": round(float(dur) / 60.0, 1)}
        for cls, cnt, spd, dur in rows
    }
    total = sum(v["count"] for v in by_class.values())
    if total == 0:
        return _envelope(tool, args, vehicle, status="no_data_in_window", requested=req,
                         covered=(cov[0], cov[1]), coverage=cov[3], count=0, count_kind="trips",
                         sources=srcs, aggregation="trip_segmentation",
                         message=f"No recorded trips between {a.isoformat()} and {b.isoformat()}.")
    val = {
        "classification_basis": "speed-only (mean and percentiles; road class is not inferred)",
        "highway_like": by_class.get("highway-like", {"count": 0, "mean_speed_kmh": None, "mean_duration_min": None}),
        "urban_like": by_class.get("urban-like", {"count": 0, "mean_speed_kmh": None, "mean_duration_min": None}),
        "unknown": by_class.get("unknown", {"count": 0, "mean_speed_kmh": None, "mean_duration_min": None}),
    }
    status = "partial_coverage" if cov[2] < (req[1] - req[0]) else "ok"
    return _envelope(tool, args, vehicle, status=status, requested=req,
                     covered=(cov[0], cov[1]), coverage=cov[3], count=total,
                     count_kind="trips", value=val, aggregation="trip_segmentation", sources=srcs)


# Anomaly events (battery or thermal thresholds) and drift/trend episodes (gradual efficiency
# drift) are reported as separate categories and never counted as one another.
ANOMALY_CATEGORY = "anomaly event"
DRIFT_CATEGORY = "drift/trend"
DRIFT_KINDS = ("residual_cusum_drift",)

# ---------- service-engineer tools (DTCs, SOME/IP outages, QNX errors) ----------------

DTC_TYPES = ("DTC_CONFIRMED", "DTC_REPORTED")
SOMEIP_TYPES = ("SOMEIP_SERVICE_DOWN", "SOMEIP_SERVICE_UP")
QNX_TYPES = ("QNX_ERROR", "QNX_WARNING")
# A small local table for the codes the demo data uses and common ones. Plain English, not an OEM
# catalogue. Anything else is described by its category only.
DTC_DESCRIPTIONS = {
    "P0A80": "battery pack over-temperature (BMS code used by the scenario engine)",
    "P0113": "intake air temperature circuit high",
    "P0562": "system voltage low",
    "P0A0F": "hybrid battery cell voltage out of range (scenario-style code)",
    "C0750": "tyre pressure low (scenario code)",
    "C0745": "tyre pressure sensor circuit fault",
    "B1000": "body control module internal fault",
    "U0073": "control module communication bus off",
    "U0100": "lost communication with engine control module",
    "U0121": "lost communication with anti-lock brake system module",
    "U0140": "lost communication with body control module",
    "U0155": "lost communication with instrument panel cluster",
    "U0415": "invalid data received from safety system (airbag or ABS)",
}
DTC_CATEGORY = {"P": "powertrain", "C": "chassis", "B": "body", "U": "network communication"}


def describe_dtc(code: str) -> str:
    if code in DTC_DESCRIPTIONS:
        return DTC_DESCRIPTIONS[code]
    cat_name = DTC_CATEGORY.get(code[:1], "unknown system")
    return f"{cat_name} fault, code not in the local table"


def _status_bits(raw_ref: str) -> list[str]:
    """'status=0x0C testFailed,confirmedDTC' -> ['testFailed', 'confirmedDTC']."""
    parts = (raw_ref or "").split(" ", 1)
    if len(parts) < 2 or not parts[1].strip():
        return []
    return [b for b in parts[1].split(",") if b]


def _service_rows(reader: Reader, vehicle: Vehicle, types: tuple, req: tuple[int, int]):
    """Events of the given types inside ``req`` on the vehicle sources that record them.

    Returns (sources, rows) where sources is None when no source records these types."""
    srcs: list = []
    for etype in types:
        ok, _ = vehicle.sources_for_event(etype)
        for src in ok:
            if src["id"] not in [x["id"] for x in srcs]:
                srcs.append(src)
    if not srcs:
        return None, []
    ids = vehicle.ids(srcs)
    ph = ",".join("?" * len(ids))
    tp = ",".join("?" * len(types))
    rows = reader.fetchall(
        f"SELECT ts, type, source_id, detail FROM events WHERE source_id IN ({ph}) "
        f"AND type IN ({tp}) AND ts >= ? AND ts < ? ORDER BY ts, id",
        (*ids, *types, req[0], req[1]))
    out = []
    for ts, typ, src_id, detail in rows:
        try:
            d = json.loads(detail)
        except (TypeError, ValueError):
            continue
        out.append({"ts": int(ts), "type": typ, "source_id": src_id, "d": d})
    return srcs, out


def _unavailable(tool, args, vehicle, label: str):
    return _envelope(tool, args, vehicle, status="signal_unavailable", sources=vehicle.sources,
                     message=f"{label} are not recorded for {vehicle.label}.",
                     notes=[f"{s['id']}: no record of this kind" for s in vehicle.sources])


def list_dtcs(reader: Reader, vehicle: Vehicle, args: dict) -> dict:
    tool = "list_dtcs"
    a, b = _parse_day(args["start_day"]), _parse_day(args["end_day"])
    req = _window(a, b)
    srcs, rows = _service_rows(reader, vehicle, DTC_TYPES, req)
    if srcs is None:
        return _unavailable(tool, args, vehicle, "Diagnostic trouble codes")
    cov = coverage_of(req, [(s["logged_from"], s["logged_to"]) for s in srcs])
    if cov[2] == 0:
        return _envelope(tool, args, vehicle, status="outside_retention", requested=req, sources=srcs,
                         aggregation="dtc_events", message=_retention_message("Diagnostic trouble code", srcs, req))
    by_code: dict = {}
    for r in rows:
        code = str(r["d"].get("value"))
        rec = by_code.setdefault(code, {"code": code, "first_seen_ts": r["ts"], "occurrences": 0,
                                        "freeze": None})
        rec["last_seen_ts"] = r["ts"]
        rec["occurrences"] += 1
        bits = _status_bits(r["d"].get("raw_ref", ""))
        rec["status"] = bits
        if rec["freeze"] is None and r["d"].get("freeze"):
            rec["freeze"] = r["d"]["freeze"]
    items = []
    for rec in sorted(by_code.values(), key=lambda x: (x["first_seen_ts"], x["code"])):
        bits = rec.get("status", [])
        confirmed = "confirmedDTC" in bits
        active = confirmed or "testFailed" in bits or "pendingDTC" in bits
        items.append({
            "code": rec["code"],
            "description": describe_dtc(rec["code"]),
            "status_bits": bits,
            "confirmed": confirmed,
            "active": active,
            "first_seen": cat.fmt_ts(rec["first_seen_ts"]),
            "last_seen": cat.fmt_ts(rec["last_seen_ts"]),
            "occurrences": rec["occurrences"],
            "freeze_frame": rec["freeze"],
        })
    value = {"dtcs": items, "active_count": sum(1 for i in items if i["active"]),
             "confirmed_count": sum(1 for i in items if i["confirmed"])}
    status = _status_for(srcs, req, cov[2], len(items))
    message = "" if items else "No diagnostic trouble codes were set in the window."
    return _envelope(tool, args, vehicle, status=status, message=message, requested=req,
                     covered=(cov[0], cov[1]), coverage=cov[3], count=len(items), count_kind="dtcs",
                     value=value, aggregation="dtc_events", sources=srcs)


def service_availability(reader: Reader, vehicle: Vehicle, args: dict) -> dict:
    tool = "service_availability"
    a, b = _parse_day(args["start_day"]), _parse_day(args["end_day"])
    req = _window(a, b)
    srcs, rows = _service_rows(reader, vehicle, SOMEIP_TYPES, req)
    if srcs is None:
        return _unavailable(tool, args, vehicle, "SOME/IP service records")
    cov = coverage_of(req, [(s["logged_from"], s["logged_to"]) for s in srcs])
    if cov[2] == 0:
        return _envelope(tool, args, vehicle, status="outside_retention", requested=req, sources=srcs,
                         aggregation="someip_outages", message=_retention_message("SOME/IP", srcs, req))
    down: dict = {}
    outages = []
    for r in rows:
        svc = str(r["d"].get("value"))
        raw = str(r["d"].get("raw_ref", ""))
        if r["type"] == "SOMEIP_SERVICE_DOWN":
            if svc not in down:
                cause = raw.split(" ", 2)[2] if raw.count(" ") >= 2 else ""
                down[svc] = (r["ts"], cause)
        elif svc in down:
            start, cause = down.pop(svc)
            outages.append((svc, start, r["ts"], cause, False))
    for svc, (start, cause) in down.items():
        outages.append((svc, start, req[1], cause, True))
    items = []
    for svc, start, end, cause, ongoing in sorted(outages, key=lambda x: x[1]):
        items.append({"service": svc, "start": cat.fmt_ts(start),
                      "end": None if ongoing else cat.fmt_ts(end),
                      "duration_s": int(end - start), "cause": cause, "ongoing_at_window_end": ongoing})
    total = sum(i["duration_s"] for i in items)
    value = {"outages": items, "total_down_s": total}
    status = _status_for(srcs, req, cov[2], len(items))
    message = "" if items else "No SOME/IP service went down in the window."
    return _envelope(tool, args, vehicle, status=status, message=message, requested=req,
                     covered=(cov[0], cov[1]), coverage=cov[3], count=len(items), count_kind="outages",
                     value=value, aggregation="someip_outages", sources=srcs)


def system_log_errors(reader: Reader, vehicle: Vehicle, args: dict) -> dict:
    tool = "system_log_errors"
    a, b = _parse_day(args["start_day"]), _parse_day(args["end_day"])
    req = _window(a, b)
    sub_filter = args.get("subsystem")
    srcs, rows = _service_rows(reader, vehicle, QNX_TYPES, req)
    if srcs is None:
        return _unavailable(tool, args, vehicle, "QNX system log records")
    cov = coverage_of(req, [(s["logged_from"], s["logged_to"]) for s in srcs])
    if cov[2] == 0:
        return _envelope(tool, args, vehicle, status="outside_retention", requested=req, sources=srcs,
                         aggregation="qnx_errors", message=_retention_message("System log", srcs, req))
    by_sub: dict = {}
    messages: dict = {}
    errors = warnings = 0
    for r in rows:
        raw_bits = str(r["d"].get("raw_ref", "")).split()
        sub = raw_bits[0] if raw_bits else "unknown"
        if sub_filter is not None and sub != sub_filter:
            continue
        sev = "ERR" if r["type"] == "QNX_ERROR" else "WARN"
        slot = by_sub.setdefault(sub, {"ERR": 0, "WARN": 0})
        slot[sev] += 1
        if sev == "ERR":
            errors += 1
        else:
            warnings += 1
        key = re.sub(r"\b\d+\b", "#", str(r["d"].get("value", "")))
        messages[key] = messages.get(key, 0) + 1
    top = sorted(messages.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    value = {"errors": errors, "warnings": warnings, "subsystem": sub_filter,
             "by_subsystem": dict(sorted(by_sub.items())),
             "top_messages": [{"message": m, "count": c} for m, c in top]}
    count = errors + warnings
    status = _status_for(srcs, req, cov[2], count)
    message = "" if count else "No QNX error or warning lines in the window."
    return _envelope(tool, args, vehicle, status=status, message=message, requested=req,
                     covered=(cov[0], cov[1]), coverage=cov[3], count=count, count_kind="log_lines",
                     value=value, aggregation="qnx_errors", sources=srcs)


def _pre_event_chain(reader: Reader, vehicle: Vehicle, ev_ts: int, chain_s: int) -> list[dict]:
    """DTCs, SOME/IP outage starts and QNX errors in the ``chain_s`` seconds before an event."""
    lo = (ev_ts - chain_s, ev_ts)
    items: list[dict] = []
    _, dtc_rows = _service_rows(reader, vehicle, DTC_TYPES, lo)
    seen = set()
    for r in dtc_rows:
        code = str(r["d"].get("value"))
        if code in seen:
            continue
        seen.add(code)
        items.append({"ts": r["ts"], "kind": "dtc", "text": f"{code} set: {describe_dtc(code)}"})
    _, someip_rows = _service_rows(reader, vehicle, SOMEIP_TYPES, lo)
    for r in someip_rows:
        if r["type"] == "SOMEIP_SERVICE_DOWN":
            cause = str(r["d"].get("raw_ref", "")).split(" ", 2)[-1]
            items.append({"ts": r["ts"], "kind": "someip",
                          "text": f"{r['d'].get('value')} service went down ({cause})"})
    _, qnx_rows = _service_rows(reader, vehicle, QNX_TYPES, lo)
    errs = [r for r in qnx_rows if r["type"] == "QNX_ERROR"]
    if errs:
        items.append({"ts": errs[0]["ts"], "kind": "qnx",
                      "text": f"{len(errs)} QNX error lines, first at {cat.fmt_ts(errs[0]['ts'])}"})
    return [{"time": cat.fmt_ts(i["ts"]), "kind": i["kind"], "text": i["text"]}
            for i in sorted(items, key=lambda x: (x["ts"], x["kind"]))]


FUNCS = {
    "signal_daily_mean": signal_daily_mean,
    "largest_daily_drop": largest_daily_drop,
    "find_events": find_events,
    "signal_before_event": signal_before_event,
    "compare_modes": compare_modes,
    "explain_change": explain_change,
    "pre_event_replay": pre_event_replay,
    "list_anomalies": list_anomalies,
    "trip_summary": trip_summary,
    "list_dtcs": list_dtcs,
    "service_availability": service_availability,
    "system_log_errors": system_log_errors,
}


def run(reader: Reader, tool: str, args: dict, vehicle_key: str) -> dict:
    """Validate, run one tool family, and return its envelope (with ``query_ms``)."""
    import time

    clean = validate_args(tool, args)
    vehicle = Vehicle(reader, vehicle_key)
    t0 = time.perf_counter()
    env = FUNCS[tool](reader, vehicle, clean)
    env["query_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return env
