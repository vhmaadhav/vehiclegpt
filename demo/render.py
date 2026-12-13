"""Render the spoken line and the evidence card from a typed envelope.

Every number, date and source shown to the user comes from the envelope (or the question's
arguments). The model never writes text that reaches the user. ``fmt_num`` is the one number
formatter; ``DECIMALS`` in catalogue.py sets the precision for each unit.
"""
from __future__ import annotations

import datetime as dt
import re

from . import catalogue as cat

SINGULAR = {
    "ADAS_DISENGAGE": "ADAS driver takeover",
    "BATTERY_OVERHEAT_WARN": "battery overheating warning",
    "CRUISE_STATE_CHANGE": "cruise state change",
}

# No digits: the CEL numeric-provenance check reads every number in the evidence card as a claim.
MODEL_LABEL = "Qwen non-thinking, layered safety stack"


# ---------- the one formatter ------------------------------------------------------

def fmt_num(value, unit: str | None = None) -> str:
    """Round by unit and add thousands separators. Counts (unit None) have no decimals."""
    dp = 0 if unit is None else cat.DECIMALS.get(unit, 1)
    v = round(float(value), dp)
    if dp == 0:
        return f"{int(round(v)):,}"
    return f"{v:,.{dp}f}"


def fmt_value(value, unit: str) -> str:
    return f"{fmt_num(value, unit)} {unit}"


def fmt_pct(fraction: float) -> str:
    pct = fraction * 100.0
    if pct <= 0:
        return "0 %"
    if pct < 1:
        return f"{pct:.2f} %"
    return f"{round(pct):,} %"


def _dt(text: str) -> dt.datetime:
    fmt = "%Y-%m-%d %H:%M" if " " in text else "%Y-%m-%d"
    return dt.datetime.strptime(text, fmt)


def short_day(text: str) -> str:
    """'2026-10-03' or '2026-10-03 07:30' -> '3 Oct'."""
    d = _dt(text)
    return f"{d.day} {d.strftime('%b')}"


def short_day_year(text: str) -> str:
    d = _dt(text)
    return f"{d.day} {d.strftime('%b')} {d.year}"


def short_ts(text: str) -> str:
    d = _dt(text)
    return f"{d.day} {d.strftime('%b')} {d.strftime('%H:%M')}"


def abs_ts(text: str) -> str:
    """Absolute timestamp with the year: '2026-10-04 07:30' -> '4 Oct 2026 07:30'."""
    d = _dt(text)
    return f"{d.day} {d.strftime('%b')} {d.year} {d.strftime('%H:%M')}"


def _period(start: str, end: str) -> str:
    """Absolute day span for an evidence line: '1 Oct to 14 Oct 2026'."""
    return f"{short_day(start)} to {short_day_year(end)}"


def _span(start: str, end_exclusive: str) -> str:
    """Requested span as a day range, or exact timestamp span for sub-day windows."""
    first = _dt(start)
    end_dt = _dt(end_exclusive)
    if (first.hour, first.minute) != (0, 0) or (end_dt.hour, end_dt.minute) != (0, 0):
        return f"{short_ts(start)} to {short_ts(end_exclusive)}"
    last = end_dt - dt.timedelta(days=1)
    if first.date() == last.date():
        return short_day_year(start)
    return f"{short_day(start)} to {short_day_year(last.date().isoformat())}"


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def _note_parts(entry: str) -> tuple[str, str]:
    """Split a 'source_id: note' entry. The note text is shown only if it is in KNOWN_NOTES."""
    src, sep, text = entry.partition(": ")
    if not sep:
        src, text = "", entry
    if text not in cat.KNOWN_NOTES:
        text = cat.FALLBACK_NOTE
    return src, text


def _source_name(source: dict) -> str:
    """The store's source name when it matches a known pattern, else the source id."""
    name = source.get("name") or ""
    if any(p.fullmatch(name) for p in cat.KNOWN_SOURCE_NAMES):
        return name
    return source.get("id") or ""


# ---------- spoken line -----------------------------------------------------------

def _limit(env: dict) -> str:
    kinds = {s["kind"] for s in env.get("sources", [])}
    if "synthetic" in kinds and "recorded" not in kinds:
        return "Synthetic data: figures use logged driving samples only."
    if "recorded" in kinds and "synthetic" not in kinds:
        return "Recorded drives only, about a minute each, so the window is thin."
    return "Mixed synthetic and recorded sources; see the card."


def _fact(env: dict, path: dict | None = None) -> str:
    path = path or {}
    tool, label, unit, val = env["tool"], env.get("signal_label"), env.get("unit"), env["value"]
    if tool == "signal_daily_mean":
        if env.get("aggregation") == "window_mean" and val:
            _, v = val[0]
            req = env["requested"]
            return (f"{_cap(label)} averaged {fmt_value(v, unit)} from "
                    f"{short_ts(req['start'])} to {short_ts(req['end'])}.")
        if len(val) == 1:
            day, v = val[0]
            return f"{_cap(label)} averaged {fmt_value(v, unit)} on {short_day_year(day)}."
        if path.get("answer_shape") == "per_day":
            per = "; ".join(f"{short_day_year(d)}: {fmt_value(v, unit)}" for d, v in val)
            return f"Daily average {label}, every day in the range ({len(val)} days): {per}."
        lo = min(val, key=lambda x: x[1])
        hi = max(val, key=lambda x: x[1])
        return (f"The daily average {label} ranged from {fmt_value(lo[1], unit)} on "
                f"{short_day(lo[0])} to {fmt_value(hi[1], unit)} on {short_day(hi[0])}, "
                f"over {len(val)} days.")
    if tool == "largest_daily_drop":
        drop = val["drop"]
        if env.get("direction") == "rise":
            # efficiency loss on a consumption signal: the largest day-on-day rise is the worst day
            if drop > 0:
                return (f"{_cap(label)} rose most on {short_day(val['day'])}, by "
                        f"{fmt_value(drop, unit)} from the day before, so efficiency fell most then.")
            return (f"{_cap(label)} did not rise on any day here; its smallest day-on-day move "
                    f"was a fall of {fmt_value(-drop, unit)} on {short_day(val['day'])}.")
        if drop > 0:
            return (f"{_cap(label)} fell most on {short_day(val['day'])}, by "
                    f"{fmt_value(drop, unit)} from the day before.")
        return (f"{_cap(label)} did not fall on any day here; its largest day-on-day move "
                f"was a rise of {fmt_value(-drop, unit)} on {short_day(val['day'])}.")
    if tool == "find_events":
        singular = SINGULAR[env["event_id"]]
        if not val:
            return f"No {env['event_label']} in this window."
        if len(val) == 1:
            return f"One {singular}, at {abs_ts(val[0])}."
        n = _shown_count(len(val), path)
        shown = ", ".join(abs_ts(t) for t in val[:n])
        more = f", and {len(val) - n} more" if len(val) > n else ""
        return f"{len(val)} {env['event_label']}: {shown}{more}."
    if tool == "signal_before_event":
        m = env["args"]["minutes_before"]
        singular = SINGULAR[env["event_id"]]
        return (f"The mean {label} in the {m} minutes before the first {singular} on "
                f"{short_day_year(env['args']['day'])} was {fmt_value(val['mean'], unit)}.")
    if tool == "compare_modes":
        c, h = val["city"], val["highway"]
        cs = fmt_value(c, unit) if c is not None else "no city samples"
        hs = fmt_value(h, unit) if h is not None else "no highway samples"
        req = env.get("requested") or {}
        span = f" ({_span(req['start'], req['end'])})" if req.get("start") and req.get("end") else ""
        return f"Average {label}{span}: {cs} in city driving and {hs} on highway trips."
    if tool == "explain_change":
        unit_t = val["unit"]
        dr = val["delta"]
        direction = "dropped" if dr < 0 else "rose"
        pa, pb = val["period_a"], val["period_b"]
        top = val["factors"][:2]
        causes = ", ".join(
            f"{f['label'].lower()} ({'+' if f['delta'] > 0 else ''}{fmt_value(f['delta'], unit_t)})"
            for f in top
        )
        text = (f"Average {val['target_label']} {direction} by {fmt_value(abs(dr), unit_t)}. "
                f"Before ({_period(pa['start'], pa['end'])}, {fmt_num(pa['trips'])} trips): "
                f"{fmt_value(val['mean_target_a'], unit_t)}. "
                f"After ({_period(pb['start'], pb['end'])}, {fmt_num(pb['trips'])} trips): "
                f"{fmt_value(val['mean_target_b'], unit_t)}. "
                f"Driven mainly by {causes}. Model fit R² {fmt_num(val['r_squared_pct'], '%')}% "
                f"on these {fmt_num(val['trip_count_total'])} trips.")
        if val.get("breakdown") == "partial":
            text += (f" The breakdown is partial: {fmt_value(val['unexplained'], unit_t)} "
                     "is unexplained by these factors.")
        return text
    if tool == "pre_event_replay":
        singular = SINGULAR[env["event_id"]]
        dt_c = val.get("delta_temp_c")
        lead = ""
        wc = env.get("window_clamped")
        if isinstance(wc, dict):
            if "window_min" in wc:
                lead += f"Showing the {fmt_num(wc['window_min'])} minutes before the {singular} (maximum window). "
            elif "applied_s" in wc:
                lead += f"Showing the {fmt_num(wc['applied_s'], 's')} s before the {singular} (minimum window). "
        if (path or {}).get("day_default"):
            # no day was named: say which warning was used
            lead += (f"The most recent {singular}, on {short_day_year(env['args']['day'])}. ")
        if None not in (val.get("start_temp_c"), val.get("peak_temp_c"), dt_c):
            text = (f"In the {fmt_num(val['window_s'], 's')} s buffer before the {singular} at "
                    f"{short_ts(val['event_time'])} ({fmt_num(val['frame_count'])} frames at "
                    f"{fmt_num(val['cadence_s'], 's')} s), battery temperature rose by "
                    f"{fmt_value(dt_c, '°C')} from {fmt_value(val['start_temp_c'], '°C')} to "
                    f"{fmt_value(val['peak_temp_c'], '°C')}.")
        else:
            text = (f"Replayed {fmt_num(val['frame_count'])} frames over {fmt_num(val['window_s'], 's')} s "
                    f"before the {singular} at {short_ts(val['event_time'])}.")
        return lead + text + _chain_text(env.get("chain"))
    if tool == "list_dtcs":
        items = val["dtcs"]
        if not items:
            return "No diagnostic trouble codes were set in this window."
        shown = "; ".join(f"{i['code']} ({i['description']})" for i in items[:3])
        more = f", and {len(items) - 3} more" if len(items) > 3 else ""
        return (f"{len(items)} diagnostic trouble codes: {val['active_count']} active, "
                f"{val['confirmed_count']} confirmed. {shown}{more}.")
    if tool == "service_availability":
        outs = val["outages"]
        if not outs:
            return "No SOME/IP service went down in this window."
        shown = "; ".join(f"{o['service']} down from {short_ts(o['start'])} for {fmt_num(o['duration_s'])} s"
                          for o in outs[:2])
        more = f", and {len(outs) - 2} more" if len(outs) > 2 else ""
        return f"{len(outs)} SOME/IP outages, {fmt_num(val['total_down_s'])} s down in total: {shown}{more}."
    if tool == "system_log_errors":
        if not (val["errors"] or val["warnings"]):
            return "No QNX error or warning lines in this window."
        where = f" in {val['subsystem']}" if val.get("subsystem") else ""
        top = val["top_messages"][0] if val["top_messages"] else None
        lead = f" Most frequent: \"{top['message']}\" ({fmt_num(top['count'])} times)." if top else ""
        return (f"{fmt_num(val['errors'])} error and {fmt_num(val['warnings'])} warning QNX log lines{where}."
                + lead)
    if tool == "list_anomalies":
        return _anomaly_fact(val, path)
    if tool == "trip_summary":
        hw = val["highway_like"]["count"]
        ub = val["urban_like"]["count"]
        uk = val["unknown"]["count"]
        return (f"Segmented {fmt_num(env['count'])} trips by speed only: "
                f"{fmt_num(hw)} highway-like, {fmt_num(ub)} urban-like, and {fmt_num(uk)} unknown.")
    raise ValueError(tool)


EVENT_LIST_LIMIT = 12  # short summary only; an explicit list request gets every item


def _chain_text(chain) -> str:
    """The DTCs, SOME/IP outage starts and QNX errors before a pre-event replay (env["chain"])."""
    if not chain:
        return ""
    shown = "; ".join(f"{c['time']} {c['text']}" for c in chain[:3])
    more = f", and {len(chain) - 3} more" if len(chain) > 3 else ""
    return f" Before it: {shown}{more}."


def _shown_count(total: int, path: dict) -> int:
    """How many items the text shows: all of them for a list request, else the short-summary cap."""
    return total if path.get("list_requested") else min(total, EVENT_LIST_LIMIT)


def _plural(n: int, one: str, many: str) -> str:
    return one if n == 1 else many


def _anomaly_fact(val: dict, path: dict) -> str:
    """Anomaly events and drift/trend episodes are separate categories; the question picks one
    (``path["anomaly_scope"]``: anomaly, drift or both)."""
    scope = path.get("anomaly_scope", "anomaly")
    events, drift = val["anomaly_events"], val["drift_trends"]
    ver = val["detector_version"]

    def starts(items):
        n = _shown_count(len(items), path)
        shown = ", ".join(abs_ts(it["start_time"]) for it in items[:n])
        more = f", and {len(items) - n} more" if len(items) > n else ""
        return shown + more

    if scope == "drift":
        if not drift:
            return ("No efficiency drift or trend episodes in this window. These are reported "
                    "separately from battery and thermal anomalies.")
        return (f"Asked for drift/trend episodes: {fmt_num(len(drift))} gradual efficiency drift "
                f"{_plural(len(drift), 'episode', 'episodes')} (not battery or thermal anomalies), "
                f"starting {starts(drift)}. Detector {ver}.")
    if scope == "both":
        return (f"Anomaly events: {fmt_num(len(events))} (thermal threshold). Drift/trend episodes: "
                f"{fmt_num(len(drift))} (efficiency; not anomalies). Detector {ver}.")
    if not events:
        base = "No battery or thermal anomaly events in this window."
    else:
        base = (f"Asked for anomaly events: {fmt_num(len(events))} thermal threshold "
                f"{_plural(len(events), 'event', 'events')}, starting {starts(events)}. Detector {ver}.")
    if drift:
        base += (f" Efficiency drift episodes are not anomalies; {fmt_num(len(drift))} "
                 f"{_plural(len(drift), 'is', 'are')} reported separately.")
    return base


def _partial_lead(env: dict) -> str:
    cov = env["coverage"]
    label = env.get("signal_label") or env.get("event_label")
    secs = env.get("covered_seconds", 0)
    if cov * 100 < 1:
        return (f"Only {fmt_num(secs)} seconds of your window {'is' if secs == 1 else 'are'} "
                f"logged, so {label} here is a very thin sample.")
    where = f"from {short_ts(env['covered']['start'])} to {short_ts(env['covered']['end'])}"
    return f"About {fmt_pct(cov)} of your window is logged, {where}."


def _outside(env: dict) -> str:
    label = _cap(env.get("signal_label") or env.get("event_label"))
    srcs = env.get("sources", [])
    first = min(s["logged_from"] for s in srcs)
    last_day = max(s["logged_last_day"] for s in srcs)
    first_day = first[:10] if first else None
    req_start = env["requested"]["start"][:10]
    if req_start < first_day:
        return (f"{label} records start on {short_day(first_day)}. "
                f"I can summarise {short_day(first_day)} to {short_day_year(last_day)}.")
    return (f"{label} records end on {short_day_year(last_day)}. "
            f"I can summarise {short_day(first_day)} to {short_day_year(last_day)}.")


def spoken(env: dict, path: dict | None = None) -> str:
    """One fact plus its key limitation, or one refusal sentence."""
    status = env["status"]
    label = env.get("signal_label") or env.get("event_label") or ""
    if status == "ok":
        return f"{_fact(env, path)} {_limit(env)}"
    if status == "partial_coverage":
        return f"{_partial_lead(env)} {_fact(env, path)} {_limit(env)}"
    if status == "outside_retention":
        return _outside(env)
    if status == "no_data_in_window":
        if env.get("message"):
            return env["message"]
        return f"No recorded {label} between {_span(env['requested']['start'], env['requested']['end'])}."
    if status == "signal_unavailable":
        note = ""
        for n in env.get("notes", []):
            note = _note_parts(n)[1]
            break
        base = f"{_cap(label) or 'That signal'} is not recorded for {env['vehicle_label']}."
        out = f"{base} {_cap(note)}." if note else base
        if env.get("available_labels"):  # the metrics this vehicle does record (set by the pipeline)
            out = f"{out} Recorded for this vehicle: {', '.join(env['available_labels'])}."
        return out
    if status == "unsupported":
        return env.get("message") or "This question is outside what this build answers."
    if status == "ambiguous":
        return env.get("message") or "Your question names more than one signal or event."
    if status == "signal_unreliable":
        return env.get("message") or "Signal integrity check abstained because telemetry in this window is unreliable."
    raise ValueError(status)


# ---------- evidence card ---------------------------------------------------------

def _query_text(env: dict) -> str:
    parts = []
    for k in ("signal", "event_type", "start_day", "end_day", "day", "minutes_before", "window_s"):
        if k in env["args"]:
            parts.append(f"{k}={env['args'][k]}")
    return f"{env['tool']}({', '.join(parts)})"


def card(env: dict, path: dict) -> list[dict]:
    rows = [{"k": "Query", "v": _query_text(env)}]
    if env.get("requested"):
        rows.append({"k": "Requested", "v": _span(env["requested"]["start"], env["requested"]["end"])})
    if env.get("covered"):
        rows.append({"k": "Covered", "v": (f"{short_ts(env['covered']['start'])} to "
                                           f"{short_ts(env['covered']['end'])}")})
    rows.append({"k": "Coverage", "v": fmt_pct(env.get("coverage", 0.0))})
    count_kind = env.get("count_kind")
    count_label = {"events": "Events", "trips": "Trips", "frames": "Frames"}.get(count_kind, "Samples")
    rows.append({"k": count_label, "v": fmt_num(env.get("count", 0))})
    rows.append({"k": "Status", "v": env["status"].replace("_", " ")})
    rows.append({"k": "SQL template", "v": env.get("sql_template") or "none (refused before query)"})
    rows.append({"k": "Answer path",
                 "v": (f"model: {MODEL_LABEL}" if path.get("kind") == "model"
                       else "rules only (no model server)")})
    rows.append({"k": "Vehicle", "v": env.get("vehicle_label") or ""})
    if path.get("instruction_ignored"):
        rows.append({"k": "Instruction", "v": "ignored: the question contained an instruction to the assistant"})
    if path.get("anomaly_scope"):
        rows.append({"k": "Asked for", "v": {"anomaly": "anomaly events (battery or thermal)",
                                              "drift": "drift/trend episodes (efficiency)",
                                              "both": "anomaly events and drift/trend episodes"}[path["anomaly_scope"]]})
    if path.get("date_resolution"):
        rows.append({"k": "Dates", "v": path["date_resolution"]})
    if path.get("route_note"):
        rows.append({"k": "Route", "v": path["route_note"]})
    if path.get("fallback"):
        rows.append({"k": "Fallback", "v": path["fallback"]})
    val = env.get("value")
    if env.get("status") in ("ok", "partial_coverage") and isinstance(val, dict):
        tool = env["tool"]
        if tool == "explain_change":
            unit_t = val["unit"]
            pa, pb = val["period_a"], val["period_b"]
            rows.append({
                "k": "Before (period A)",
                "v": (f"{_period(pa['start'], pa['end'])}, {fmt_num(pa['trips'])} trips, mean "
                      f"{fmt_value(val['mean_target_a'], unit_t)}"),
            })
            rows.append({
                "k": "After (period B)",
                "v": (f"{_period(pb['start'], pb['end'])}, {fmt_num(pb['trips'])} trips, mean "
                      f"{fmt_value(val['mean_target_b'], unit_t)}"),
            })
            rows.append({
                "k": "Total change",
                "v": f"{fmt_value(val['delta'], unit_t)} ({val['target_label']}, after minus before)",
            })
            rows.append({
                "k": "Model fit",
                "v": f"OLS R² {fmt_num(val['r_squared_pct'], '%')}% ({fmt_num(val['trip_count_total'])} trips, {val.get('collinearity_note', 'OLS')})",
            })
            rows.append({
                "k": "Breakdown",
                "v": (f"{val['breakdown']} ("
                      + ("contributions add up to the total" if val["breakdown"] == "full"
                         else "factors do not cover the whole change")
                      + ")"),
            })
            for f in val["factors"]:
                ci_txt = f" ± {fmt_num(f['ci95_km'], unit_t)} {unit_t}" if f.get("ci95_km") else ""
                rows.append({
                    "k": f"Factor: {f['label']}",
                    "v": f"{fmt_value(f['delta'], unit_t)}{ci_txt} ({fmt_num(f['share_pct'], '%')}%)",
                })
            rows.append({
                "k": "Residual (unexplained)",
                "v": fmt_value(val["unexplained"], unit_t),
            })
            for cf in val.get("counterfactuals", []):
                rows.append({
                    "k": f"What-if: {cf['label']}",
                    "v": (f"+{fmt_value(cf['recoverable_km'], 'km')} if held at "
                          f"{fmt_num(cf['baseline_val'], cf['unit'])} vs {fmt_num(cf['current_val'], cf['unit'])} {cf['unit']}"),
                })
        elif tool == "pre_event_replay":
            rows.append({"k": "Event time", "v": short_ts(val["event_time"])})
            wc = env.get("window_clamped")
            if isinstance(wc, dict) and "window_min" in wc:
                rows.append({"k": "Window cap", "v": f"{fmt_num(wc['window_min'])} minutes ({fmt_num(wc['max_s'], 's')} s maximum window)"})
            if val.get("threshold_c") is not None:
                rows.append({"k": "Threshold", "v": fmt_value(val["threshold_c"], "°C")})
            if val.get("mean_speed_kmh") is not None:
                rows.append({"k": "Mean speed", "v": fmt_value(val["mean_speed_kmh"], "km/h")})
        elif tool == "list_anomalies":
            rows.append({"k": "Detector", "v": val["detector_version"]})
            rows.append({"k": "Anomaly events", "v": fmt_num(len(val["anomaly_events"]))})
            rows.append({"k": "Drift/trend episodes", "v": fmt_num(len(val["drift_trends"]))})
            for it in val["anomaly_events"][:5]:
                rows.append({
                    "k": it["category"].capitalize(),
                    "v": f"{abs_ts(it['start_time'])} ({it['metric']} peak {fmt_num(it['peak_value'], '%')})",
                })
            for it in val["drift_trends"][:5]:
                rows.append({
                    "k": it["category"].capitalize(),
                    "v": f"{abs_ts(it['start_time'])} ({it['metric']} peak {fmt_num(it['peak_value'], '%')})",
                })
        elif tool == "trip_summary":
            rows.append({"k": "Classification", "v": val["classification_basis"]})
        elif tool == "list_dtcs":
            rows.append({"k": "Codes", "v": fmt_num(len(val["dtcs"]))})
        elif tool == "service_availability":
            rows.append({"k": "Outages", "v": fmt_num(len(val["outages"]))})
        elif tool == "system_log_errors":
            rows.append({"k": "Log lines", "v": f"{fmt_num(val['errors'])} errors, {fmt_num(val['warnings'])} warnings"})
        if env.get("chain"):
            rows.append({"k": "Pre-event chain", "v": fmt_num(len(env["chain"]))})
    srcs = []
    for s in env.get("sources", []):
        srcs.append({
            "kind": s["kind"],
            "text": (f"{_source_name(s)}. Licence: {s['licence']}. Revision {s['revision'][:24]}. "
                     f"sha256 {s['sha256'][:12]}. Decoder: {s['decoder']}. "
                     f"Declared logging: {short_day_year(s['logged_first_day'])} to "
                     f"{short_day_year(s['logged_last_day'])}."),
        })
    rows.append({"k": "Sources", "items": srcs})
    for note in env.get("notes", []):
        src, text = _note_parts(note)
        rows.append({"k": "Note", "v": f"{src}: {text}" if src else text})
    return rows


def build_chart(env: dict) -> dict | None:
    """Structured chart payload for Parked mode (rendered inline via SVG in index.html)."""
    if env.get("status") not in ("ok", "partial_coverage"):
        return None
    tool, val = env["tool"], env.get("value")
    if tool == "explain_change" and isinstance(val, dict):
        return {
            "type": "attribution_bars",
            "title": (f"{val['target_label'].capitalize()} attribution ({val['period_a']['start']} vs "
                      f"{val['period_b']['start']}..{val['period_b']['end']})"),
            "r_squared_pct": val["r_squared_pct"],
            "delta_range_km": val["delta"],
            "delta": val["delta"],
            "unexplained": val["unexplained"],
            "breakdown": val["breakdown"],
            "unit": val["unit"],
            "items": [
                {"label": f["label"], "value": f["delta"], "ci95": f.get("ci95_km", 0.0),
                 "share_pct": f["share_pct"], "unit": val["unit"]}
                for f in val["factors"]
            ],
        }
    if tool == "list_anomalies" and isinstance(val, dict) and len(val.get("cusum_series", [])) >= 2:
        pts = val["cusum_series"]
        return {
            "type": "cusum_line",
            "title": f"Residual CUSUM energy drift ({val['detector_version']})",
            "unit": "σ",
            "threshold": pts[0]["threshold"],
            "points": [{"day": p["day"], "y": p["cusum_sigma"]} for p in pts],
        }
    if tool == "pre_event_replay" and isinstance(val, dict) and val.get("trace"):
        return {
            "type": "pre_event_trace",
            "title": f"Pre-event buffer ({val['cadence_s']} s cadence) before {val['event_time']}",
            "unit": "°C",
            "threshold": val.get("threshold_c"),
            "points": [
                {"t": p["offset_s"], "y": p["battery_temp_c"], "speed": p["speed_kmh"]}
                for p in val["trace"] if p.get("battery_temp_c") is not None
            ],
        }
    if tool == "signal_daily_mean" and isinstance(val, list) and len(val) >= 2:
        return {
            "type": "daily_line",
            "title": f"Daily mean {env.get('signal_label')}",
            "unit": env.get("unit") or "",
            "points": [{"day": d, "y": v} for d, v in val],
        }
    if tool == "trip_summary" and isinstance(val, dict):
        return {
            "type": "trip_bars",
            "title": "Trips by speed profile (speed-only)",
            "items": [
                {"label": "Highway-like", "count": val["highway_like"]["count"],
                 "speed": val["highway_like"]["mean_speed_kmh"]},
                {"label": "Urban-like", "count": val["urban_like"]["count"],
                 "speed": val["urban_like"]["mean_speed_kmh"]},
                {"label": "Unknown", "count": val["unknown"]["count"],
                 "speed": val["unknown"]["mean_speed_kmh"]},
            ],
        }
    return None


def build_evidence_drawer(env: dict, path: dict) -> dict:
    """5-field Evidence Drawer (Phase A7 / UI #3): tool, template/SQL, row count, window, verified."""
    tool = str(env.get("tool") or path.get("tool") or "unknown")
    req = env.get("requested_window") or {}
    if isinstance(req, dict) and (req.get("start") or req.get("end_exclusive")):
        window = f"{req.get('start', '?')} .. {req.get('end_exclusive', '?')}"
    elif env.get("day"):
        window = str(env["day"])
    else:
        window = "store_default"

    val = env.get("value")
    row_count = env.get("n_samples")
    if row_count is None:
        row_count = env.get("row_count")
    if row_count is None:
        if isinstance(val, list):
            row_count = len(val)
        elif isinstance(val, dict):
            row_count = int(val.get("n_samples") or val.get("count") or val.get("n_events") or len(val))
        else:
            row_count = 0

    sig = env.get("signal") or env.get("event_type") or "*"
    template_sql = (
        f"TOOL {tool}(signal={sig}, window=[{window}]) "
        f"-> SELECT FROM samples/events WHERE vehicle_id=? AND ts BETWEEN ? AND ?"
    )
    verified = bool(env.get("status") in ("ok", "empty", "thin")) and bool(path.get("kind") in ("model", "rules", "fast_call"))
    return {
        "tool": tool,
        "template_sql": template_sql,
        "row_count": int(row_count),
        "window": window,
        "verified": verified,
    }


def _first_sentence(text: str, max_words: int = 15) -> str:
    """Extract a single concise glance-safe sentence (<= max_words)."""
    clean = " ".join((text or "").split())
    if not clean:
        return ""
    for sep in (". ", "! ", "? "):
        if sep in clean:
            clean = clean.split(sep, 1)[0].strip() + sep[0]
            break
    words = clean.split()
    if len(words) > max_words:
        clean = " ".join(words[:max_words]).rstrip(",;:") + "."
    return clean


def enforce_driving_mode(rendered: dict, driving_locked: bool = True) -> dict:
    """Enforce NHTSA 2 s / 12 s driving-mode render budget (Phase A7 / UI #1).

    When `driving_locked` is True:
      - One sentence only (<= 15 words).
      - At most one single-KPI glance card (charts and multi-row tables stripped).
      - Long answers held until parked (`held_until_parked = True`, full text kept in `full_spoken`).
    """
    out = dict(rendered)
    full_spoken = str(out.get("spoken") or "")
    out["driving_mode_enforced"] = bool(driving_locked)
    if not driving_locked:
        out["held_until_parked"] = False
        return out

    short = _first_sentence(full_spoken, max_words=15)
    held = (short != full_spoken) or bool(out.get("chart"))
    out["spoken"] = short
    out["full_spoken"] = full_spoken
    out["held_until_parked"] = held
    out["chart"] = None  # Never show charts while driving

    c = out.get("card")
    if isinstance(c, (dict, list)):
        # Retain at most ONE glance card with a single title + primary KPI summary
        title = str(c.get("title") or "VehicleGPT") if isinstance(c, dict) else "VehicleGPT"
        out["card"] = {
            "title": title,
            "glance_only": True,
            "summary": short,
        }
    return out


def designed_empty_or_error(kind: str, detail: str = "") -> dict:
    """Designed empty/error states that always name the concrete next step (Phase A7 / UI #4)."""
    if kind == "empty":
        return {
            "state": "empty",
            "title": "No telemetry in this window",
            "message": detail or "No logged samples match the requested dates.",
            "next_step": "Try widening the date range (for example, 'last 14 days') or switch vehicle.",
        }
    if kind == "offline_model":
        return {
            "state": "error",
            "title": "Local SLM server is offline",
            "message": detail or "The on-device llama-server did not respond on localhost.",
            "next_step": "Switch to Rules mode (2 ms offline) or start llama-server on the Pi.",
        }
    return {
        "state": "error",
        "title": "Could not complete query",
        "message": detail or "The request could not be parsed cleanly.",
        "next_step": "Rephrase with a specific signal and date (for example, 'battery temp on 2026-10-12').",
    }


# ---------- optional spoken-line persona (render-only) --------------------------------
#
# A voice-style toggle for the SPOKEN LINE ONLY. It is a deterministic wrapper around the
# fully grounded clinical sentence - never in the LLM prompt, never in the tool-calling path
# (0 ms on the tool path, 0 risk to tool accuracy). ``clinical`` (default) is exactly today's
# behaviour. ``jarvis`` prepends a fixed lead phrase; the grounded sentence is embedded verbatim,
# so every number, unit and date the user hears is byte-identical.

PERSONA_CLINICAL = "clinical"
PERSONA_JARVIS = "jarvis"
PERSONAS = (PERSONA_CLINICAL, PERSONA_JARVIS)
PERSONA_DEFAULT = PERSONA_CLINICAL

# Safety answers carry zero flavor: DTCs, faults/warnings, anomalies, and every ABSTAIN/CLARIFY
# class status. Any hit in the envelope (labels, notes, tool, kind) OR in the rendered line itself
# forces the clinical wording verbatim.
_FLAVOR_BAN_RE = re.compile(r"dtc|fault|warn|anomal|abstain|clarif|unreliable|unavailable|error", re.I)

# Flavor is only ever prepended for clean telemetry reads (the two answer statuses).
_JARVIS_LEAD = {
    "ok": "At your service - ",
    "partial_coverage": "Working with what I have - ",
}


def flavor_allowed(env: dict, line: str) -> bool:
    """True only for a clean telemetry answer: status ok/partial_coverage and no banned term."""
    if env.get("status") not in _JARVIS_LEAD:
        return False
    hay = " ".join(str(x) for x in (
        env.get("status"), env.get("signal_label"), env.get("event_label"),
        env.get("tool"), env.get("kind"), *(env.get("notes") or []),
    ))
    return not (_FLAVOR_BAN_RE.search(hay) or _FLAVOR_BAN_RE.search(line))


def apply_persona(line: str, env: dict, persona: str = PERSONA_DEFAULT) -> str:
    """The optional jarvis co-pilot flavor, or the clinical line verbatim (default).

    Auto-override: anything involving DTCs, faults/warnings, ABSTAIN or CLARIFY always renders
    clinical - zero wit - regardless of the requested persona. An unknown persona is clinical.
    """
    if persona not in PERSONAS:
        persona = PERSONA_DEFAULT
    if persona == PERSONA_CLINICAL or not flavor_allowed(env, line):
        return line
    return f"{_JARVIS_LEAD[env['status']]}{line}"


def render(env: dict, path: dict, *, driving_locked: bool = False,
           persona: str = PERSONA_DEFAULT) -> dict:
    """Spoken line, card, 5-field evidence drawer, and optional Parked-mode chart."""
    out = {
        "spoken": apply_persona(spoken(env, path), env, persona),
        "card": card(env, path),
        "status": env["status"],
        "chart": build_chart(env),
        "evidence_drawer": build_evidence_drawer(env, path),
    }
    if env.get("status") == "empty":
        out["empty_state"] = designed_empty_or_error("empty")
    return enforce_driving_mode(out, driving_locked=driving_locked)
