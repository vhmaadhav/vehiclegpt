"""Arm D: compact output (code fills what it can extract; the model fills enum slots only).

Code fills, from the question text:
  ISO dates (\\d{4}-\\d{2}-\\d{2}); for two dates the earlier is start_day, the later end_day;
  for signal_before_event the single date is day.
  minutes_before from (\\d+)\\s*min.

The model fills only the enum fields the routed tool needs, constrained by a GBNF grammar:
  signal_daily_mean / largest_daily_drop / compare_modes : signal
  find_events                                            : event_type
  signal_before_event                                    : event_type then signal (space separated)

If a regex finds no usable date or minute, the question falls back to arm C (routed, full JSON
schema) and the fallback reason is logged.
"""
from __future__ import annotations

import re

from vehicle_tools import EVENT_TYPES, SIGNALS, TOOL_ARGS

DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
MINUTES_RE = re.compile(r"(\d+)\s*min")

RANGE_FAMILIES = ("signal_daily_mean", "largest_daily_drop", "compare_modes", "find_events")

# Same descriptions as TOOL_DOCS in run_eval.py, without the tool signatures or JSON instruction.
COMPACT_SYSTEM_PROMPT = (
    "You are a vehicle information assistant. For the user's question, fill in the requested "
    "field value(s) using the exact names below.\n"
    "Signals:\n"
    "- speed_kmh: vehicle speed in km/h\n"
    "- soc_pct: traction battery state of charge in percent\n"
    "- battery_temp_c: traction battery pack temperature in degrees Celsius\n"
    "- energy_kwh_100km: energy consumption in kWh per 100 km\n"
    "- range_km: estimated remaining driving range in km\n"
    "Event types:\n"
    "- ADAS_DISENGAGE: the driver took back control from an ADAS feature\n"
    "- BATTERY_OVERHEAT_WARN: the battery pack overheating warning\n"
    "Dates are ISO YYYY-MM-DD and the data covers 2026-10-01 to 2026-10-21."
)


def user_message(question: str, family: str) -> str:
    return f"Question: {question}\nTool: {family}. Answer with the field value(s) only."


def extract_slots(question: str, family: str):
    """Return (slots, None) when the code can fill every deterministic slot, else (None, reason)."""
    dates = sorted(set(DATE_RE.findall(question)))
    if family in RANGE_FAMILIES:
        if not dates:
            return None, "no_date"
        if len(dates) != 2:
            return None, f"dates={len(dates)}"
        start_day, end_day = dates  # ISO strings sort chronologically
        slots = {"start_day": start_day, "end_day": end_day}
    elif family == "signal_before_event":
        if not dates:
            return None, "no_date"
        if len(dates) != 1:
            return None, f"dates={len(dates)}"
        slots = {"day": dates[0]}
        minutes = sorted(set(int(m) for m in MINUTES_RE.findall(question)))
        if not minutes:
            return None, "no_minutes"
        if len(minutes) != 1:
            return None, f"minutes={len(minutes)}"
        if not 1 <= minutes[0] <= 240:
            return None, "minutes_out_of_range"
        slots["minutes_before"] = minutes[0]
    else:
        return None, f"unknown_family={family}"
    return slots, None


def _enum_rule(values) -> str:
    return " | ".join('"' + v + '"' for v in values)


SIGNAL_RULE = _enum_rule(SIGNALS)
EVENT_RULE = _enum_rule(EVENT_TYPES)

GRAMMARS = {
    "signal_daily_mean": f"root ::= {SIGNAL_RULE}\n",
    "largest_daily_drop": f"root ::= {SIGNAL_RULE}\n",
    "compare_modes": f"root ::= {SIGNAL_RULE}\n",
    "find_events": f"root ::= {EVENT_RULE}\n",
    "signal_before_event": f"root ::= ({EVENT_RULE}) \" \" ({SIGNAL_RULE})\n",
}

MODEL_FIELDS = {
    "signal_daily_mean": ("signal",),
    "largest_daily_drop": ("signal",),
    "compare_modes": ("signal",),
    "find_events": ("event_type",),
    "signal_before_event": ("event_type", "signal"),
}


def grammar_for(family: str) -> str:
    return GRAMMARS[family]


def parse_model_fields(text: str, family: str):
    """Split the constrained reply into the enum fields for `family`. None when malformed."""
    fields = MODEL_FIELDS[family]
    parts = text.strip().split(" ")
    if len(parts) != len(fields):
        return None
    values = dict(zip(fields, parts))
    allowed = {"signal": SIGNALS, "event_type": EVENT_TYPES}
    for key, val in values.items():
        if val not in allowed[key]:
            return None
    return values


def assemble(family: str, slots: dict, model_values: dict) -> dict:
    """Build the full {"tool", "arguments"} object in the order of the tool's required args."""
    merged = dict(slots)
    merged.update(model_values)
    required = TOOL_ARGS[family]["required"]
    return {"tool": family, "arguments": {k: merged[k] for k in required}}


# ---------- arm E: prefilled JSON scaffold ------------------------------------------
# The assistant turn is prefilled with the fixed JSON text up to each model-chosen value.
# Each model value is generated with a grammar that allows only the enum value and its closing
# quote; the fixed text after it is appended by code. The field order is the order of the
# tool's required arguments, which is the order arm C's schema produces.

SIGNAL_Q_GRAMMAR = f'root ::= " \\"" ({SIGNAL_RULE}) "\\""\n'
EVENT_Q_GRAMMAR = f'root ::= " \\"" ({EVENT_RULE}) "\\""\n'


def scaffold(family: str, slots: dict):
    """Return (heads, grammars, tail): text before each model value, its grammar, the fixed tail."""
    if family in ("signal_daily_mean", "largest_daily_drop", "compare_modes"):
        heads = [f'{{"tool": "{family}", "arguments": {{"signal":']
        grammars = [SIGNAL_Q_GRAMMAR]
        tail = (f', "start_day": "{slots["start_day"]}", '
                f'"end_day": "{slots["end_day"]}"}}}}')
    elif family == "find_events":
        heads = [f'{{"tool": "find_events", "arguments": {{"event_type":']
        grammars = [EVENT_Q_GRAMMAR]
        tail = (f', "start_day": "{slots["start_day"]}", '
                f'"end_day": "{slots["end_day"]}"}}}}')
    elif family == "signal_before_event":
        heads = [f'{{"tool": "signal_before_event", "arguments": {{"event_type":',
                 f', "day": "{slots["day"]}", "minutes_before": {slots["minutes_before"]}, '
                 f'"signal":']
        grammars = [EVENT_Q_GRAMMAR, SIGNAL_Q_GRAMMAR]
        tail = "}}"
    else:
        raise ValueError(family)
    return heads, grammars, tail


# ---------- arm F: arm E with signal_before_event in one /completion call ------------
# One grammar generates ' "EVENT", "signal": "SIGNAL"'. Code appends the day and minutes tail.
# The output order therefore differs from arm C, but scoring compares argument values with
# sorted keys (run_eval.canon), so order does not matter. All other families use arm E's scaffold.

EVENT_SIGNAL_PAIR_GRAMMAR = (
    f'root ::= " \\"" ({EVENT_RULE}) "\\", \\"signal\\": \\"" ({SIGNAL_RULE}) "\\""\n'
)
F_PAIR_PATTERN = r' "[^"]+", "signal": "[^"]+"'


def scaffold_f(family: str, slots: dict):
    """Return (heads, grammars, tail) for arm F. Single-call for signal_before_event."""
    if family == "signal_before_event":
        heads = ['{"tool": "signal_before_event", "arguments": {"event_type":']
        grammars = [EVENT_SIGNAL_PAIR_GRAMMAR]
        tail = (f', "day": "{slots["day"]}", "minutes_before": {slots["minutes_before"]}'
                + "}}")
        return heads, grammars, tail
    return scaffold(family, slots)
