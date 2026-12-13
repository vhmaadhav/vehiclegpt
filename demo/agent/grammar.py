"""GBNF grammar for the model's CALL line, built from the tool schemas (demo.tools.REQUIRED).

The grammar allows exactly one line ``CALL {"tool":"<name>","args":{...}}`` where <name> is one of
the catalogue tools, the args are that tool's required arguments in schema order, and each value
has the schema's type:
  - signal and event_type: an enum of the catalogue values;
  - day fields: a quoted YYYY-MM-DD string;
  - minutes_before: an integer 1..240 (enumerated, exact);
  - window_s: a number of 2 to 4 digits (its 10..3600 range is checked by tools.validate_args).
Optional arguments are not emitted; the executors apply their defaults. Anything the grammar does
not allow cannot be generated, so the model cannot add text, a second call or another key.
"""
from __future__ import annotations

from functools import lru_cache

from demo import catalogue as cat
from demo import tools as T

from . import catalogue as acat


def _rule(name: str) -> str:
    """llama.cpp GBNF rule names take letters, digits and hyphens only (no underscores)."""
    return name.replace("_", "-")


def _lit(text: str) -> str:
    """A GBNF string literal for the given text."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _enum(values) -> str:
    return "(" + " | ".join(_lit(v) for v in values) + ")"


def _int_range_rule(lo: int, hi: int) -> str:
    return " | ".join(_lit(str(n)) for n in range(lo, hi + 1))


def build_gbnf(tools: tuple | None = None) -> str:
    """The CALL grammar for ``tools`` (default: every catalogue tool). A single tool is the rules hint."""
    return _build(tuple(tools) if tools else tuple(acat.tool_names()))


@lru_cache(maxsize=None)
def _build(tools: tuple) -> str:
    lines = ['root ::= "CALL " call', "call ::= " + " | ".join(_rule(f"call_{t}") for t in tools)]
    lines.append('quoted-day ::= "\\"" [0-9] [0-9] [0-9] [0-9] "-" [0-9] [0-9] "-" [0-9] [0-9] "\\""')
    lines.append('quoted-signal ::= "\\"" ' + _enum(cat.SIGNAL_IDS) + ' "\\""')
    lines.append('quoted-event ::= "\\"" ' + _enum(cat.EVENT_IDS) + ' "\\""')
    lines.append("int-minutes ::= " + _int_range_rule(1, 240))
    lines.append("int-window ::= [1-9] [0-9] [0-9]? [0-9]?")
    value_rules = {
        "signal": "quoted-signal",
        "event_type": "quoted-event",
        "day": "quoted-day",
        "start_day": "quoted-day",
        "end_day": "quoted-day",
        "minutes_before": "int-minutes",
        "window_s": "int-window",
    }
    for tool in tools:
        args = acat.required_args(tool)
        parts = [_lit('{"tool":"' + tool + '","args":{')]
        for i, arg in enumerate(args):
            if arg not in value_rules:
                raise KeyError(f"no grammar rule for argument {arg!r} of {tool}")
            if i:
                parts.append(_lit(","))
            parts.append(_lit(f'"{arg}":'))
            parts.append(value_rules[arg])
        parts.append(_lit("}}"))
        lines.append(f"{_rule('call_' + tool)} ::= " + " ".join(parts))
    return "\n".join(lines) + "\n"
