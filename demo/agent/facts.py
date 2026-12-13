"""Deterministic FACTS renderer (LLM_CONTRACT.md s.2): one tool envelope in, <= 120 tokens out.

Lines, in a fixed order:
  FACTS
  F0 now=<iso>
  F1 tool=<name> status=<status> window=<from>..<to> [unit=<u>]
  F2 signal=<label> ... / event=<label> ...
  F3.. value rows (deterministic order, truncated with "+N more")
  EVID <n> rows (<source kinds>)
Vehicle and free-text strings (labels, messages, notes, source names) are always JSON-quoted, so a
QNX message or a DTC text is attributed data and cannot open a block or add a line.
"""
from __future__ import annotations

import json
import re

import prompt_channels

WINDOW_RE = re.compile(r"window=(\d{4}-\d{2}-\d{2})\.\.(\d{4}-\d{2}-\d{2})")
BUDGET_TOKENS = 120
_CHARS_PER_TOKEN = 3  # conservative estimate used by the budget check


def approx_tokens(text: str) -> int:
    return -(-len(text) // _CHARS_PER_TOKEN)


def _quote(value) -> str:
    """A string as a JSON string (readable Unicode), with angle brackets and ampersands escaped."""
    t = json.dumps(prompt_channels.neutralise(value), ensure_ascii=False)
    return t.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _safe_key(k) -> str:
    s = prompt_channels.neutralise(str(k))
    if re.fullmatch(r"[A-Za-z0-9_.\-]+", s):
        return s
    return _quote(s)


def _num(x) -> str:
    if isinstance(x, bool) or x is None:
        return "none"
    if isinstance(x, float):
        return f"{x:.2f}".rstrip("0").rstrip(".") if abs(x) < 1e15 else str(x)
    if isinstance(x, int):
        return str(x)
    if isinstance(x, (dict, list, tuple)):
        return _quote(json.dumps(x, ensure_ascii=False, sort_keys=True))
    return _quote(str(x))


def _day(text) -> str:
    """Date part of a 'YYYY-MM-DD HH:MM' or 'YYYY-MM-DD' string."""
    s = str(text or "")
    m = re.match(r"\d{4}-\d{2}-\d{2}", s)
    return m.group(0) if m else s


def _rows(value) -> list[str]:
    """Value rows as strings, in the order the tool produced them."""
    if value is None:
        return []
    if isinstance(value, dict):
        return [f"{_safe_key(k)}={_quote(v) if isinstance(v, str) else _num(v)}" for k, v in sorted(value.items())]
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            if isinstance(item, (list, tuple)):
                out.append(" ".join(_quote(v) if isinstance(v, str) else _num(v) for v in item))
            elif isinstance(item, dict):
                out.append(" ".join(f"{_safe_key(k)}={_quote(v) if isinstance(v, str) else _num(v)}"
                                    for k, v in sorted(item.items())))
            else:
                out.append(_quote(item) if isinstance(item, str) else _num(item))
        return out
    return [_quote(value) if isinstance(value, str) else _num(value)]


def _has_data(env: dict) -> bool:
    return env.get("status") == "ok" and env.get("value") not in (None, [], {})


def _inline(value) -> str:
    """Single-line neutralised metadata token (no CR/LF that could forge a new FACTS line)."""
    return re.sub(r"[\r\n]+", " ", prompt_channels.neutralise(str(value or ""))).strip()


def render(env: dict | None, now: str, *, unit_view: dict | None = None) -> str:
    """FACTS text for one envelope. ``unit_view`` (from normalise.convert_envelope) carries the
    display unit and marks converted values; the envelope itself stays metric."""
    if env is None:
        env = {"tool": "none", "status": "unsupported", "message": "", "value": None}
    lines = ["FACTS", f"F0 now={_inline(now)}"]
    window = ""
    req = env.get("requested") or {}
    if req.get("start") and req.get("end"):
        window = f" window={_inline(_day(req['start']))}..{_inline(_day(req['end']))}"
    args = env.get("args") or {}
    lookback = ""
    if args.get("minutes_before") is not None:
        lookback += f" minutes_before={_num(args['minutes_before'])}"
    if args.get("window_s") is not None:
        lookback += f" window_s={_num(args['window_s'])}"
    unit = env.get("unit")
    unit_part = ""
    if unit_view and unit_view.get("display"):
        unit_part = f" unit={_inline(unit_view['display'])} converted_from={_inline(unit_view['source'])}"
    elif unit:
        unit_part = f" unit={_inline(unit)}"
    lines.append(f"F1 tool={_inline(env.get('tool'))} status={_inline(env.get('status'))}{window}{lookback}{unit_part}")
    ident = []
    if env.get("signal_label"):
        ident.append(f"signal={_quote(env['signal_label'])}")
    if env.get("event_label"):
        ident.append(f"event={_quote(env['event_label'])}")
    if env.get("vehicle_label"):
        ident.append(f"vehicle={_quote(env['vehicle_label'])}")
    if ident:
        lines.append("F2 " + " ".join(ident))
    if env.get("message"):
        lines.append(f"NOTE {_quote(env['message'])}")
    rows = _rows(env.get("value")) if _has_data(env) else []
    if unit_view and unit_view.get("values") is not None and rows:
        rows = _rows(unit_view["values"])
    body_start = len(lines)
    for i, row in enumerate(rows):
        lines.append(f"F{3 + i} {row}")
    kinds = sorted({str(s.get("kind")) for s in env.get("sources") or [] if isinstance(s, dict)})
    evid = f"EVID {int(env.get('count') or 0)} rows ({', '.join(kinds) or 'none'})"
    text = "\n".join(lines + [evid])
    # Budget: drop value rows from the end, then mark them.
    keep = len(rows)
    while approx_tokens(text) > BUDGET_TOKENS and keep > 0:
        keep -= 1
        trimmed = lines[:body_start] + [f"F{3 + i} {r}" for i, r in enumerate(rows[:keep])]
        trimmed.append(f"F{3 + keep} +{len(rows) - keep} more")
        text = "\n".join(trimmed + [evid])
    if approx_tokens(text) > BUDGET_TOKENS:
        text = "\n".join(lines[:body_start] + ["F3 truncated"] + [evid])
    return text


def has_data(env: dict | None) -> bool:
    return env is not None and _has_data(env)
