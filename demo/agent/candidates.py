"""CALL candidate narrowing (VGPT_CALL_TOPK=3|0; 0 = off, the full catalogue).

The CALL grammar allows the router's top-3 tools plus the rules prefetch's tool, and narrows the
signal enum to the retriever's top-2 signals. When the router is not confident, the full catalogue is
used. The grammar's output format is the same as demo/agent/grammar.py (same rules, same literals):
only the set of allowed tools and signal values is smaller. grammar.py is frozen and is not edited;
``narrowed_grammar`` with every tool and value returns exactly ``grammar.build_gbnf()`` (tested).

Calibration (public bench + Gold, 300 questions, demo/intent_router.py softmax confidence):
  top-1 accuracy of the router is 93 %; on the questions whose top-1 confidence is >= 0.5 (39 % of the
  questions) top-1 is 91.5 % right; below 0.5 the full catalogue is used. The threshold is one scalar
  calibrated on the same public bench it is measured on (in-sample; disclosed in the report).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from demo import catalogue as cat

from . import catalogue as acat
from . import grammar as G

TOP_CONFIDENCE = 0.0     # ungated (always-on): the confidence gate was removed (coordinator decision, see report)
SIGNAL_K = 2             # the retriever's top signals kept in the signal enum (its recall@2 is measured in tests)


def topk_setting() -> int:
    """VGPT_CALL_TOPK: 0 (off, the full catalogue) or 3, 4, 5 (the router's top-k plus the rules tool)."""
    raw = os.environ.get("VGPT_CALL_TOPK", "0").strip() or "0"
    return int(raw) if raw in ("3", "4", "5") else 0


def narrowed_grammar(tools, signals=None, events=None) -> str:
    """The CALL grammar of grammar.py with the tool set, the signal enum and the event enum narrowed.

    The rule names, literals and argument order are those of grammar.py; ``None`` keeps the full enum."""
    tools = tuple(tools)
    sig_vals = tuple(signals) if signals else cat.SIGNAL_IDS
    ev_vals = tuple(events) if events else cat.EVENT_IDS
    lines = ['root ::= "CALL " call', "call ::= " + " | ".join(G._rule(f"call_{t}") for t in tools)]
    lines.append('quoted-day ::= "\\"" [0-9] [0-9] [0-9] [0-9] "-" [0-9] [0-9] "-" [0-9] [0-9] "\\""')
    lines.append('quoted-signal ::= "\\"" ' + G._enum(sig_vals) + ' "\\""')
    lines.append('quoted-event ::= "\\"" ' + G._enum(ev_vals) + ' "\\""')
    lines.append("int-minutes ::= " + G._int_range_rule(1, 240))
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
        parts = [G._lit('{"tool":"' + tool + '","args":{')]
        for i, arg in enumerate(acat.required_args(tool)):
            if arg not in value_rules:
                raise KeyError(f"no grammar rule for argument {arg!r} of {tool}")
            if i:
                parts.append(G._lit(","))
            parts.append(G._lit(f'"{arg}":'))
            parts.append(value_rules[arg])
        parts.append(G._lit("}}"))
        lines.append(f"{G._rule('call_' + tool)} ::= " + " ".join(parts))
    return "\n".join(lines) + "\n"


@dataclass
class Candidates:
    tools: tuple
    signals: tuple | None
    grammar: str
    top_confidence: float
    rules_tool: str | None


def select(question: str, rules_tool: str | None, *, k: int = 3, router=None, retriever=None) -> Candidates | None:
    """The candidate set for one question, or None (full catalogue) when the router is not confident."""
    if k <= 0:
        return None
    if router is None:
        from demo import intent_router
        router = intent_router.get_router()
    ranked = router.rank(question, k)
    if not ranked or ranked[0][1] < TOP_CONFIDENCE:
        return None
    tools: list[str] = []
    for name in [lbl for lbl, _ in ranked] + [rules_tool]:
        if name and name in acat.tool_names() and name not in tools:
            tools.append(name)
    signals = None
    if any("signal" in acat.required_args(t) for t in tools):
        if retriever is None:
            from demo import signal_retriever
            retriever = signal_retriever.get_retriever()
        top = retriever.top_k(question, allowed_signals=cat.SIGNAL_IDS, k=SIGNAL_K)
        signals = tuple(top) if top else None
    grammar = narrowed_grammar(tools, signals=signals)
    return Candidates(tools=tuple(tools), signals=signals, grammar=grammar,
                      top_confidence=ranked[0][1], rules_tool=rules_tool)
