"""Log-probability margin clarify gate (Phase A2 / NLU #1 + Voice #1 + Feature F15).

Computes the token log-prob margin on tool and slot tokens returned by llama-server (`n_probs`),
optionally combined with ASR token log-prob confidence. Below the dev-frozen threshold, returns a
one-line clarification ("Did you mean A or B?") with two actionable ask-back chips instead of a
silent-wrong answer.

Safety rule: NEVER applies to safety intents (overheating, ADAS disengagement/takeover, AEB,
brakes, collision, DTC/fault checks, pre-event replay).
"""
from __future__ import annotations

import math
import os
import re
from typing import Any

from bench.risk_metrics import margin_to_prob

SAFETY_TOOLS = frozenset(("pre_event_replay", "signal_before_event", "list_dtcs"))
SAFETY_EVENTS = frozenset((
    "BATTERY_OVERHEAT_WARN", "ADAS_DISENGAGE", "ADAS_TAKEOVER_REQUEST",
    "AEB_ACTIVATION", "COLLISION", "LANE_DEPARTURE_WARNING", "SENSOR_BLOCKED",
))
_SAFETY_RE = re.compile(
    r"\b(overheat\w*|thermal|fire|smoke|brake\w*|aeb|collision|crash|warning\w*|alert\w*|"
    r"disengag\w*|takeover\w*|dtc\w*|fault\w*|error\s+code\w*|safe\s*stop|limp\s*mode|emergency)\b",
    re.I,
)

# Human-readable labels for ask-back chips (F15)
TOOL_LABELS: dict[str, str] = {
    "signal_daily_mean": "daily average",
    "largest_daily_drop": "largest single-day drop",
    "compare_modes": "city vs highway comparison",
    "explain_change": "range/efficiency change breakdown",
    "find_events": "event list",
    "pre_event_replay": "pre-event replay",
    "signal_before_event": "signal before event",
    "trip_summary": "trip summary",
    "list_anomalies": "detected anomalies",
    "list_dtcs": "diagnostic fault codes (DTCs)",
    "service_availability": "SOME/IP service availability",
    "system_log_errors": "QNX system log errors",
}

SIGNAL_LABELS: dict[str, str] = {
    "battery_temp_c": "battery temperature",
    "soc_pct": "battery state of charge (SoC)",
    "range_km": "driving range",
    "speed_kmh": "vehicle speed",
    "energy_kwh_100km": "energy consumption",
    "hvac_power_w": "HVAC power",
}

# Nearest semantic alternative for constructing a concrete "Did you mean A or B?" chip
TOOL_ALTERNATIVE: dict[str, str] = {
    "signal_daily_mean": "largest_daily_drop",
    "largest_daily_drop": "explain_change",
    "compare_modes": "trip_summary",
    "explain_change": "largest_daily_drop",
    "find_events": "list_anomalies",
    "trip_summary": "compare_modes",
    "list_anomalies": "list_dtcs",
    "service_availability": "system_log_errors",
    "system_log_errors": "list_anomalies",
}


def is_safety_intent(question: str, tool: str | None = None, args: dict | None = None) -> bool:
    """Return True if the query or chosen tool/event is safety-critical (never clarify-gated)."""
    if tool in SAFETY_TOOLS:
        return True
    if args and str(args.get("event_type") or "") in SAFETY_EVENTS:
        return True
    if _SAFETY_RE.search(question or ""):
        return True
    return False


def _token_margin(entry: dict[str, Any]) -> tuple[float | None, str | None]:
    """Extract (logp1 - logp2, runner_up_token) from one llama.cpp completion_probabilities item."""
    top = entry.get("top_logprobs")
    if isinstance(top, list) and top:
        vals = []
        for item in top:
            lp = item.get("logprob")
            tok = str(item.get("token") or item.get("tok_str") or "")
            if lp is not None:
                vals.append((float(lp), tok))
        vals.sort(key=lambda x: x[0], reverse=True)
        if len(vals) >= 2:
            return max(0.0, vals[0][0] - vals[1][0]), vals[1][1]
        if len(vals) == 1:
            return 20.0, None
    probs = entry.get("probs")
    if isinstance(probs, list) and probs:
        vals = []
        for item in probs:
            p = item.get("prob")
            tok = str(item.get("tok_str") or item.get("token") or "")
            if p is not None and float(p) > 0.0:
                vals.append((math.log(float(p)), tok))
        vals.sort(key=lambda x: x[0], reverse=True)
        if len(vals) >= 2:
            return max(0.0, vals[0][0] - vals[1][0]), vals[1][1]
        if len(vals) == 1:
            return 20.0, None
    return None, None


def extract_margins(completion_probs: list[dict[str, Any]] | None, raw_text: str = "") -> dict[str, Any]:
    """Compute tool-token and slot-token log-prob margins from llama-server `completion_probabilities`.

    Because GBNF constrains deterministic continuation tokens (where only 1 token is valid,
    giving margin ~20.0), the minimum margin over tool tokens and slot tokens naturally isolates
    the actual decision tokens (first branching token of the tool and of each slot).
    """
    if not completion_probs:
        return {
            "has_probs": False,
            "tool_margin": None,
            "slot_margin": None,
            "min_margin": None,
            "confidence": None,
            "runner_up_tok": None,
            "n_tokens": 0,
        }

    tool_margins: list[tuple[float, str | None]] = []
    slot_margins: list[tuple[float, str | None]] = []
    in_slot = False

    for entry in completion_probs:
        tok = str(entry.get("content") or entry.get("token") or entry.get("tok_str") or "")
        if "\n" in tok:
            break
        if " " in tok and not in_slot:
            in_slot = True
            # If the space is leading on a slot token like " range_km", count it in slot_margins
            if tok.strip():
                m, ru = _token_margin(entry)
                if m is not None:
                    slot_margins.append((m, ru))
            continue
        m, ru = _token_margin(entry)
        if m is None:
            continue
        if in_slot:
            slot_margins.append((m, ru))
        else:
            tool_margins.append((m, ru))

    t_min_pair = min(tool_margins, key=lambda x: x[0]) if tool_margins else (None, None)
    s_min_pair = min(slot_margins, key=lambda x: x[0]) if slot_margins else (None, None)

    candidates = [x for x in (t_min_pair, s_min_pair) if x[0] is not None]
    if not candidates:
        return {
            "has_probs": False,
            "tool_margin": None,
            "slot_margin": None,
            "min_margin": None,
            "confidence": None,
            "runner_up_tok": None,
            "n_tokens": len(completion_probs),
        }

    overall_min, runner_up = min(candidates, key=lambda x: x[0])
    conf = round(margin_to_prob(overall_min), 4)
    return {
        "has_probs": True,
        "tool_margin": round(t_min_pair[0], 4) if t_min_pair[0] is not None else None,
        "slot_margin": round(s_min_pair[0], 4) if s_min_pair[0] is not None else None,
        "min_margin": round(overall_min, 4),
        "confidence": conf,
        "runner_up_tok": runner_up,
        "n_tokens": len(completion_probs),
    }


def build_clarify_response(
    question: str,
    tool: str,
    args: dict[str, Any],
    margin_info: dict[str, Any],
    *,
    reason: str = "low_tool_slot_margin",
    asr_confidence: float | None = None,
) -> dict[str, Any]:
    """Build a concise one-line clarification + two actionable ask-back chips (F15)."""
    sig = str(args.get("signal") or "")
    sig_label = SIGNAL_LABELS.get(sig, sig.replace("_", " ")) if sig else ""
    primary_label = TOOL_LABELS.get(tool, tool.replace("_", " "))
    if sig_label:
        opt_a_label = f"{primary_label} ({sig_label})"
    else:
        opt_a_label = primary_label

    alt_tool = TOOL_ALTERNATIVE.get(tool, "trip_summary")
    alt_label = TOOL_LABELS.get(alt_tool, alt_tool.replace("_", " "))
    if sig_label and alt_tool in ("signal_daily_mean", "largest_daily_drop", "compare_modes", "explain_change"):
        opt_b_label = f"{alt_label} ({sig_label})"
    else:
        opt_b_label = alt_label

    date_hint = ""
    if args.get("start_day") and args.get("end_day"):
        if args["start_day"] == args["end_day"]:
            date_hint = f" on {args['start_day']}"
        else:
            date_hint = f" from {args['start_day']} to {args['end_day']}"
    elif args.get("day"):
        date_hint = f" on {args['day']}"

    q_a = f"Show {opt_a_label}{date_hint}."
    q_b = f"Show {opt_b_label}{date_hint}."
    prompt_line = f"Did you mean {opt_a_label} or {opt_b_label}?"

    return {
        "clarify": True,
        "reason": reason,
        "message": prompt_line,
        "options": [
            {"id": "opt_a", "label": opt_a_label, "tool": tool, "question": q_a},
            {"id": "opt_b", "label": opt_b_label, "tool": alt_tool, "question": q_b},
        ],
        "margin": margin_info,
        "asr_confidence": asr_confidence,
    }


def evaluate_gate(
    question: str,
    tool: str,
    args: dict[str, Any],
    margin_info: dict[str, Any],
    *,
    margin_threshold: float = 0.0,
    asr_confidence: float | None = None,
    asr_threshold: float | None = None,
) -> tuple[bool, dict[str, Any] | None]:
    """Decide whether to ask for clarification instead of answering.

    Returns `(should_clarify, clarify_payload_or_None)`.
    Never triggers on safety intents.
    """
    if is_safety_intent(question, tool, args):
        return False, None

    low_margin = (
        margin_threshold > 0.0
        and margin_info.get("has_probs")
        and margin_info.get("min_margin") is not None
        and float(margin_info["min_margin"]) < margin_threshold
    )
    low_asr = (
        asr_threshold is not None
        and asr_confidence is not None
        and float(asr_confidence) < float(asr_threshold)
    )
    if low_margin and low_asr:
        reason = "low_asr_and_tool_margin"
    elif low_asr:
        reason = "low_asr_confidence"
    elif low_margin:
        reason = "low_tool_slot_margin"
    else:
        return False, None

    return True, build_clarify_response(
        question, tool, args, margin_info, reason=reason, asr_confidence=asr_confidence
    )


ASR_GATE_REASON = "low_asr_confidence"
_ASR_ECHO_MAX = 120


def _env_float(name: str) -> float | None:
    raw = os.environ.get(name)
    return float(raw) if raw not in (None, "") else None


def asr_gate_inputs(input_mode: str | None, asr_confidence: float | None) -> tuple[float | None, float | None]:
    """(confidence, threshold) for the ASR gate. Typed input has no ASR gate: (None, None).

    Voice input uses the per-request confidence; VGPT_ASR_CONFIDENCE is only a fallback for callers that
    do not send one. The threshold is VGPT_ASR_THRESHOLD; unset means the gate is off."""
    if input_mode != "voice":
        return None, None
    conf = float(asr_confidence) if asr_confidence is not None else _env_float("VGPT_ASR_CONFIDENCE")
    return conf, _env_float("VGPT_ASR_THRESHOLD")


def asr_gate_payload(question: str, *, input_mode: str | None, asr_confidence: float | None,
                     asr_parseable: bool | None = None) -> dict[str, Any] | None:
    """The ASR gate, run before any router or model call. Returns a clarify payload when a voice transcript
    is below VGPT_ASR_THRESHOLD, else None. Safety intents are never gated (as ``evaluate_gate``)."""
    conf, thr = asr_gate_inputs(input_mode, asr_confidence)
    if conf is None or thr is None or conf >= thr:
        return None
    if is_safety_intent(question):
        return None
    heard = " ".join(str(question or "").split())[:_ASR_ECHO_MAX]
    return {
        "clarify": True,
        "reason": ASR_GATE_REASON,
        "message": f'I didn\'t catch that clearly. I heard "{heard}". Could you repeat the question?',
        "options": [],
        "margin": None,
        "asr_confidence": conf,
        "asr_threshold": thr,
        "asr_parseable": asr_parseable,
        "transcript": heard,
    }
