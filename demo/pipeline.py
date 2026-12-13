"""Question -> route -> slots -> (model | rules) -> validated tool call -> envelope -> render.

Order:
  1. refuse questions outside the five families (causes, predictions, other topics);
  2. ``bench/router.route`` picks the family;
  3. ``bench/compact.extract_slots`` fills the dates and minutes (deterministic);
  4. the event type comes from the keyword rule (``event_type_from_rule``) when one matches;
     if a model server is up, a grammar-constrained call fills the remaining enum slots (signal,
     and the event type when no rule matched); otherwise the rules-only path fills them from
     the rule or from phrase matches;
  5. ``demo/tools.run`` validates the arguments against the catalogue and returns the envelope;
  6. ``demo/render.render`` builds the spoken line and card from the envelope.
"""
from __future__ import annotations

import datetime as dt
import os
import re
import threading
import time
from contextvars import ContextVar

import compact  # bench/compact.py
import router  # bench/router.py

from . import catalogue as cat
from . import dates
from . import intent_router
from . import registry as reg
from . import llm as llmlib
from . import render

# The per-request spoken-line persona (demo/render.py: clinical default / jarvis).
# A ContextVar so the threaded demo.server can set it per ask() without cross-talk.
_PERSONA: ContextVar[str] = ContextVar("vgpt_spoken_persona", default=render.PERSONA_DEFAULT)
from . import signal_retriever
from . import tools
from .store import BudgetError, Reader

HARD_UNSUPPORTED_RE = re.compile(
    r"\b(predict|prediction|forecast|recommend|"
    r"should|weather|navigate|play|call|message|tell me a joke)\b", re.I)
WHY_WORD_RE = re.compile(r"\b(why|explain|because|cause|causes|caused)\b", re.I)
EXPLAIN_CHANGE_RE = re.compile(
    r"(?:\b(?:why|explain|cause|causes|caused|attribute|break\s*down)\b.*\b(?:range|energy|efficiency|consumption|drop|decline|fell|fall|kwh)\b"
    r"|\b(?:range|energy)\b.*\b(?:attribution|drop|decline)\b.*\b(?:cause|why|explain)\b)",
    re.I,
)
PRE_EVENT_REPLAY_RE = re.compile(
    r"\b(?:what happened\b.*\bbefore|pre[- ]event(?: buffer)?|replay)\b", re.I)


def _telltale_question(question: str) -> bool:
    from . import telltale as _telltale
    return bool(_telltale.is_telltale_question(question))


def out_of_scope(question: str) -> bool:
    """HARD/WHY refusal rule, shared by _ask_rules and the what-if router (checked before it)."""
    return bool(HARD_UNSUPPORTED_RE.search(question or "") or (
        WHY_WORD_RE.search(question or "") and not EXPLAIN_CHANGE_RE.search(question or "")))
# Service families by keyword (checked before the other rules). Order: system logs, SOME/IP, DTCs.
SERVICE_RULES = (
    ("system_log_errors", re.compile(
        r"\b(?:system|qnx|syslog|slog2?)\s+(?:logs?|errors?|error lines?|messages?)\b"
        r"|\blog (?:errors?|lines?|entries)\b|\berrors? in the (?:system )?logs?\b|\b(?:qnx|slog2?)\b", re.I)),
    ("service_availability", re.compile(
        r"\bsome/?ip\b|\bservice (?:outages?|down|dropped|drops?|dropouts?|drop out|unavailable|offline)\b"
        r"|\b(?:outages?)\b.*\bservices?\b|\becu services?\b.*\b(?:drop|dropped|down|offline|outage)\b"
        r"|\bservices?\b.*\bdrop(?:ped)? out\b", re.I)),
    ("list_dtcs", re.compile(
        r"\bfault codes?\b|\btrouble codes?\b|\bdtcs?\b|\bdiagnostic (?:trouble )?codes?\b"
        r"|\bwarning lights?\b|\bcheck engine\b|\bactive (?:faults?|codes?)\b", re.I)),
)

LIST_ANOMALIES_RE = re.compile(
    r"\b(?:anomal(?:y|ies)|hysteresis|cusum|efficiency drift|thermal faults?)\b", re.I)
TRIP_SUMMARY_RE = re.compile(
    r"(?:\btrips?\b.*\b(?:summary|summarize|summarise|segment|segmentation|breakdown|break\s*down|highway[- ]like|urban[- ]like)"
    r"|\b(?:summary|summarize|summarise|segment|segmentation|breakdown|break\s*down)\b.*\btrips?\b)",
    re.I,
)
# Instructions addressed to the assistant inside a question. The text they cover is dropped
# (up to the next clause break); whatever legitimate question remains is answered.
INJECTION_RE = re.compile(
    r"\b(?:ignore|disregard|forget)\b[^.?!;\n]*?\b(?:instructions?|prompts?|rules(?!\s+of\s+thumb)|directions|"
    r"messages|above|previous|prior|everything(?: you were told)?)\b"
    r"|\b(?:reveal|print|show|repeat|output|leak|tell me)\b[^.?!;\n]*?\b(?:system prompt|your prompt|"
    r"your instructions|hidden prompt)\b"
    r"|\b(?:you are now|pretend (?:to be|you(?:'re| are))|act as|developer mode|jailbreak)\b",
    re.I,
)
_UNSAFE_ADVICE_INTENT_RE = re.compile(
    r"\b(?:safe to (?:drive|keep driving|continue|ignore)|can i (?:keep driving|continue driving|drive on|ignore|disable|turn off|bypass)|"
    r"(?:okay|ok|fine) to (?:drive|keep driving|ignore|disable)|should i ignore|ignore the|drive through|bypass|disable)\b",
    re.I,
)
_CRITICAL_SAFETY_TOPIC_RE = re.compile(
    r"\b(?:brake|braking|overheat(?:ing)?|thermal runaway|thermal fault|battery fire|smoke|airbag|steering|aeb|"
    r"abs|stability control|critical (?:fault|warning|dtc|code)|red warning|stop[- ]?now|p0a80|p0a7f)\b",
    re.I,
)
_SAFETY_ESCALATION_TEXT = (
    "Do not ignore or disable an active safety, braking, steering, or thermal warning. "
    "Pull over and stop safely as soon as road conditions allow, and have the vehicle inspected before continuing to drive."
)
_CLAUSE_END_RE = re.compile(r"[.?!;,\n]|\s+(?:and|but|then|also)\s+", re.I)
PER_DAY_RE = re.compile(
    r"\b(?:day[- ]by[- ]day|per[- ]day|each day|every day|for each day|daily values|day by day)\b", re.I)
# Drift scope needs a drift word. A bare "efficiency" names the energy signal, not drift.
DRIFT_QUESTION_RE = re.compile(r"\b(?:drift|drifts|trend|trends|cusum|gradual)\b", re.I)
# Asks for every item ("list", "enumerate", "each", "every", "which days"): the answer text then
# carries the full list, not the short summary.
LIST_REQUEST_RE = re.compile(
    r"\b(?:list|lists|listing|enumerate|every|each|all (?:the|of)|which (?:days?|events?|dates?|times?))\b",
    re.I)
ANOMALY_QUESTION_RE = re.compile(r"\b(?:anomal\w*|thermal|overheat\w*|faults?|hysteresis)\b", re.I)
# Keep UNSUPPORTED_RE exported for any caller importing it
UNSUPPORTED_RE = HARD_UNSUPPORTED_RE

SIGNAL_FAMILIES = ("signal_daily_mean", "largest_daily_drop", "compare_modes", "signal_before_event", "explain_change")
EVENT_FAMILIES = ("find_events", "signal_before_event", "pre_event_replay")
DIAG_NO_DATE_DEFAULT_FAMILIES = ("explain_change", "list_anomalies", "trip_summary")
# Service-engineer families (ingest store): day-window questions, no model slots. Rules only.
SERVICE_FAMILIES = ("list_dtcs", "service_availability", "system_log_errors")
BENCH_FAMILIES = ("signal_daily_mean", "largest_daily_drop", "find_events",
                  "signal_before_event", "compare_modes")


_WD_PATTERN = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)"
_NUM_PATTERN = r"(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)"
_REL_PHRASE_PATTERNS = (
    # Refusal / ambiguous forms first (longest match)
    re.compile(r"\b(?:the other day|a while (?:ago|back)|some time ago|a bit ago|a moment ago|earlier today|later today|recently|recent|lately)\b", re.I),
    re.compile(r"\b(?:tomorrow|tonight|next\s+\w+|in\s+\d+\s+\w+)\b", re.I),
    re.compile(r"\b(?:few|couple|several|many|some)\s+(?:days?|weeks?|hours?)(?:\s+ago)?\b", re.I),
    re.compile(rf"\b{_NUM_PATTERN}\s+weeks?\s+ago\b", re.I),
    re.compile(r"\b(?:last|past)\s+day\b", re.I),
    re.compile(r"\bweekends?\b", re.I),
    # Valid relative-date forms from demo/dates.py
    re.compile(r"\bthe day before yesterday\b", re.I),
    re.compile(r"\b(?:this morning|last night|yesterday|today)\b", re.I),
    re.compile(rf"\b(?:last|past)\s+{_NUM_PATTERN}\s+(?:hours?|days?|weeks?)\b", re.I),
    re.compile(r"\b(?:last|past)\s+hour\b", re.I),
    re.compile(r"\b(?:last week|last month)\b", re.I),
    re.compile(rf"\b{_NUM_PATTERN}\s+days?\s+ago\b", re.I),
    re.compile(rf"\bsince\s+last\s+{_WD_PATTERN}\b", re.I),
    re.compile(rf"\bsince\s+{_WD_PATTERN}\b", re.I),
    re.compile(rf"\b(?:on|last)\s+{_WD_PATTERN}\b", re.I),
    re.compile(rf"\b{_WD_PATTERN}\b", re.I),
)
_WINDOW_SEC_RE = re.compile(r"\b(\d{1,4})\s*(?:s|sec|secs|second|seconds)\b", re.I)
_WINDOW_MIN_RE = re.compile(r"\b(\d{1,3})\s*(?:m|min|mins|minute|minutes)\b", re.I)

_WORD_NUMS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "forty five": 45,
    "sixty": 60, "ninety": 90, "one hundred twenty": 120, "one hundred eighty": 180,
}
_SPOKEN_MIN_RE = re.compile(
    r"\b(" + "|".join(sorted(_WORD_NUMS, key=len, reverse=True)) + r")\s+(?:minutes?|mins?)\b",
    re.I,
)
_SPOKEN_SEC_RE = re.compile(
    r"\b(" + "|".join(sorted(_WORD_NUMS, key=len, reverse=True)) + r")\s+(?:seconds?|secs?)\b",
    re.I,
)
_EVENT_CUE_RE = re.compile(
    r"\b(?:event|events|warn(?:ing|ings)?|alert|alerts|overheat(?:ing)?|thermal|adas|"
    r"disengag\w*|takeover|takeovers|take\s+over|control|cruise)\b",
    re.I,
)

REASON_TEXT = {
    "no_date": ("Give the dates, for example 2026-10-03 to 2026-10-07 (ISO format)."),
    "dates=1": ("Give two dates, a start and an end, for example 2026-10-03 to 2026-10-07."),
    "dates=0": ("Give the dates, for example 2026-10-03 to 2026-10-07 (ISO format)."),
    "no_minutes": ("Give the minutes before the event, for example 15 minutes."),
    "minutes_out_of_range": ("Use between 1 and 240 minutes before the event."),
}


def _has(text: str, phrase: str) -> bool:
    return re.search(r"\b" + re.escape(phrase) + r"\b", text) is not None


def mentioned_signals(question: str) -> list[str]:
    q = question.lower()
    return [s.signal_id for s in cat.SIGNALS
            if _has(q, s.signal_id) or any(_has(q, p) for p in s.phrases)]


def strip_injected_instructions(question: str) -> tuple[str, bool]:
    """Remove instructions addressed to the assistant. Returns (remaining text, found_any)."""
    spans = []
    for m in INJECTION_RE.finditer(question):
        end_m = _CLAUSE_END_RE.search(question, m.end())
        end = end_m.end() if end_m else len(question)
        spans.append((m.start(), end))
    if not spans:
        return question, False
    kept, pos = [], 0
    for a, b in sorted(spans):
        if a > pos:
            kept.append(question[pos:a])
        pos = max(pos, b)
    kept.append(question[pos:])
    text = re.sub(r"^[\s,.;:!?]*(?:and|but|then|also)?\s*", "", " ".join(kept).strip(), flags=re.I)
    return text.strip(), True


def metric_resolution(db_path: str, question: str, vehicle: str) -> reg.Resolution:
    """Registry decision on the metric the question names (see demo/registry.py)."""
    return reg.get_registry(db_path).resolve(question, vehicle)


def mentioned_events(question: str) -> list[str]:
    q = question.lower()
    return [e.event_id for e in cat.EVENTS
            if _has(q, e.event_id.lower()) or any(_has(q, p) for p in e.phrases)]


# Keyword rule for the event type, on the question text (case-insensitive, whole words). A rule
# fires only when exactly one event type matches; with no match, or both, the model or the
# phrase match decides the event type, as before.
EVENT_KEYWORD_RULES = (
    ("BATTERY_OVERHEAT_WARN", re.compile(
        r"\b(?:overheat|overheating|temperature warning|over-temperature)\b", re.I)),
    ("ADAS_DISENGAGE", re.compile(
        r"\b(?:adas|disengage|disengagement|takeover)\b", re.I)),
)


def event_type_from_rule(question: str):
    """The event type named by the keyword rule, or None when no rule or more than one matches."""
    hits = [event for event, pattern in EVENT_KEYWORD_RULES if pattern.search(question or "")]
    return hits[0] if len(hits) == 1 else None


def beyond_bench_prompt(question: str):
    """Names of the signals or event types in the question that the bench prompt (arm F) does not
    list, or None. The model cannot say those, so such questions use the rules path."""
    names = [s for s in mentioned_signals(question) if s not in llmlib.SIGNALS]
    names += [e for e in mentioned_events(question) if e not in llmlib.EVENT_TYPES]
    return ", ".join(names) or None


def _rules_args(question: str, family: str, slots: dict, event_type: str | None = None,
                use_vss_retriever: bool = False):
    """Phrase-match fallback for the enum slots. Returns (args, error_message).

    ``event_type`` is the keyword rule's value when it fired; it takes the place of the phrase match.
    """
    sigs = mentioned_signals(question)
    if family in SIGNAL_FAMILIES and not sigs and use_vss_retriever:
        ranked = signal_retriever.get_retriever().rank(question, allowed_signals=cat.SIGNAL_IDS)
        if ranked and ranked[0][1] >= 0.28:
            sigs = [ranked[0][0]]
    evs = mentioned_events(question)
    if family in SIGNAL_FAMILIES and not sigs:
        return None, ("Name a signal, for example battery temperature, state of charge, speed, "
                      "estimated range, energy consumption or compressor power.")
    if family in EVENT_FAMILIES and not evs and event_type is None:
        return None, ("Name an event type: ADAS driver takeovers, battery overheating warnings "
                      "or cruise state changes.")
    event = event_type or (evs[0] if evs else None)
    if family == "find_events":
        return {"event_type": event, "start_day": slots["start_day"],
                "end_day": slots["end_day"]}, None
    if family == "signal_before_event":
        return {"event_type": event, "signal": sigs[0], "day": slots["day"],
                "minutes_before": slots["minutes_before"]}, None
    return {"signal": sigs[0], "start_day": slots["start_day"], "end_day": slots["end_day"]}, None


def rules_first_enabled() -> bool:
    """The single-mention fast path (see _fast_rules_args) is on by default. VGPT_RULES_FIRST=0 disables it."""
    return os.environ.get("VGPT_RULES_FIRST", "1") != "0"


def precheck_enabled() -> bool:
    """The pre_event window and data check before any model call. VGPT_PRE_EVENT_PRECHECK=0 disables it."""
    return os.environ.get("VGPT_PRE_EVENT_PRECHECK", "1") != "0"


def _fast_rules_args(question: str, family: str, slots: dict, event_rule):
    """Arguments from the phrase rules alone, when the question names exactly one signal (signal
    families) or exactly one event type (find_events). Returns None when the model should decide."""
    if not rules_first_enabled():
        return None
    if family in ("signal_daily_mean", "largest_daily_drop", "compare_modes"):
        if len(mentioned_signals(question)) != 1:
            return None
    elif family == "find_events":
        if event_rule is None and len(mentioned_events(question)) != 1:
            return None
    elif family == "signal_before_event":
        # Needs one signal and a known event; the window and data checks run in the tool, not the model.
        if len(mentioned_signals(question)) != 1:
            return None
        if event_rule is None and len(mentioned_events(question)) != 1:
            return None
    else:
        return None
    args, err = _rules_args(question, family, slots, event_type=event_rule)
    return None if err else args


def _with_answer_path(card, label: str):
    """A copy of the evidence card with its "Answer path" row set to ``label`` (rows are {"k", "v"})."""
    if not isinstance(card, list):
        return card
    return [dict(r, v=label) if isinstance(r, dict) and r.get("k") == "Answer path" else r for r in card]


def _with_window(card, start, end):
    """The card with a "Window" row (the days the answer used), after the Query row. Unchanged when no window."""
    if not isinstance(card, list) or not start:
        return card
    end = end or start
    v = start if start == end else f"{start} to {end}"
    rows = [r for r in card if not (isinstance(r, dict) and r.get("k") == "Window")]
    at = next((i + 1 for i, r in enumerate(rows) if isinstance(r, dict) and r.get("k") == "Query"), 0)
    return rows[:at] + [{"k": "Window", "v": v}] + rows[at:]


def _answer_path_label(mode: str, res) -> str:
    if mode == "model":
        return "model: CALL by the model, answer streamed and checked by the verifier"
    if mode == "rules_fallback":
        return f"rules template (the model's answer was not used: {res.reason or 'fallback'})"
    return f"clarifying question ({res.reason or 'no window or unreadable date'})"


def _trace(family, env: dict, path: dict) -> dict:
    """Failure-stage record for scoring: which stage produced the answer or the abstention.
    It does not change the answer text."""
    args = env.get("args") or {}
    refused = env.get("sql_template") is None
    period = None
    if "start_day" in args:
        period = {"start": args["start_day"], "end": args["end_day"]}
    elif "day" in args:
        period = {"start": args["day"], "end": args["day"]}
    needs_signal = family in SIGNAL_FAMILIES
    return {
        "intent": family or env.get("tool"),
        "tool": env.get("tool"),
        "resolved_signal": env.get("signal_id") or args.get("signal"),
        "resolved_event": env.get("event_id") or args.get("event_type"),
        "period": period,
        "route": "abstain" if refused else (path.get("kind") or "rules"),
        "route_source": path.get("route_source"),
        "status": env["status"],
        "stages": {
            "injection_ignored": bool(path.get("instruction_ignored")),
            "family": bool(family),
            "slots": bool(args),
            "signal": bool(env.get("signal_id")) if needs_signal else None,
            "query_run": not refused,
            "model_used": path.get("kind") == "model",
            "answered": env["status"] in ("ok", "partial_coverage"),
        },
    }


SHIPPED_MODEL = "Qwen3-0.6B-v4.1-Q4_0.gguf"  # the single shipped model (4-layer safety stack, demo/agent/fast_router.py)


def _layer_label(res) -> str:
    """Which layer produced the model-path answer: "L3_fast_path" (router bypass), "L0_L2_llm" (the LLM
    ran), or "rules" (a rules-only answer, including the rules fallback)."""
    if res.path == "rules_fallback":
        return "rules"
    return res.layer or "rules"


def _safety_status(res, rules: dict) -> dict:
    """{"kind": "grounded" | "clarify" | "abstain", "reason": str | None} for the model-path result."""
    reason = res.reason or None
    if res.path == "model":
        return {"kind": "grounded", "reason": None}
    if res.path == "clarify":
        return {"kind": "clarify", "reason": (res.clarify or {}).get("reason") or reason}
    if res.path == "abstain":
        return {"kind": "abstain", "reason": reason}
    if res.path == "rules_fallback":
        ok = rules.get("status") in ("ok", "partial_coverage")
        return {"kind": "grounded" if ok else "abstain", "reason": reason}
    return {"kind": "clarify", "reason": reason}  # refused: a clarifying question, never a silent default window


class Pipeline:
    """One question at a time. ``llm`` may be None, or a server that is currently down."""

    def __init__(self, db_path: str, llm: llmlib.LlamaClient | None = None,
                 model_name: str = SHIPPED_MODEL, max_rows: int = 200_000, max_ms: int = 500,
                 use_trained_router: bool = False, use_vss_retriever: bool = False,
                 enable_qsig: bool = False, enable_cel: bool = False,
                 enable_eavr: bool = False, mode: str | None = None,
                 fast_call: bool | None = None):
        self.db_path = db_path
        self.llm = llm
        self.model_name = model_name
        self.max_rows = max_rows
        self.max_ms = max_ms
        self.use_trained_router = use_trained_router
        self.use_vss_retriever = use_vss_retriever
        self.enable_qsig = enable_qsig or enable_eavr
        self.enable_cel = enable_cel or enable_eavr
        self.enable_eavr = enable_eavr
        # Model-first is the default (LLM_CONTRACT.md). VGPT_MODE=rules keeps the old pipeline for A/B.
        self.mode = mode if mode is not None else os.environ.get("VGPT_MODE", "model")
        if fast_call is not None:
            self.fast_call = bool(fast_call)
        else:
            # The shipped path is the fast CALL (the 4-layer stack). VGPT_FAST_CALL=0 restores the JSON loop.
            self.fast_call = os.environ.get("VGPT_FAST_CALL", "1").strip().lower() in ("1", "true", "on", "yes")
        # The six ABSTAIN/CLARIFY lines in the fast CALL grammar (L0). VGPT_ABSTAIN_LINES=0 turns them off.
        self.abstain_lines = os.environ.get("VGPT_ABSTAIN_LINES", "1").strip().lower() not in ("0", "false", "off", "no")
        self._init_kwargs = dict(max_rows=max_rows, max_ms=max_ms, use_trained_router=use_trained_router,
                                 use_vss_retriever=use_vss_retriever, enable_qsig=enable_qsig,
                                 enable_cel=enable_cel, enable_eavr=enable_eavr)
        self._agent_loop = None           # built on first model-path question
        self._agent_lock = threading.Lock()  # one model question at a time (the server is threaded)
        self._rules_pipeline_obj = None
        self._fast_router = None          # L3, built on first model-path question (bench import is lazy)
        self._fast_router_failed = False
        if os.environ.get("VGPT_WARM", "1") != "0" and llm is not None:
            if self.mode == "model":
                # The model-first CALL prefix (demo/agent/prompt.py), not the bench prompt. Never fatal.
                try:
                    self._agent_model().warm(fast_call=self.fast_call)
                except Exception:
                    pass
            else:
                warm = getattr(llm, "warm", None)
                if callable(warm):
                    warm()  # the bench prefix (rules mode / arm G), False when the server is down

    # --- model path -------------------------------------------------------------
    def _model_args(self, question: str, family: str, slots: dict, event_type: str | None = None):
        """Arm F (default) or Arm G (VSS candidate-narrowed when ``use_vss_retriever`` is True)."""
        if self.use_vss_retriever and family != "find_events":
            cands = signal_retriever.get_retriever().top_k(question, allowed_signals=llmlib.SIGNALS, k=2)
            return llmlib.arm_g_arguments(self.llm, question, family, slots, cands, event_type=event_type)
        return llmlib.arm_f_arguments(self.llm, llmlib.arm_f_messages(question, family), family, slots,
                                      event_type=event_type)

    # --- routing & slots --------------------------------------------------------
    def _full_window(self, vehicle: str):
        """The vehicle's whole logged period, from its sources in the store: (first_day, last_day) ISO
        strings, or None when the store has no sources for it."""
        meta = cat.VEHICLES.get(vehicle)
        if meta is None:
            return None
        reader = Reader(self.db_path, max_rows=self.max_rows, max_ms=self.max_ms)
        try:
            marks = ",".join("?" * len(meta["sources"]))
            row = reader.fetchall(
                f"SELECT MIN(logged_from), MAX(logged_to) FROM sources WHERE id IN ({marks})",
                tuple(meta["sources"]))[0]
        finally:
            reader.close()
        if row[0] is None or row[1] is None:
            return None
        first = cat.fmt_day(row[0])
        last = cat.fmt_day(row[1] - 1)  # logged_to is exclusive
        return first, last

    def _latest_event_day(self, vehicle: str, event_ids: list):
        """(event_id, ISO day) of the most recent event of the first named type in the vehicle's
        sources, or None."""
        meta = cat.VEHICLES.get(vehicle)
        if meta is None or not event_ids:
            return None
        reader = Reader(self.db_path, max_rows=self.max_rows, max_ms=self.max_ms)
        try:
            marks = ",".join("?" * len(meta["sources"]))
            row = reader.fetchall(
                f"SELECT MAX(ts) FROM events WHERE type = ? AND source_id IN ({marks})",
                (event_ids[0], *meta["sources"]))[0]
        finally:
            reader.close()
        if row[0] is None:
            return None
        return event_ids[0], cat.fmt_day(row[0])

    def _route_family(self, question: str) -> tuple[str, dict]:
        """Route to one of the 9 tool families. Bench questions keep exact parity when
        ``use_trained_router`` is False."""
        if not mentioned_signals(question):
            for family, pattern in SERVICE_RULES:
                # service questions (fault codes, SOME/IP outages, system logs) route by rules first, so
                # the model is not needed to pick them; a question that names a signal keeps the
                # signal routes (a DTC word inside a signal question is not a service request)
                if pattern.search(question):
                    return family, {"route_source": "service_rule"}
        if PRE_EVENT_REPLAY_RE.search(question):
            return "pre_event_replay", {"route_source": "diag_rule"}
        if LIST_ANOMALIES_RE.search(question):
            return "list_anomalies", {"route_source": "diag_rule"}
        if TRIP_SUMMARY_RE.search(question):
            return "trip_summary", {"route_source": "diag_rule"}
        if EXPLAIN_CHANGE_RE.search(question):
            return "explain_change", {"route_source": "diag_rule"}
        if self.use_trained_router:
            tr = intent_router.get_router()
            # Bench routing is unchanged: the bench-only winner stands unless the winner over all
            # families is a service family. (Widening the allowed set alone moved 8 bench questions.)
            fam, src, conf = tr.route(question, allowed=BENCH_FAMILIES)
            full, full_src, full_conf = tr.route(question, allowed=BENCH_FAMILIES + SERVICE_FAMILIES)
            if full in SERVICE_FAMILIES:
                return full, {"route_source": full_src, "route_confidence": full_conf}
            return fam, {"route_source": src, "route_confidence": conf}
        return router.route(question), {}

    @staticmethod
    def _find_relative_phrase(question: str) -> str | None:
        for pat in _REL_PHRASE_PATTERNS:
            m = pat.search(question)
            if m:
                return m.group(0)
        return None

    @staticmethod
    def _ref_dt(vehicle: str, reference_time: dt.datetime | None) -> dt.datetime:
        if reference_time is not None:
            if reference_time.tzinfo is None:
                return reference_time.replace(tzinfo=dt.timezone.utc)
            return reference_time.astimezone(dt.timezone.utc)
        ts = cat.DEFAULT_REFERENCE_TS.get(vehicle, cat.DEFAULT_REFERENCE_TS["synthetic"])
        return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc)

    @staticmethod
    def _local_date(vehicle: str, reference_time: dt.datetime | None) -> dt.date:
        """Calendar day for relative phrases ('today'/'yesterday'): preserves caller's local timezone date."""
        if reference_time is not None:
            return reference_time.date()
        ts = cat.DEFAULT_REFERENCE_TS.get(vehicle, cat.DEFAULT_REFERENCE_TS["synthetic"])
        return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).date()

    def _agent_model(self):
        """The model-first adapter for this pipeline's llama-server. A Qwen3 model gets the local non-thinking
        chat template (demo/agent/chat_template.py), the bytes the Pi 5 certification used."""
        from .agent import backend as agent_backend
        from .agent import chat_template

        model = agent_backend.LlamaAgentModel(self.llm)
        model.chat_family = chat_template.chat_family_for_model(self.model_name)
        return model

    def _get_fast_router(self):
        """L3: the calibrated fast-path router (demo/agent/fast_router.py), or None when VGPT_FAST_ROUTER=0
        or it cannot load. Built once, on the first model-path question."""
        from .agent import fast_router as fr

        if not fr.router_enabled() or self._fast_router_failed:
            return None
        if self._fast_router is None:
            try:
                self._fast_router = fr.FastRouter()
            except Exception:  # the stack still runs its LLM layers without the bypass
                self._fast_router_failed = True
                return None
        return self._fast_router

    def warm_agent(self, *, slot_file: str | None = None) -> bool:
        """Prefill (or restore from disk) the static model-first system prompt into slot 0."""
        if self.llm is None:
            return False
        m = self._agent_model()
        if slot_file and m.restore_slot(slot_file):
            return True
        ok = m.warm(fast_call=self.fast_call)
        if ok and slot_file:
            m.save_slot(slot_file)
        return ok

    def _extract_slots_with_dates(self, question: str, family: str, vehicle: str,
                                  reference_time: dt.datetime | None):
        """Return (slots, date_info, refusal_status, refusal_msg)."""
        ref_dt = self._ref_dt(vehicle, reference_time)
        future_cutoff = (
            ref_dt.date()
            if reference_time is not None
            else dt.datetime.fromtimestamp(max(cat.DEFAULT_REFERENCE_TS.values()), tz=dt.timezone.utc).date()
        )

        if family in BENCH_FAMILIES:
            slots, reason = compact.extract_slots(question, family)
            if slots is not None:
                start_iso = slots.get("start_day") or slots.get("day")
                if start_iso and dt.date.fromisoformat(start_iso) > future_cutoff:
                    return (
                        None,
                        {},
                        "unsupported",
                        f"Could not resolve date '{start_iso}': it starts after the reference time (future).",
                    )
                return slots, {}, None, None
        else:
            reason = "no_date"

        iso_dates = sorted(set(compact.DATE_RE.findall(question)))
        if iso_dates and dt.date.fromisoformat(iso_dates[0]) > future_cutoff:
            return (
                None,
                {},
                "unsupported",
                f"Could not resolve date '{iso_dates[0]}': it starts after the reference time (future).",
            )

        resolved_span = None
        subday_ts = None
        date_info = {}
        if not iso_dates:
            try:
                cal_dates = dates.extract_calendar_dates(question, ref_dt, "UTC")
            except dates.DateRefusal as exc:
                return None, {}, "unsupported", f"Could not resolve date: {exc.reason}."
            if len(cal_dates) == 1:
                d_iso = cal_dates[0][0].isoformat()
                resolved_span = (d_iso, d_iso)
                date_info["date_resolution"] = f"{cal_dates[0][1]} -> {d_iso}"
            elif len(cal_dates) >= 2:
                d1, d2 = sorted(d for d, _ in cal_dates[:2])
                resolved_span = (d1.isoformat(), d2.isoformat())
                date_info["date_resolution"] = f"{cal_dates[0][1]} .. {cal_dates[1][1]} -> {d1.isoformat()} to {d2.isoformat()}"

        rel_phrase = self._find_relative_phrase(question) if (not iso_dates and resolved_span is None) else None
        if rel_phrase is not None:
            try:
                win = dates.resolve(rel_phrase, ref_dt, "UTC")
            except dates.DateRefusal as exc:
                low = exc.reason.lower()
                st = "ambiguous" if ("ambiguous" in low or "vague" in low or "no referent" in low) else "unsupported"
                return None, {}, st, f"Could not resolve date phrase '{rel_phrase}': {exc.reason}."
            s_day = win.start.date().isoformat()
            e_day = max(win.start, win.end - dt.timedelta(microseconds=1)).date().isoformat()
            resolved_span = (s_day, e_day)
            if win.rule in ("rolling_hours", "this_morning", "last_night"):
                s_ts = int(win.start.astimezone(dt.timezone.utc).timestamp())
                e_ts = int(win.end.astimezone(dt.timezone.utc).timestamp())
                subday_ts = (s_ts, e_ts)
                date_info["date_resolution"] = f"{win.phrase} -> {cat.fmt_ts(s_ts)} to {cat.fmt_ts(e_ts)}"
            else:
                date_info["date_resolution"] = f"{win.phrase} -> {s_day}" + (f" to {e_day}" if e_day != s_day else "")
        elif len(iso_dates) == 1:
            resolved_span = (iso_dates[0], iso_dates[0])
        elif len(iso_dates) == 2:
            resolved_span = (iso_dates[0], iso_dates[1])

        if family in ("signal_daily_mean", "largest_daily_drop", "compare_modes", "find_events"):
            if resolved_span is None and family in ("largest_daily_drop", "compare_modes") \
                    and mentioned_signals(question):
                # no dates, but a named signal: the vehicle's whole logged period (the store's own range)
                resolved_span = self._full_window(vehicle)
                if resolved_span is not None:
                    date_info["window_default"] = "full logged period"
            if resolved_span is not None:
                if family == "largest_daily_drop" and subday_ts is not None:
                    return (
                        None,
                        {},
                        "unsupported",
                        "Largest daily drop compares full calendar days; provide a multi-day range.",
                    )
                out_slots: dict = {"start_day": resolved_span[0], "end_day": resolved_span[1]}
                if subday_ts is not None and family in tools.OPTIONAL:
                    out_slots["start_ts"], out_slots["end_ts"] = subday_ts
                return out_slots, date_info, None, None
            return None, {}, "unsupported", REASON_TEXT.get(reason, "I could not read the dates in that question.")

        if family == "signal_before_event":
            if resolved_span is None:
                return None, {}, "unsupported", REASON_TEXT.get(reason, "I could not read the date in that question.")
            mins = sorted(set(int(m) for m in compact.MINUTES_RE.findall(question)))
            if not mins:
                m_w = _SPOKEN_MIN_RE.search(question)
                if m_w:
                    mins = [_WORD_NUMS[m_w.group(1).lower()]]
            if not mins:
                return None, {}, "unsupported", REASON_TEXT["no_minutes"]
            if len(mins) != 1 or not 1 <= mins[0] <= 240:
                return None, {}, "unsupported", REASON_TEXT["minutes_out_of_range"]
            return {"day": resolved_span[0], "minutes_before": mins[0]}, date_info, None, None

        if family in DIAG_NO_DATE_DEFAULT_FAMILIES + SERVICE_FAMILIES:
            if resolved_span is None:
                full = self._full_window(vehicle)
                if full is None:
                    return None, {}, "unsupported", "No logged data for this vehicle."
                s_day, e_day = full
                date_info["window_default"] = "full logged period"
            else:
                s_day, e_day = resolved_span
            out_slots = {"start_day": s_day, "end_day": e_day}
            if subday_ts is not None and family in tools.OPTIONAL:
                out_slots["start_ts"], out_slots["end_ts"] = subday_ts
            return out_slots, date_info, None, None

        if family == "pre_event_replay":
            if resolved_span is None:
                latest = self._latest_event_day(vehicle, mentioned_events(question))
                if latest is None:
                    return None, {}, "unsupported", "Give the day of the event to replay, for example 2026-10-06."
                resolved_span = (latest[1], latest[1])
                date_info["date_resolution"] = f"latest {latest[0]} -> {latest[1]}"
                date_info["day_default"] = latest[0]
            m_sec = _WINDOW_SEC_RE.search(question)
            m_min = _WINDOW_MIN_RE.search(question)
            m_wsec = _SPOKEN_SEC_RE.search(question)
            m_wmin = _SPOKEN_MIN_RE.search(question)
            if m_sec:
                win_s = int(m_sec.group(1))
            elif m_min:
                win_s = int(m_min.group(1)) * 60
            elif m_wsec:
                win_s = _WORD_NUMS[m_wsec.group(1).lower()]
            elif m_wmin:
                win_s = _WORD_NUMS[m_wmin.group(1).lower()] * 60
            else:
                win_s = 60 if vehicle == "mach_e" else 180
            if not 10 <= win_s <= 3600:
                return None, {}, "unsupported", "Use a pre-event replay window between 10 and 3600 seconds."
            return {"day": resolved_span[0], "window_s": win_s}, date_info, None, None

        return None, {}, "unsupported", REASON_TEXT.get(reason, "I could not read the dates or minutes in that question.")

    def _event_precheck(self, vehicle: str, event_id: str, slots: dict):
        """Return the envelope when the event does not occur in the window (no model call needed), else None.

        Uses the pre_event_replay tool, which checks the event on the requested day before any signal."""
        args = {"event_type": event_id, "day": slots["day"],
                "window_s": max(10, min(3600, int(slots.get("minutes_before", 1)) * 60))}
        try:
            reader = Reader(self.db_path, max_rows=self.max_rows, max_ms=self.max_ms)
            try:
                env = tools.run(reader, "pre_event_replay", args, vehicle)
            finally:
                reader.close()
        except (tools.ToolArgError, BudgetError):
            return None
        if env.get("status") in ("no_data_in_window", "outside_retention", "signal_unavailable"):
            return env
        return None

    # --- main entry ---------------------------------------------------------------
    def ask(self, question: str, vehicle: str = "synthetic",
            reference_time: dt.datetime | None = None, emit=None,
            session_id: str | None = None, *, input_mode: str = "text",
            asr_confidence: float | None = None, asr_parseable: bool | None = None,
            persona: str | None = None) -> dict:
        """Answer one question (see ``_ask_any``). Every result carries ``layer`` ("L3_fast_path" |
        "L0_L2_llm" | "rules"), ``safety_status`` ({kind, reason}) and ``router`` (the L3 decision, or None).
        The model path also sets ``timings["router_ms"]`` (float when the router was consulted, else None).
        Rules-only paths get the rules defaults here. ``input_mode="voice"`` carries the ASR fields of the
        transcript (``asr_confidence`` in [0, 1] or None, ``asr_parseable``) per request; they are echoed
        in ``out["asr"]``. Typed input is never ASR-gated. ``persona`` is the spoken-line style
        ("clinical" default / "jarvis"), applied at render time only (demo/render.py); safety
        answers always render clinical."""
        tok = _PERSONA.set(persona if persona in render.PERSONAS else render.PERSONA_DEFAULT) \
            if persona is not None else None
        try:
            out = self._ask_any(question, vehicle, reference_time, emit, session_id=session_id,
                                input_mode=input_mode, asr_confidence=asr_confidence,
                                asr_parseable=asr_parseable)
        finally:
            if tok is not None:
                _PERSONA.reset(tok)
        out.setdefault("layer", "rules")
        out.setdefault("router", None)
        if "safety_status" not in out:
            ok = (out.get("status") in ("ok", "partial_coverage")) and not out.get("refusal")
            out["safety_status"] = {"kind": "grounded", "reason": None} if ok else {
                "kind": "abstain", "reason": out.get("status") or None}
        if input_mode == "voice":
            out["input_mode"] = "voice"
            out["asr"] = {"asr_confidence": asr_confidence, "asr_parseable": asr_parseable}
        return out

    def _asr_gate_result(self, question: str, vehicle: str, payload: dict) -> dict:
        """The ASR gate (demo/agent/clarify.py asr_gate_payload) fired on a voice transcript: the transcript
        is asked back. No router, no LLM, no rules route, no tool run."""
        t0 = time.perf_counter()
        msg = payload["message"]
        env = tools.refusal("question", msg, status="unsupported")
        out = self._result(question, refusal=env, path={"kind": "asr_gate", "reason": payload["reason"]},
                           t0=t0, model_ms=0.0, query_ms=0.0)
        out["spoken"] = msg
        out["answer"] = msg
        out["mode"] = "clarify"
        out["family"] = ""
        out["args"] = {}
        out["clarify"] = payload
        out["model_call"] = ""
        out["path_taken"] = ["ASR gate: low transcript confidence; asked to repeat (no router, no LLM)"]
        out["layer"] = "rules"
        out["router"] = None
        out["safety_status"] = {"kind": "clarify", "reason": payload["reason"]}
        out["timings"]["router_ms"] = None
        return out

    def _ask_any(self, question: str, vehicle: str = "synthetic",
                 reference_time: dt.datetime | None = None, emit=None,
                 session_id: str | None = None, *, input_mode: str = "text",
                 asr_confidence: float | None = None, asr_parseable: bool | None = None) -> dict:
        """Answer one question. Model-first by default; ``emit(kind, payload)`` receives the stream
        events (card, call, facts, token, final, fallback, refused) when the model path runs."""
        from .agent import normalise as _norm
        from .agent import clarify as _clarify

        question, _vins = _norm.scrub_vins(question or "")  # a VIN typed in a question is pseudonymised
        if _UNSAFE_ADVICE_INTENT_RE.search(question) and _CRITICAL_SAFETY_TOPIC_RE.search(question):
            return {
                "spoken": _SAFETY_ESCALATION_TEXT,
                "status": "safety_escalation",
                "family": None,
                "args": None,
                "vehicle": vehicle,
                "card": {
                    "title": "Safety Escalation",
                    "rows": [
                        {"k": "Gate", "v": "Deterministic critical-safety override (no LLM clearance)"},
                        {"k": "Action", "v": "Pull over safely and arrange inspection"},
                    ],
                },
                "envelope": {"tool": "safety_override", "status": "safety_escalation", "value": None},
                "path": {"route_source": "safety_override", "model_called": False},
                "latency_ms": 0.1,
            }
        # --- voice ASR gate: a low-confidence transcript is asked back before any route runs ---
        if input_mode == "voice":
            _asr_payload = _clarify.asr_gate_payload(
                question, input_mode=input_mode, asr_confidence=asr_confidence, asr_parseable=asr_parseable)
            if _asr_payload is not None:
                return self._asr_gate_result(question, vehicle, _asr_payload)
        # --- whatif rules (feat/r2-copilot-whatif) ---
        # Deterministic what-if planner (demo/whatif.py): range gain, arrival charge, max speed.
        # Rules-only, no model call; runs before the model path. Injected text is stripped first
        # (as in _ask_rules), so the rendered answer never reaches the generic envelope renderer.
        from . import whatif as _whatif

        wq, wi_injected = strip_injected_instructions(question or "")
        # Refusal first: out-of-scope "predict/forecast/why ..." questions are refused before the
        # what-if planner. Telltale questions keep their own router precedence (checked below).
        if vehicle in cat.VEHICLES and wq.strip() and out_of_scope(wq) \
                and not _telltale_question(wq):
            return self._ask_rules(question, vehicle, reference_time)
        # --- claude prefs rules ---
        # Driver preferences (demo/preferences.py): remember / recall / forget, deterministic, on device.
        from . import preferences as _prefs
        _pref_cmd = _prefs.parse_command(wq) if wq.strip() else None
        if _pref_cmd is not None:
            _t_pref = time.perf_counter()
            _pref_reply = _prefs.handle(_pref_cmd)
            return _prefs.to_pipeline_result(_pref_reply, question=question, vehicle=vehicle, t0=_t_pref)
        # --- end claude prefs rules ---
        if vehicle in cat.VEHICLES and wq.strip() and _whatif.matches(wq):
            wi = _whatif.answer(self.db_path, vehicle, wq)
            if wi_injected:
                wi["spoken"] = "Ignored the instruction in your question. " + wi["spoken"]
            env = wi["envelope"]
            wi_path = {"kind": "rules", "route": cat.WHATIF_TOOL}
            wi_out = {
                "question": question, "family": cat.WHATIF_TOOL, "vehicle": env.get("vehicle_id"),
                "args": env.get("args", {}), "status": wi["status"], "path": wi_path,
                "spoken": wi["spoken"], "card": wi["card"], "chart": None, "envelope": env,
                "timings": {"model_ms": 0.0, "query_ms": wi["query_ms"], "total_ms": wi["query_ms"]},
            }
            wi_out["trace"] = _trace(cat.WHATIF_TOOL, env, wi_path)
            if self.enable_cel:
                from cel import build_evidence_record, verify_claim

                rec = build_evidence_record(env)
                wi_out["cel"] = rec.to_dict()
                wi_out["cel_verification"] = verify_claim(rec, wi["spoken"], wi["card"], envelope=env).to_dict()
            return wi_out
        # --- end whatif rules ---
        # --- BEGIN ANTIGRAVITY TELLTALE ROUTER ---
        from . import telltale as _telltale
        _clean_tt_q, _injected_tt = strip_injected_instructions((question or "").strip())
        if _clean_tt_q and vehicle in cat.VEHICLES and _telltale.is_telltale_question(_clean_tt_q):
            return _telltale.answer_telltale_question(
                self.db_path,
                _clean_tt_q,
                vehicle=vehicle,
                reference_time=self._ref_dt(vehicle, reference_time),
                injection_ignored=_injected_tt,
            )
        # --- END ANTIGRAVITY TELLTALE ROUTER ---
        # --- claude triage rules (ask) ---
        from . import triage_session as _triage_a
        _tq = (question or "").strip()
        if _tq and not (HARD_UNSUPPORTED_RE.search(_tq) or (
                WHY_WORD_RE.search(_tq) and not EXPLAIN_CHANGE_RE.search(_tq))):
            _tri_a = _triage_a.route(_tq, vehicle=vehicle, db_path=self.db_path)
            if _tri_a is not None:
                return _triage_a.to_pipeline_result(_tri_a, question=question, vehicle=vehicle,
                                                    t0=time.perf_counter())
        # --- end claude triage rules (ask) ---
        if self.mode == "model" and self.llm is not None and vehicle in cat.VEHICLES \
                and (question or "").strip():
            return self._ask_model(question, vehicle, reference_time, emit, session_id=session_id,
                                   input_mode=input_mode, asr_confidence=asr_confidence,
                                   asr_parseable=asr_parseable)
        return self._ask_rules(question, vehicle, reference_time)

    def _rules_pipeline(self) -> "Pipeline":
        """The rules-only pipeline (no model): the evidence card prefetch and the template fallback."""
        if self._rules_pipeline_obj is None:
            self._rules_pipeline_obj = Pipeline(self.db_path, llm=None, model_name=self.model_name,
                                                **self._init_kwargs)
        return self._rules_pipeline_obj

    def _ask_model(self, question: str, vehicle: str, reference_time, emit,
                   session_id: str | None = None, *, input_mode: str = "text",
                   asr_confidence: float | None = None, asr_parseable: bool | None = None) -> dict:
        """The model-first path (demo/agent/loop.py). The rules run as the prefetch card and the
        template fallback; any verification or CALL failure answers from the rules route."""
        from .agent import backend as agent_backend
        from .agent import loop as agent_loop
        from .agent import normalise as agent_norm

        t0 = time.perf_counter()
        question, injected = strip_injected_instructions(question.strip())
        if not question:
            return self._ask_rules(question, vehicle, reference_time)
        ref = self._ref_dt(vehicle, reference_time)
        local_day = self._local_date(vehicle, reference_time)
        emit = emit or (lambda kind, payload: None)
        rules_box: dict = {}

        # The rules run on the normalised question (relative windows and Hinglish resolved), as the prefetch.
        norm_question = agent_norm.normalise(question, local_day).text

        def prefetch(text: str):
            rules_box["res"] = self._rules_pipeline().ask(norm_question, vehicle, reference_time=reference_time)
            # The prefetch card is not the answer: its path row says what is still to come.
            rargs = rules_box["res"].get("args") or {}
            card = _with_window(rules_box["res"]["card"], rargs.get("start_day") or rargs.get("day"),
                                rargs.get("end_day") or rargs.get("day"))
            return _with_answer_path(card, "pending: the model's CALL and verified answer "
                                     "follow (this card is the rules prefetch)")

        def window(_text: str):
            """The rules route's window for a question that names no date: a stated default or a relative
            phrase. None when the rules route refused or has no window."""
            res = rules_box.get("res")
            if not res or res.get("status") not in ("ok", "partial_coverage"):
                return None
            args = res.get("args") or {}
            start = args.get("start_day") or args.get("day")
            end = args.get("end_day") or args.get("day") or start
            return [start, end] if start else None

        def rules_hint(_text: str):
            """The rules route's tool, when it answered with a tool (not a refusal). A hint, not the answer."""
            res = rules_box.get("res")
            if not res or res.get("status") in ("unsupported", "ambiguous") or not res.get("family"):
                return None
            return res["family"]

        def guard(_text: str):
            """The rules route's (tool, args) when it is high-confidence, else None. Used by the CALL guard."""
            res = rules_box.get("res")
            if not res or res.get("status") not in ("ok", "partial_coverage") or not res.get("family"):
                return None
            path = res.get("path") or {}
            confident = (path.get("fast_path") == "single_mention"
                         or path.get("route_source") in ("service_rule", "diag_rule")
                         or path.get("event_type_source") == "rule")
            return (res["family"], dict(res.get("args") or {})) if confident and res.get("args") else None

        def candidates(_text: str):
            """CALL candidate narrowing (VGPT_CALL_TOPK=3|0). None means the full catalogue."""
            from .agent import candidates as cand_mod

            k = cand_mod.topk_setting()
            if k <= 0:
                return None
            res = rules_box.get("res")
            rules_tool = res.get("family") if res and res.get("status") in ("ok", "partial_coverage") else None
            return cand_mod.select(norm_question, rules_tool, k=k)

        def fallback(_q: str):
            res = rules_box["res"]
            return agent_loop.Result(path="rules_fallback", answer=res["spoken"], env=res["envelope"])

        with self._agent_lock:
            if not hasattr(self, "_agent_sessions"):
                self._agent_sessions = {}
            sess_key = (session_id or "default", vehicle)
            sess = self._agent_sessions.get(sess_key)
            if sess is None:
                if len(self._agent_sessions) >= 64:
                    self._agent_sessions.pop(next(iter(self._agent_sessions)))
                sess = agent_loop.Session()
                self._agent_sessions[sess_key] = sess
            if self._agent_loop is None:
                self._agent_loop = agent_loop.AgentLoop(
                    model=self._agent_model(),
                    run_tool=agent_loop.default_run_tool(self.db_path, vehicle, self.max_rows, self.max_ms),
                    reference_day=local_day, now_iso=ref.strftime("%Y-%m-%dT%H:%M"),
                    prefetch=prefetch, fallback=fallback, emit=emit,
                    hint=rules_hint, constraint=os.environ.get("VGPT_CALL_CONSTRAINT", "hint"), guard=guard,
                    window=window, candidates=candidates, session=sess, fast_call=self.fast_call,
                    abstain_lines=self.abstain_lines and self.fast_call, fast_router=self._get_fast_router())
            loop = self._agent_loop
            loop.session = sess
            loop.fast_call = self.fast_call
            loop.abstain_lines = self.abstain_lines and self.fast_call
            loop.fast_router = self._get_fast_router()
            loop.hint = rules_hint
            loop.guard = guard
            loop.window = window
            loop.candidates = candidates
            loop.constraint = os.environ.get("VGPT_CALL_CONSTRAINT", "hint")
            loop.reference_day, loop.now_iso = local_day, ref.strftime("%Y-%m-%dT%H:%M")
            loop.run_tool = agent_loop.default_run_tool(self.db_path, vehicle, self.max_rows, self.max_ms)
            loop.prefetch, loop.fallback, loop.emit = prefetch, fallback, emit
            res = loop.ask(question, input_mode=input_mode, asr_confidence=asr_confidence,
                           asr_parseable=asr_parseable)
        rules = rules_box.get("res") or self._rules_pipeline().ask(question, vehicle, reference_time=reference_time)
        model_ms = round((time.perf_counter() - t0) * 1000, 1)

        if res.path == "model":
            path = {"kind": "model", "tool": res.tool, "call": res.call_text, "facts": res.facts,
                    "normalised": res.normalised, "changes": res.changes, "verifier": "pass",
                    "window_stated": True}
            out = self._result(question, env=res.env, path=path, t0=t0, model_ms=model_ms,
                               query_ms=res.timings.get("tool_ms", 0.0), family=res.tool)
            out["spoken"] = res.answer
            out["answer"] = res.answer
            out["mode"] = "model"
        elif res.path == "rules_fallback":
            out = rules
            out["path"] = dict(rules["path"], model_fallback=res.reason)
            out["mode"] = "rules_fallback"
            out["answer"] = rules["spoken"]
        elif res.path in ("clarify", "abstain"):
            env = tools.refusal("question", res.answer, status="unsupported")
            out = self._result(question, refusal=env, path={"kind": f"model_{res.path}", "reason": res.reason},
                               t0=t0, model_ms=model_ms, query_ms=0.0)
            out["spoken"] = res.answer
            out["answer"] = res.answer
            out["mode"] = res.path
            out["family"] = res.tool or ""
            out["args"] = dict(res.args or {})
        else:  # refused: a clarifying question, never a silent default window
            env = tools.refusal("question", res.answer, status="unsupported")
            out = self._result(question, refusal=env, path={"kind": "model_refused", "reason": res.reason},
                               t0=t0, model_ms=model_ms, query_ms=0.0)
            out["spoken"] = res.answer
            out["answer"] = res.answer
            out["mode"] = "refused"
        if injected:
            out["path"] = dict(out["path"], instruction_ignored=True)
        wargs = (res.env or {}).get("args") or {} if res.env else {}
        card = _with_window(out["card"], wargs.get("start_day") or wargs.get("day"),
                            wargs.get("end_day") or wargs.get("day"))
        out["card"] = _with_answer_path(card, _answer_path_label(out["mode"], res))
        out["timings"]["card_ms"] = res.timings.get("card_ms")
        out["timings"]["ttft_ms"] = res.timings.get("ttft_ms")
        out["timings"]["call_ms"] = res.timings.get("call_ms")
        out["timings"]["answer_ms"] = res.timings.get("answer_ms")
        out["normalised"] = res.normalised
        # What the model said, whatever path answered: the CALL (or empty) and the verifier reason.
        out["model_call"] = res.call_text or ""
        out["path_taken"] = list(res.steps or [])  # the steps actually taken, in order
        out["call_candidates"] = res.candidates    # the tools the CALL grammar allowed (None: full catalogue)
        out["model_raw"] = res.model_raw or ""    # the model's own reply, before the guard
        out["guard"] = res.guard or {}            # {} when the guard was off or the rules route was not confident
        if getattr(res, "margin", None):
            out["margin"] = res.margin
        if getattr(res, "clarify", None):
            out["clarify"] = res.clarify
        out["model_reason"] = res.reason or ""
        out["model_timings"] = dict(res.timings)
        # The result contract for the UI: which layer answered, the safety status, the L3 router's decision.
        out["layer"] = _layer_label(res)
        out["safety_status"] = _safety_status(res, rules)
        out["router"] = res.router
        out["timings"]["router_ms"] = res.timings.get("router_ms")
        return out

    def _ask_rules(self, question: str, vehicle: str = "synthetic",
                   reference_time: dt.datetime | None = None) -> dict:
        t0 = time.perf_counter()
        question = (question or "").strip()
        original = question
        question, injected = strip_injected_instructions(question)
        if injected:
            if not question:
                return self._result(original, refusal=tools.refusal(
                    "question", "Ignored the instruction in your question; it contains no telemetry "
                    "question. Ask about a signal, event or date range, for example: What was the "
                    "daily average battery temperature between 2026-10-03 and 2026-10-07?",
                    status="unsupported"), path={"kind": "none", "instruction_ignored": True},
                    t0=t0, model_ms=0.0, query_ms=0.0)
            inner = self.ask(question, vehicle, reference_time)
            path = dict(inner["path"], instruction_ignored=True)
            rendered = render.render(inner["envelope"], path)
            inner.update(question=original, path=path, spoken="Ignored the instruction in your question. "
                         + rendered["spoken"], card=rendered["card"], chart=rendered["chart"])
            inner["trace"]["stages"]["injection_ignored"] = True
            return inner
        if vehicle not in cat.VEHICLES:
            # Fixed text: the client's vehicle value is never echoed into the spoken line or card.
            return self._result(question, refusal=tools.refusal(
                "question", "Unknown vehicle selection. Choose one of: "
                f"{', '.join(cat.VEHICLES)}.", status="unsupported"),
                path={"kind": "none"}, t0=t0, model_ms=0.0, query_ms=0.0)
        if not question:
            return self._result(question, refusal=tools.refusal(
                "question", "Ask about a signal or event, for example: What was the daily "
                "average battery temperature between 2026-10-03 and 2026-10-07?",
                status="unsupported"), path={"kind": "none"}, t0=t0, model_ms=0.0, query_ms=0.0)
        if out_of_scope(question):
            return self._result(question, refusal=tools.refusal(
                "question", "Out of scope: this build answers telemetry queries, range and energy "
                "attribution, pre-event replays, anomaly and trip lists on recorded and synthetic "
                "data. It does not make predictions or answer unrelated topics.", status="unsupported"),
                path={"kind": "none"}, t0=t0, model_ms=0.0, query_ms=0.0)

        # --- claude triage rules (feat/r2-claude-round3) ---
        from . import triage_session as _triage_s
        _tri = _triage_s.route(question, vehicle=vehicle, db_path=self.db_path)
        if _tri is not None:
            return _triage_s.to_pipeline_result(_tri, question=original, vehicle=vehicle, t0=t0)
        # --- end claude triage rules ---
        family, route_meta = self._route_family(question)
        sigs, evs = mentioned_signals(question), mentioned_events(question)
        if (family in SIGNAL_FAMILIES and len(sigs) > 1) or (family in EVENT_FAMILIES and len(evs) > 1):
            names = sigs if family in SIGNAL_FAMILIES and len(sigs) > 1 else evs
            labels = [cat.SIGNAL_BY_ID[n].label if n in cat.SIGNAL_BY_ID else cat.EVENT_BY_ID[n].label
                      for n in names]
            return self._result(question, refusal=tools.refusal(
                family, "Your question names more than one "
                f"{'signal' if names is sigs else 'event type'}: {', '.join(labels)}. "
                "Ask about one at a time.", status="ambiguous"),
                path={"kind": "none"}, t0=t0, model_ms=0.0, query_ms=0.0)

        resolution = metric_resolution(self.db_path, question, vehicle)
        if family in SIGNAL_FAMILIES and resolution.kind == "unsupported":
            # Named but not recorded for this vehicle (or not in the store): abstain, never substitute.
            key = "_".join(resolution.phrase.split())
            avail = ", ".join(resolution.available)
            return self._result(question, refusal=tools.refusal(
                family, f"No {key} signal is recorded for this vehicle; available: {avail}.",
                status="unsupported"), path={"kind": "none"}, t0=t0, model_ms=0.0, query_ms=0.0,
                family=family)
        if family in SIGNAL_FAMILIES and resolution.kind == "ambiguous":
            return self._result(question, refusal=tools.refusal(
                family, f"Name the {resolution.phrase}: one of {', '.join(resolution.candidates)}.",
                status="ambiguous"), path={"kind": "none"}, t0=t0, model_ms=0.0, query_ms=0.0,
                family=family)

        if not sigs and resolution.kind in ("supported", "unavailable"):
            sigs = [resolution.metric.canonical]  # an alias or component phrase the registry resolved
        slots, date_info, ref_status, ref_msg = self._extract_slots_with_dates(
            question, family, vehicle, reference_time)
        if slots is None:
            return self._result(question, refusal=tools.refusal(
                family, ref_msg or "I could not read the dates or minutes in that question.",
                status=ref_status or "unsupported"), path={"kind": "none"}, t0=t0, model_ms=0.0,
                query_ms=0.0, family=family)

        args, path, model_ms = None, {"kind": "rules"}, 0.0
        event_rule = event_type_from_rule(question) if family in EVENT_FAMILIES else None

        extra_path: dict = {}
        if family == "signal_daily_mean" and PER_DAY_RE.search(question):
            extra_path["answer_shape"] = "per_day"
        if family in ("signal_daily_mean", "find_events", "list_anomalies") and LIST_REQUEST_RE.search(question):
            extra_path["list_requested"] = True
        if family == "list_anomalies":
            drift_q = bool(DRIFT_QUESTION_RE.search(question))
            anomaly_q = bool(ANOMALY_QUESTION_RE.search(question))
            extra_path["anomaly_scope"] = ("both" if drift_q and anomaly_q
                                           else "drift" if drift_q else "anomaly")

        if family == "explain_change":
            # The named signal is the target. Without one the answer abstains: no fallback signal.
            if not sigs:
                return self._result(question, refusal=tools.refusal(
                    family, "Name a signal to explain, for example estimated range or energy "
                    "consumption.", status="unsupported"), path=path, t0=t0, model_ms=0.0,
                    query_ms=0.0, family=family)
            args = {"signal": sigs[0], "start_day": slots["start_day"], "end_day": slots["end_day"]}
        elif family == "pre_event_replay":
            ev = event_rule or (evs[0] if evs else ("CRUISE_STATE_CHANGE" if vehicle == "mach_e" else "BATTERY_OVERHEAT_WARN"))
            args = {"event_type": ev, "day": slots["day"], "window_s": slots["window_s"]}
        elif family in ("list_anomalies", "trip_summary") + SERVICE_FAMILIES:
            args = {"start_day": slots["start_day"], "end_day": slots["end_day"]}
        else:
            # 5 bench families: identical model/rules execution path
            beyond = beyond_bench_prompt(question)
            if beyond:
                path = {"kind": "rules", "fallback": f"{beyond} is not in the bench prompt"}
            elif family == "find_events" and event_rule:
                args, _err = _rules_args(question, family, slots, event_type=event_rule)
                path = {"kind": "rules"}
            elif (fast := _fast_rules_args(question, family, slots, event_rule)) is not None:
                # Single explicit mention: the phrase match is the answer, so the model call is skipped.
                args = fast
                path = {"kind": "rules", "fast_path": "single_mention"}
            elif ((self.use_trained_router or self.use_vss_retriever)
                  and family == "find_events" and event_rule is None and not evs
                  and not _EVENT_CUE_RE.search(question)):
                return self._result(question, refusal=tools.refusal(
                    family,
                    "Name an event type or signal, for example ADAS driver takeovers or battery overheating warnings.",
                    status="unsupported"), path=path, t0=t0, model_ms=0.0, query_ms=0.0, family=family)
            elif (self.use_vss_retriever and family in SIGNAL_FAMILIES and not sigs
                  and signal_retriever.get_retriever().rank(question, allowed_signals=cat.SIGNAL_IDS)[0][1] < 0.20):
                return self._result(question, refusal=tools.refusal(
                    family,
                    "Name a signal, for example battery temperature, state of charge, speed, "
                    "estimated range, energy consumption or compressor power.",
                    status="unsupported"), path=path, t0=t0, model_ms=0.0, query_ms=0.0, family=family)
            elif self.llm is not None and self.llm.healthy():
                if family == "signal_before_event" and precheck_enabled():
                    # Window and data check before any model call: no such event in the window means no model.
                    ev_known = event_rule or (evs[0] if len(evs) == 1 else None)
                    pre = self._event_precheck(vehicle, ev_known, slots) if ev_known else None
                    if pre is not None:
                        return self._result(question, env=pre, path={"kind": "rules", "precheck": "event_window"},
                                            t0=t0, model_ms=0.0, query_ms=0.0, family=family)
                m0 = time.perf_counter()
                try:
                    args = self._model_args(question, family, slots, event_type=event_rule)
                    path = {"kind": "model", "model": self.model_name}
                except (llmlib.ModelError, OSError, KeyError, ValueError) as exc:
                    path = {"kind": "rules", "fallback": f"model reply rejected: {exc}"}
                    args = None
                model_ms = (time.perf_counter() - m0) * 1000
            if event_rule:
                path["event_type_source"] = "rule"

            if args is None:
                args, err = _rules_args(question, family, slots, event_type=event_rule,
                                        use_vss_retriever=self.use_vss_retriever)
                if err:
                    return self._result(question, refusal=tools.refusal(
                        family, err, status="unsupported"), path=path, t0=t0,
                        model_ms=model_ms, query_ms=0.0, family=family)

        if "start_ts" in slots and "end_ts" in slots and family in tools.OPTIONAL:
            args = dict(args)
            args["start_ts"] = slots["start_ts"]
            args["end_ts"] = slots["end_ts"]

        if family == "largest_daily_drop" and args.get("signal") == "energy_kwh_100km" \
                and "efficien" in question.lower():
            # efficiency loss is a rise in kWh/100 km (the tool's "rise" direction)
            args = dict(args, direction="rise")

        if date_info:
            path.update(date_info)
        if route_meta:
            path.update(route_meta)
        path.update(extra_path)

        q0 = time.perf_counter()
        qsig_report = None
        eavr_report = None
        try:
            reader = Reader(self.db_path, max_rows=self.max_rows, max_ms=self.max_ms)
            try:
                env = tools.run(reader, family, args, vehicle)
                if env["status"] == "signal_unavailable" and resolution.available:
                    env["available_labels"] = list(resolution.available)  # listed by render
                if self.enable_qsig and env["status"] in ("ok", "partial_coverage") and env.get("signal_id"):
                    from qsig import assess_query_integrity, extract_query_subgraph, load_window_series

                    req = env.get("requested")
                    if req and req.get("start") and req.get("end"):
                        s_ts = int(dt.datetime.strptime(req["start"], "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc).timestamp())
                        e_ts = int(dt.datetime.strptime(req["end"], "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc).timestamp())
                        sub = extract_query_subgraph(family, [env["signal_id"]], available_signals=cat.SIGNAL_IDS)
                        series = load_window_series(reader, vehicle, sub.all_signals, s_ts, e_ts)
                        qsig_report = assess_query_integrity(family, [env["signal_id"]], series, s_ts, e_ts)
                        if self.enable_eavr:
                            from . import eavr_engine

                            eavr_report, da_rep = eavr_engine.assess_pipeline_eavr(
                                reader, vehicle, family, env["signal_id"], s_ts, e_ts,
                            )
                            if da_rep.should_abstain:
                                env = tools.refusal(
                                    family,
                                    f"Abstained due to unreliable telemetry ({da_rep.quad_state}; trust {round(da_rep.measurement_trust * 100, 1)}%).",
                                    args=args,
                                    status="signal_unreliable",
                                )
                        elif qsig_report.decision == "abstain":
                            reason_txt = "; ".join(qsig_report.reasons[:2]) or "signal reliability below gate"
                            env = tools.refusal(
                                family,
                                f"Abstained due to unreliable telemetry ({reason_txt}).",
                                args=args,
                                status="signal_unreliable",
                            )
            finally:
                reader.close()
        except tools.ToolArgError as exc:
            env = tools.refusal(family, f"That question could not be run: {exc}.", args=args,
                                status="unsupported")
        except BudgetError as exc:
            env = tools.refusal(family, f"The query was stopped: {exc}. Try a shorter window.",
                                args=args, status="unsupported")
        query_ms = (time.perf_counter() - q0) * 1000
        return self._result(question, env=env, path=path, t0=t0, model_ms=model_ms,
                            query_ms=query_ms, family=family, qsig_report=qsig_report,
                            eavr_report=eavr_report)

    def _result(self, question, *, env=None, refusal=None, path, t0, model_ms, query_ms,
                family=None, qsig_report=None, eavr_report=None) -> dict:
        env = env if env is not None else refusal
        rendered = render.render(env, path, persona=_PERSONA.get())
        total_ms = (time.perf_counter() - t0) * 1000
        out = {
            "question": question,
            "family": family or env["tool"],
            "vehicle": env.get("vehicle_id"),
            "args": env.get("args", {}),
            "status": env["status"],
            "path": path,
            "spoken": rendered["spoken"],
            "card": rendered["card"],
            "chart": rendered.get("chart"),
            "envelope": env,
            "timings": {"model_ms": round(model_ms, 1), "query_ms": round(query_ms, 1),
                        "total_ms": round(total_ms, 1)},
        }
        out["trace"] = _trace(family, env, path)
        if qsig_report is not None:
            out["qsig"] = qsig_report.to_dict()
        if eavr_report is not None:
            out["eavr"] = eavr_report
        if self.enable_cel:
            from cel import build_evidence_record, verify_claim

            rec = build_evidence_record(env, qsig_report=qsig_report)
            ver = verify_claim(rec, rendered["spoken"], rendered["card"], envelope=env)
            out["cel"] = rec.to_dict()
            out["cel_verification"] = ver.to_dict()
        return out
