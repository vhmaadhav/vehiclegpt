"""Deterministic follow-up resolver: multi-turn slot carry-over for the read-only tools.

Status: BUILT (this module and its unit tests). NOT wired into demo/agent/loop.py. See
docs/r2/SDV_ROADMAP.md for the hook and its status.

Plugs in before the L3 router and the L0 GBNF model. The caller passes the question, the previous
resolved turn (``Session.last()`` in loop.py: its tool and args) and the store's reference day:

    r = followup.resolve_followup(question, session.last(), reference_day)
    Resolved   -> run each ``r.calls`` through run_tool (outcome.precheck still applies), render, record
    Clarify    -> emit the clarify payload; no tool runs
    NotFollowup-> continue to L3 / L0 exactly as today

The resolver never reads a model, never reads the wall clock and never guesses. Anything it cannot
bind to exactly one slot is a Clarify. Dates are computed from ``reference_day`` only.

Supported follow-ups (see ``_window_phrase`` and ``_entity``):
  relative day      "what about yesterday?", "and the day before?", "the day before yesterday"
  shift             "earlier" / "later" (same length), "a week earlier" / "a week later"
  weekday           "and on Tuesday?" -> the most recent Tuesday strictly before the reference day
                    (same window length as the previous turn). A weekday equal to the reference
                    day's weekday is a Clarify: "today" and "last <weekday>" are both possible.
  comparison        "compare that with Tuesday" -> two calls on the same tool, one per window
  signal / event    "same for battery temperature" -> swap the signal (or event) slot when the
                    phrase maps to exactly one catalogue entry
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass

from demo import catalogue as cat
from demo import tools as T

WEEKDAYS = {
    "monday": 0, "mon": 0, "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2, "thursday": 3, "thu": 3, "thur": 3, "thurs": 3,
    "friday": 4, "fri": 4, "saturday": 5, "sat": 5, "sunday": 6, "sun": 6,
}
_WD_ALT = "|".join(sorted(WEEKDAYS, key=len, reverse=True))

# Leading cue words, stripped repeatedly (longest first). "led" records that a cue was present.
_LEADS = ("and what about", "and how about", "what about", "how about", "same thing for", "same for",
          "same on", "same with", "and for", "and on", "and then", "and", "so", "then", "also", "now",
          "ok", "okay", "on", "for")
_LEAD_RE = re.compile(r"^(?:(?:" + "|".join(re.escape(x) for x in _LEADS) + r")\s+)")
_SUFFIX_RE = re.compile(r"\s+(?:too|as well|instead|please|again|then|now)$")

_COMPARE_RE = re.compile(
    r"^(?:compare|comparing)\s+(?:(?:that|this|it|those|them)\s+)?(?:with|to|against|and)?\s*(?P<other>.+)$")
_HOW_COMPARE_RE = re.compile(r"^how does (?:that|it|this|those) compare (?:with|to)\s+(?P<other>.+)$")
_VERSUS_RE = re.compile(r"^(?:that|it|this|those)\s+(?:versus|vs)\s+(?P<other>.+)$")
_ISO_RE = re.compile(r"^(?:on )?(?P<day>\d{4}-\d{2}-\d{2})$")
_WEEKDAY_RE = re.compile(rf"^(?:on )?(?P<wd>{_WD_ALT})$")
_DAY_BEFORE_RE = re.compile(r"^(?:the )?(?:day before(?: that)?|day before that|day prior|previous day|day earlier)$")
_DAY_AFTER_RE = re.compile(r"^(?:the )?(?:day after(?: that)?|next day|day after that)$")
_PERIOD_BACK_RE = re.compile(r"^(?:earlier|before that|the period before|the previous period)$")
_PERIOD_FWD_RE = re.compile(r"^(?:later|after that|the period after|the next period)$")
_WEEK_BACK_RE = re.compile(r"^(?:a week earlier|one week earlier|a week before|one week before|the week before)$")
_WEEK_FWD_RE = re.compile(r"^(?:a week later|one week later|a week after|one week after|the week after)$")
_WINDOW_WORD_RE = re.compile(
    rf"\b(?:yesterday|today|day before|day after|earlier|later|week|{_WD_ALT})\b")


@dataclass(frozen=True)
class PreviousCall:
    """The previous resolved turn: the tool and its args (loop.Turn carries both)."""
    tool: str
    args: dict


@dataclass(frozen=True)
class ToolCall:
    tool: str
    args: dict


@dataclass(frozen=True)
class Resolved:
    tool: str                   # the first call's tool
    args: dict                  # the first call's args (for a comparison: the previous window)
    explanation: str            # for the Engineer view; says which slot changed and from what
    rule: str                   # relative_day | shift | weekday | explicit_day | comparison | signal_swap | event_swap
    calls: tuple = ()          # every call to run, in order; one call unless a comparison
    kind: str = "resolved"


@dataclass(frozen=True)
class Clarify:
    reason: str                 # a short code, e.g. no_previous_turn, weekday_is_today, signal_ambiguous
    text: str                   # the question to put to the driver
    kind: str = "clarify"


@dataclass(frozen=True)
class NotFollowup:
    reason: str
    kind: str = "not_a_followup"


FollowupResult = Resolved | Clarify | NotFollowup


class _Clarify(Exception):
    def __init__(self, reason: str, text: str):
        super().__init__(reason)
        self.reason = reason
        self.text = text


# ---------- normalisation and cue stripping ------------------------------------------

def _norm(question: str) -> str:
    text = (question or "").strip().lower().replace("’", "'")
    text = re.sub(r"[?!.,;:]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _strip_leads(text: str) -> tuple[str, bool]:
    led = False
    while True:
        m = _LEAD_RE.match(text + " ")
        if not m or not text:
            break
        text = text[m.end():].strip()
        led = True
    return text, led


def _unsuffix(text: str) -> str:
    return _SUFFIX_RE.sub("", text).strip()


# ---------- windows -----------------------------------------------------------------

Window = tuple  # (start: dt.date, end: dt.date), both inclusive


def _days(w: Window) -> int:
    return (w[1] - w[0]).days + 1


def _shift(w: Window, n: int) -> Window:
    return (w[0] + dt.timedelta(days=n), w[1] + dt.timedelta(days=n))


def _window_of(args: dict) -> Window | None:
    if "start_day" in args and "end_day" in args:
        return (dt.date.fromisoformat(args["start_day"]), dt.date.fromisoformat(args["end_day"]))
    if "day" in args:
        d = dt.date.fromisoformat(args["day"])
        return (d, d)
    return None


def _weekday_window(wd: int, length: int, ref: dt.date) -> Window:
    if wd == ref.weekday():
        raise _Clarify("weekday_is_today",
                       f"{ref.strftime('%A')} is today. Do you mean today, or the last {ref.strftime('%A')}?")
    start = ref - dt.timedelta(days=1)
    while start.weekday() != wd:
        start -= dt.timedelta(days=1)
    while start + dt.timedelta(days=length - 1) >= ref:   # the window must end before the reference day
        start -= dt.timedelta(days=7)
    return (start, start + dt.timedelta(days=length - 1))


def _ret(start: dt.date, end: dt.date, rule: str, words: str) -> tuple:
    return ((start, end), rule, words)


def _window_phrase(phrase: str, prev: Window | None, ref: dt.date) -> tuple | None:
    """Return ((start, end), rule, words) for a window phrase, None if the phrase is not one.
    Raises _Clarify when it is a window phrase that needs a previous window and there is none.
    ``prev`` is the previous turn's window (None when the previous turn had none)."""
    p = _unsuffix(phrase)
    if p == "yesterday":
        return _ret(ref - dt.timedelta(days=1), ref - dt.timedelta(days=1), "relative_day", "yesterday")
    if p == "today":
        return _ret(ref, ref, "relative_day", "today")
    if p in ("the day before yesterday", "day before yesterday"):
        d = ref - dt.timedelta(days=2)
        return _ret(d, d, "relative_day", "the day before yesterday")
    if _DAY_BEFORE_RE.match(p) or _DAY_AFTER_RE.match(p) or _PERIOD_BACK_RE.match(p) \
            or _PERIOD_FWD_RE.match(p) or _WEEK_BACK_RE.match(p) or _WEEK_FWD_RE.match(p):
        if prev is None:
            raise _Clarify("no_previous_window", "Which dates was the last question about?")
        length = _days(prev)
        if _DAY_BEFORE_RE.match(p):
            d = prev[0] - dt.timedelta(days=1)
            return _ret(d, d, "relative_day", "the day before the previous window")
        if _DAY_AFTER_RE.match(p):
            d = prev[1] + dt.timedelta(days=1)
            return _ret(d, d, "relative_day", "the day after the previous window")
        if _PERIOD_BACK_RE.match(p):
            return _ret(*_shift(prev, -length), "shift", "the same length, earlier")
        if _PERIOD_FWD_RE.match(p):
            return _ret(*_shift(prev, length), "shift", "the same length, later")
        if _WEEK_BACK_RE.match(p):
            return _ret(*_shift(prev, -7), "shift", "one week earlier")
        return _ret(*_shift(prev, 7), "shift", "one week later")
    m = _WEEKDAY_RE.match(p)
    if m:
        length = _days(prev) if prev is not None else 1
        w = _weekday_window(WEEKDAYS[m.group("wd")], length, ref)
        return _ret(w[0], w[1], "weekday", m.group("wd").capitalize())
    m = _ISO_RE.match(p)
    if m:
        d = dt.date.fromisoformat(m.group("day"))
        length = _days(prev) if prev is not None else 1
        return _ret(d, d + dt.timedelta(days=length - 1), "explicit_day", m.group("day"))
    return None


def _check_future(window: Window, ref: dt.date) -> None:
    if window[1] > ref:
        raise _Clarify("future_day", f"{window[1].isoformat()} is after the reference date "
                                      f"{ref.isoformat()}. Which dates should I use?")


# ---------- entities (signals and events) ---------------------------------------------

def _entity_table() -> dict:
    table: dict[str, dict[str, set]] = {"signal": {}, "event": {}}
    for s in cat.SIGNALS:
        for ph in (*s.phrases, s.label):
            table["signal"].setdefault(ph.lower(), set()).add(s.signal_id)
    for e in cat.EVENTS:
        for ph in (*e.phrases, e.label):
            table["event"].setdefault(ph.lower(), set()).add(e.event_id)
    return table


_ENTITIES = _entity_table()


def _entity(phrase: str) -> tuple[str, set] | None:
    """Exact phrase match only. Returns (kind, ids) or None. Multiple ids means ambiguity."""
    p = _unsuffix(phrase)
    if p.startswith("the "):
        p = p[4:]
    hits = []
    for kind, table in _ENTITIES.items():
        if p in table:
            hits.append((kind, table[p]))
    if not hits:
        return None
    if len(hits) > 1 or len(hits[0][1]) > 1:
        ids = set().union(*(ids for _, ids in hits))
        raise _Clarify("signal_ambiguous", f"Which one do you mean: {', '.join(sorted(ids))}?")
    return hits[0]


# ---------- tool-call assembly --------------------------------------------------------

def _validated(tool: str, args: dict) -> dict:
    try:
        return T.validate_args(tool, args)
    except T.ToolArgError as exc:
        raise _Clarify("invalid_args", f"That follow-up does not fit {tool}: {exc}") from exc


def _with_window(tool: str, args: dict, window: Window) -> dict:
    new = dict(args)
    for key in ("start_day", "end_day", "day"):
        new.pop(key, None)
    if "day" in T.REQUIRED.get(tool, ()):
        if window[0] != window[1]:
            raise _Clarify("single_day_tool",
                           f"{tool} works on one day. Which day should I use, {window[0]} or another?")
        new["day"] = window[0].isoformat()
    else:
        new["start_day"] = window[0].isoformat()
        new["end_day"] = window[1].isoformat()
    return new


def _window_label(w: Window) -> str:
    return w[0].isoformat() if w[0] == w[1] else f"{w[0].isoformat()} to {w[1].isoformat()}"


def _subject(args: dict) -> str:
    bits = [args[k] for k in ("signal", "event_type") if k in args]
    return " ".join(bits) if bits else "the query"


# ---------- the resolver ---------------------------------------------------------------

def _as_prev(prev) -> PreviousCall | None:
    if prev is None:
        return None
    if isinstance(prev, PreviousCall):
        return prev
    return PreviousCall(tool=str(prev.tool), args=dict(prev.args or {}))


def _as_day(reference_day) -> dt.date:
    return reference_day.date() if isinstance(reference_day, dt.datetime) else reference_day


def _resolve_compare(prev: PreviousCall, other: str, ref: dt.date) -> FollowupResult:
    if prev.tool not in T.TEMPLATES or _window_of(prev.args) is None:
        return Clarify("no_previous_window", "The last question had no dates to compare against.")
    prev_win = _window_of(prev.args)
    try:
        got = _window_phrase(other, prev_win, ref)
    except _Clarify as c:
        return Clarify(c.reason, c.text)
    if got is None:
        return Clarify("comparison_target",
                       "I can compare with a day or a window, for example yesterday or Tuesday.")
    win, rule, words = got
    try:
        _check_future(win, ref)
        first = _validated(prev.tool, dict(prev.args))
        second = _validated(prev.tool, _with_window(prev.tool, prev.args, win))
    except _Clarify as c:
        return Clarify(c.reason, c.text)
    expl = (f"Compared {_subject(first)} over {_window_label(prev_win)} (the previous turn) with "
            f"{_window_label(win)} ({words}), using {prev.tool} for each window.")
    return Resolved(tool=prev.tool, args=first, explanation=expl, rule="comparison",
                    calls=(ToolCall(prev.tool, first), ToolCall(prev.tool, second)))


def resolve_followup(question: str, prev, reference_day) -> FollowupResult:
    """Resolve ``question`` against the previous resolved turn ``prev`` (PreviousCall, a loop.Turn, or None).

    ``reference_day`` is the store's "today" (a date). Deterministic: same inputs, same result.
    """
    ref = _as_day(reference_day)
    prev_call = _as_prev(prev)
    text = _norm(question)
    if not text:
        return NotFollowup("empty_question")

    for rx in (_COMPARE_RE, _HOW_COMPARE_RE, _VERSUS_RE):
        m = rx.match(text)
        if m:
            if prev_call is None:
                return Clarify("no_previous_turn", "What should I compare that with? Please ask the first question again.")
            return _resolve_compare(prev_call, m.group("other"), ref)

    rest, led = _strip_leads(text)
    if not rest:
        return NotFollowup("no_followup_pattern")
    rest_u = _unsuffix(rest)

    prev_win = _window_of(prev_call.args) if prev_call is not None else None
    try:
        got = _window_phrase(rest, prev_win, ref)
    except _Clarify as c:
        if prev_call is None:
            # a relative phrase with nothing before it: a cue asks for a previous turn, a bare date does not
            return Clarify("no_previous_turn", "Which question should I change? Please ask it again.") if led \
                else NotFollowup("no_previous_turn")
        return Clarify(c.reason, c.text)
    if got is not None:
        if prev_call is None:
            return Clarify("no_previous_turn", "Which question should I change? Please ask it again.") if led \
                else NotFollowup("no_previous_turn")
        win, rule, words = got
        try:
            _check_future(win, ref)
            if prev_call.tool not in T.TEMPLATES or prev_win is None:
                raise _Clarify("no_previous_window", f"The last question ({prev_call.tool}) had no dates to change.")
            args = _validated(prev_call.tool, _with_window(prev_call.tool, prev_call.args, win))
        except _Clarify as c:
            return Clarify(c.reason, c.text)
        expl = (f"Kept {prev_call.tool} ({_subject(prev_call.args)}) and changed the window from "
                f"{_window_label(prev_win)} to {_window_label(win)} ({words}).")
        return Resolved(tool=prev_call.tool, args=args, explanation=expl, rule=rule,
                        calls=(ToolCall(prev_call.tool, args),))

    try:
        ent = _entity(rest_u)
    except _Clarify as c:
        return Clarify(c.reason, c.text)
    if ent is not None:
        if prev_call is None:
            return Clarify("no_previous_turn", "Which dates should I use?") if led else NotFollowup("no_previous_turn")
        kind, ids = ent
        (eid,) = ids
        slot = "signal" if kind == "signal" else "event_type"
        required = T.REQUIRED.get(prev_call.tool, ())
        if slot not in required:
            noun = "a signal" if slot == "signal" else "an event"
            return Clarify("slot_not_applicable",
                           f"{prev_call.tool} does not take {noun}. Which question do you want?")
        args = dict(prev_call.args)
        old = args.get(slot)
        args[slot] = eid
        try:
            args = _validated(prev_call.tool, args)
        except _Clarify as c:
            return Clarify(c.reason, c.text)
        rule = "signal_swap" if slot == "signal" else "event_swap"
        expl = f"Kept {prev_call.tool} and the window from the previous turn; changed {slot} from {old} to {eid}."
        return Resolved(tool=prev_call.tool, args=args, explanation=expl, rule=rule,
                        calls=(ToolCall(prev_call.tool, args),))

    if led and _WINDOW_WORD_RE.search(rest_u) and _has_entity_word(rest_u):
        return Clarify("combined_change",
                       "Do you want the dates changed or the signal changed? I can do one at a time.")
    return NotFollowup("no_followup_pattern")


def _has_entity_word(text: str) -> bool:
    for table in _ENTITIES.values():
        for phrase in table:
            if re.search(rf"\b{re.escape(phrase)}\b", text):
                return True
    return False


__all__ = [
    "PreviousCall", "ToolCall", "Resolved", "Clarify", "NotFollowup", "FollowupResult",
    "resolve_followup", "WEEKDAYS",
]
