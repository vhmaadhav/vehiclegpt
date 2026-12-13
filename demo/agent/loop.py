"""Model-first orchestrator (LLM_CONTRACT.md s.1 and s.2).

One question:
  1. the rule prefetch starts in a thread at once (the evidence card is ready early);
  2. normalise the question (dates, numbers, units, Hinglish); refuse with a question when a date or
     unit token cannot be read; never default a window silently;
  3. the model writes one grammar-constrained CALL; it is validated against the catalogue and
     tools.validate_args; one retry on invalid output;
  4. the tool runs; FACTS are rendered deterministically (converted when units were requested);
  5. the model streams the ANSWER; the verifier checks it against FACTS;
  6. on any failure the rules template answers instead, and the reason is logged.

Dialogue state: the last resolved turn per session. A follow-up with no dates inherits the previous
window (and the previous tool and signal, which the model sees in <prev/>). The window is always
stated in the answer, so an inherited window is visible.

The model and the tools are injected, so the loop is testable without a llama-server.
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import json
import logging
import os
import re
import time
from contextlib import closing
from dataclasses import dataclass, field
from typing import Callable, Protocol

from demo import catalogue as cat
from demo import render as render_mod
from demo import tools as T
from demo.store import Reader

from . import clarify as clarify_mod
from . import fast_router as fr
from . import facts as facts_mod
from . import fast_call as fast_mod
from . import grammar as grammar_mod
from . import normalise as norm
from . import outcome as oc
from . import prompt as prompt_mod
from . import verify as verify_mod

log = logging.getLogger("vgpt.agent")


class ToolRunner(Protocol):
    """Runs one tool on a store and says what the store covers (``outcome.precheck`` checks it)."""
    def __call__(self, tool: str, args: dict) -> dict: ...
    def coverage(self) -> tuple[str, oc.DaySpan | None]: ...  # the vehicle's label and logged days

MAX_CALL_ATTEMPTS = 2          # one retry after an invalid CALL
CALL_TOKENS = int(os.environ.get("VGPT_CALL_TOKENS", "56"))
ANSWER_TOKENS = int(os.environ.get("VGPT_ANSWER_TOKENS", "72"))
FOLLOWUP_CUES = re.compile(r"\b(it|that|same|those|this|and|also|what about|how about|then|instead)\b", re.I)
DATE_NEEDED_MESSAGE = "Which dates should I use? For example 2026-10-08 to 2026-10-10."


class CallError(ValueError):
    """The model's reply is not a valid CALL."""


def call_guard_on(default: str = "on") -> bool:
    """The CALL guard (LLM_CONTRACT.md s.1, hybrid safety net). VGPT_CALL_GUARD=off measures the model alone.
    On by default until the fine-tuned model lands; the shipped 4-layer stack passes default "off" (the
    certified stack has no rules override). Read on every question so a run can switch it."""
    return os.environ.get("VGPT_CALL_GUARD", default).strip().lower() != "off"


@dataclass
class Turn:
    question: str            # the normalised question as the model saw it
    tool: str
    args: dict
    start_day: str | None
    end_day: str | None


@dataclass
class Session:
    """Dialogue state: the last two resolved turns."""
    turns: list = field(default_factory=list)

    def prev_turns(self) -> list[dict]:
        return [{"q": t.question, "tool": t.tool, "args": t.args} for t in self.turns[-2:]]

    def last(self) -> Turn | None:
        return self.turns[-1] if self.turns else None

    def record(self, turn: Turn) -> None:
        self.turns = (self.turns + [turn])[-2:]


@dataclass
class Result:
    path: str                          # "model" | "rules_fallback" | "refused"
    answer: str = ""
    reason: str = ""                   # why the model path was not used, when it was not
    call_text: str = ""
    tool: str = ""
    args: dict = field(default_factory=dict)
    facts: str = ""
    env: dict | None = None
    card: object = None
    normalised: str = ""
    changes: list = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    verdict: list = field(default_factory=list)
    model_raw: str = ""                # the model's reply as it came back (CALL text, or the reply when invalid)
    guard: dict = field(default_factory=dict)  # {"mode", "agree", "applied", "rule_call", "model_call"} or {}
    steps: list = field(default_factory=list)  # the path taken, in order (the Engineer view)
    candidates: list | None = None     # the tools the CALL grammar allowed; None = full catalogue
    margin: dict = field(default_factory=dict)   # Phase A2 logprob margin & confidence info
    clarify: dict | None = None                  # Phase A2/F15 ask-back clarification payload when triggered
    non_answer: oc.NonAnswer | None = None       # the CLARIFY or ABSTAIN given instead of a value
    layer: str = ""                              # "L3_fast_path" (router bypass), "L0_L2_llm" (the LLM ran), "" (rules only)
    router: dict | None = None                   # the L3 router's decision (RouterDecision.to_dict()), when consulted


def parse_call(raw: str) -> tuple[str, dict, str]:
    """Validate a CALL line. Returns (tool, clean args, canonical CALL text). Raises CallError."""
    text = (raw or "").strip()
    if not text.startswith("CALL "):
        raise CallError("reply does not start with CALL")
    try:
        obj = json.loads(text[5:])
    except json.JSONDecodeError as exc:
        raise CallError(f"json error: {exc.msg}") from exc
    if not isinstance(obj, dict) or set(obj) != {"tool", "args"}:
        raise CallError("CALL must have exactly the keys tool and args")
    tool = obj["tool"]
    if tool not in prompt_mod.acat.tool_names():
        raise CallError(f"unknown tool {tool!r}")
    try:
        clean = T.validate_args(tool, obj["args"])
    except T.ToolArgError as exc:
        raise CallError(str(exc)) from exc
    ordered = {"tool": tool, "args": {k: clean[k] for k in prompt_mod.acat.required_args(tool) if k in clean}}
    extra = {k: clean[k] for k in clean if k not in ordered["args"]}
    ordered["args"].update(extra)  # optional arguments keep the order they arrived in
    canonical = "CALL " + json.dumps(ordered, ensure_ascii=False)
    return tool, clean, canonical


def _days_of(args: dict) -> list[str]:
    return [args[k] for k in ("start_day", "end_day", "day") if k in args]


class AgentLoop:
    """``model`` needs ``call(messages, grammar, max_tokens) -> str`` and
    ``stream(messages, max_tokens) -> Iterable[str]``. ``run_tool(tool, args) -> envelope``.
    ``prefetch(text) -> card or None`` and ``fallback(original_question) -> Result`` are optional
    (the rules route). ``emit(kind, payload)`` receives SSE-style events."""

    def __init__(self, *, model, run_tool: ToolRunner,
                 reference_day: dt.date, now_iso: str,
                 prefetch: Callable[[str], object] | None = None,
                 fallback: Callable[[str], Result] | None = None,
                 emit: Callable[[str, object], None] | None = None,
                 session: Session | None = None,
                 hint: Callable[[str], str | None] | None = None,
                 constraint: str = "hint",
                 guard: Callable[[str], tuple[str, dict] | None] | None = None,
                 window: Callable[[str], list | None] | None = None,
                 candidates: Callable[[str], object | None] | None = None,
                 fast_call: bool = False, abstain_lines: bool = False,
                 fast_router=None):
        self.model = model
        self.run_tool = run_tool
        self.reference_day = reference_day
        self.now_iso = now_iso
        self.prefetch = prefetch
        self.fallback = fallback
        self.emit = emit or (lambda kind, payload: None)
        self.session = session or Session()
        self.hint = hint                  # the rules route's tool for this question, or None
        self.constraint = constraint      # "hint": the CALL grammar allows only the hinted tool; "free": all tools
        self.guard = guard                # the rules route's high-confidence (tool, args), or None
        self.window = window              # the rules route's window (ISO start, end) when no date is in the question
        self.candidates = candidates      # CALL candidate narrowing (candidates.select) or None: full catalogue
        self.fast_call = fast_call        # True: ~210-tok single-turn GBNF CALL + instant verified template answer
        self.abstain_lines = abstain_lines  # True: the fast CALL may be one of the six v4 ABSTAIN/CLARIFY lines
        self.fast_router = fast_router      # L3: fr.FastRouter (calibrated CPU bypass) or None, fast path only
        self._pool = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="vgpt-prefetch")
        self._ctx = {"model_raw": "", "guard": {}, "steps": []}  # per-question record, filled by ask()

    def close(self) -> None:
        self._pool.shutdown(wait=False)

    # ----- helpers -----------------------------------------------------------------
    def _non_answer(self, n: oc.NonAnswer, norm_q: norm.Normalised, card, t0: float, timings: dict, tool: str = "",
                    args: dict | None = None, env: dict | None = None, call_text: str = "", reason: str = "") -> Result:
        """CLARIFY or ABSTAIN with a deterministic sentence. No tool number is shown on this path."""
        typed = (("NO_ROWS" if n.why == "no_rows" else "SCOPE_MISMATCH") if isinstance(n, oc.Abstain)
                 else {"dates": "OUT_OF_RANGE", "unit": "UNSUPPORTED_UNIT"}.get(n.ask, "model_clarify"))
        self._step(f"typed status {typed}: {n.kind} instead of an answer (no value given)")
        timings["ttft_ms"] = timings["total_ms"] = _ms(t0)
        payload = {"kind": n.kind, "typed_status": typed, "message": n.text, "reason": reason}
        self.emit("clarify" if n.kind == "clarify" else "refused", payload)
        self.emit("final", {"answer": n.text, "path": n.kind})
        return Result(path=n.kind, answer=n.text, reason=typed, call_text=call_text, tool=tool, args=dict(args or {}),
                      env=env, card=card, normalised=norm_q.text, changes=norm_q.changes, timings=timings,
                      non_answer=n, clarify=payload if n.kind == "clarify" else None)

    def _refuse(self, question: str, reason: str, normalised: str = "", card=None, t0=0.0, changes=()) -> Result:
        self.emit("refused", {"reason": reason})
        return Result(path="refused", answer=reason, reason=reason, normalised=normalised, card=card,
                      changes=list(changes), timings={"total_ms": _ms(t0)},
                      non_answer=oc.Clarify("unit" if norm.UNSUPPORTED_UNIT_RE.search(normalised) else "dates", reason))

    def _fallback(self, question: str, reason: str, card, normalised: str, changes, t0,
                  call_text: str = "") -> Result:
        log.warning("model path not used: %s", reason)
        self._step(f"fallback: the rules route answers instead ({reason})")
        self.emit("fallback", {"reason": reason})
        if self.fallback is None:
            return Result(path="refused", answer=DATE_NEEDED_MESSAGE, reason=reason, card=card,
                          normalised=normalised, changes=list(changes), timings={"total_ms": _ms(t0)},
                          call_text=call_text)
        res = self.fallback(question)
        res.reason = reason
        res.call_text = call_text
        res.card = card
        res.normalised = normalised
        res.changes = list(changes)
        res.timings = {**self._ctx.get("timings", {}), **res.timings, "total_ms": _ms(t0)}
        return res

    def _guard(self, text: str, tool, args, call_text: str, reason: str):
        """The CALL guard. When the rules route is high-confidence and the model's CALL disagrees (or the
        model gave no valid CALL), the rule CALL is used and the disagreement is logged. Returns the
        (tool, args, call_text, reason) to continue with."""
        if self.guard is None or not call_guard_on("off" if self.abstain_lines else "on"):
            if self.guard is not None:
                self._step("guard off: the model CALL is used as it is")
            return tool, args, call_text, reason
        cand = self.guard(text)
        if cand is None:
            return tool, args, call_text, reason
        try:
            r_tool, r_args, r_text = parse_call("CALL " + json.dumps(
                {"tool": cand[0], "args": cand[1]}, ensure_ascii=False))
        except CallError:
            return tool, args, call_text, reason
        agree = tool is not None and tool == r_tool and all(args.get(k) == v for k, v in r_args.items())
        self._ctx["guard"] = {"mode": "on", "agree": agree, "applied": not agree,
                              "rule_call": r_text, "model_call": call_text}
        if agree:
            self._step("guard: the model CALL agrees with the rules route")
            return tool, args, call_text, reason
        self._step(f"guard: model CALL disagrees; the rules route's CALL is used ({r_text})")
        log.warning("call guard: model CALL %r disagrees with rule CALL %r; rule CALL used",
                    call_text or reason, r_text)
        return r_tool, r_args, r_text, reason

    # ----- one question -----------------------------------------------------------------
    def ask(self, question: str, *, input_mode: str = "text", asr_confidence: float | None = None,
            asr_parseable: bool | None = None) -> Result:
        """One question. ``input_mode="voice"`` with the transcript's ``asr_confidence`` (None when the ASR
        engine gave none) enables the ASR gate; typed input (the default) is never gated."""
        self._ctx = {"model_raw": "", "guard": {}, "steps": [], "candidates": None, "layer": "", "router": None,
                     "input_mode": input_mode or "text", "asr_confidence": asr_confidence,
                     "asr_parseable": asr_parseable}
        res = self._ask(question)
        res.model_raw = self._ctx["model_raw"]
        res.guard = self._ctx["guard"]
        res.steps = list(self._ctx["steps"])
        res.candidates = self._ctx.get("candidates")
        res.layer = self._ctx.get("layer") or ""
        res.router = self._ctx.get("router")
        return res

    def _step(self, text: str) -> None:
        """One line of the path actually taken, shown in the Engineer view."""
        self._ctx["steps"].append(text)

    def _ask(self, question: str) -> Result:
        t0 = time.perf_counter()
        asr_payload = clarify_mod.asr_gate_payload(
            question, input_mode=self._ctx.get("input_mode"), asr_confidence=self._ctx.get("asr_confidence"),
            asr_parseable=self._ctx.get("asr_parseable"))
        if asr_payload is not None:
            return self._asr_clarify_result(asr_payload, question, t0)
        fut = None
        if self.prefetch is not None:
            fut = self._pool.submit(self.prefetch, question)

        norm_q = norm.normalise(question, reference=self.reference_day)
        card = None
        if fut is not None:
            card = fut.result()
            self.emit("card", card)
            self._step("rules prefetch: evidence card (prefetch only, not the answer)")
        timings = {"card_ms": _ms(t0)}
        self._ctx["timings"] = timings  # kept for the fallback, so a fallen-back answer still reports its latency
        if (vin := oc.vin_check(question)) is not None:
            return self._non_answer(vin, norm_q, card, t0, timings, reason="scope")
        if norm_q.refusal:
            self._step("refused: unreadable date or unit in the question")
            return self._refuse(question, norm_q.refusal, norm_q.text, card, t0, norm_q.changes)

        inherited = False
        dates = list(norm_q.dates)
        last = self.session.last()
        if dates:
            self._step(f"window from the question: {' to '.join(dates)}")
        if not dates:
            hinted = self.window(norm_q.text) if self.window is not None else None
            if last is not None and last.start_day and FOLLOWUP_CUES.search(norm_q.text):
                dates = [last.start_day, last.end_day] if last.end_day else [last.start_day]
                inherited = True
                norm_q.changes.append(f"inherited window {dates} from the previous turn")
                self._step(f"window inherited from the previous turn: {' to '.join(dates)}")
            elif hinted:
                # No date in the question: the rules route's window (its span is stated in the answer).
                dates = [d for d in hinted if d]
                norm_q.changes.append(f"window {dates} from the rules route (no date in the question)")
                self._step(f"window from the rules route (no date in the question): {' to '.join(dates)}")
            elif self.fast_call and self.abstain_lines:
                self._step("no window in the question: the model may choose ABSTAIN or CLARIFY")
            else:
                self._step("refused: no window in the question and none the rules route can use")
                return self._refuse(question, DATE_NEEDED_MESSAGE, norm_q.text, card, t0, norm_q.changes)

        if self.fast_call:
            return self._ask_fast(question, norm_q, dates, inherited, last, card, t0, timings)

        messages = prompt_mod.build_messages(norm_q.text, self.session.prev_turns())
        hint_tool = self.hint(norm_q.text) if (self.hint is not None and self.constraint == "hint") else None
        grammar = grammar_mod.build_gbnf((hint_tool,)) if hint_tool else grammar_mod.build_gbnf()
        cand = self.candidates(norm_q.text) if self.candidates is not None else None
        if cand is not None:
            grammar = cand.grammar  # the same CALL format, over the candidate tools and signals only
            self._ctx["candidates"] = list(cand.tools)
            self._step(f"CALL candidates (router top-1 {cand.top_confidence:.2f}): {', '.join(cand.tools)}")
        else:
            self._step("CALL candidates: full catalogue (router not confident, or VGPT_CALL_TOPK=0)")
        call_text, tool, args, reason = "", None, None, ""
        t_call = time.perf_counter()
        self._ctx["layer"] = "L0_L2_llm"
        for _ in range(MAX_CALL_ATTEMPTS):
            raw = self.model.call(messages, grammar, CALL_TOKENS)
            self._ctx["model_raw"] = raw or ""
            try:
                tool, args, call_text = parse_call(raw)
                self._step(f"model CALL: {tool} (grammar {'hint' if hint_tool else 'free'})")
                break
            except CallError as exc:
                reason = f"invalid CALL: {exc}"
                self._step(f"model CALL invalid ({exc}); retrying" if _ < MAX_CALL_ATTEMPTS - 1 else
                           f"model CALL invalid ({exc})")
                log.info("CALL retry: %s", reason)
        timings["call_ms"] = _ms(t_call)
        self._ctx["model_raw"] = call_text if tool is not None else self._ctx["model_raw"]
        tool, args, call_text, reason = self._guard(norm_q.text, tool, args, call_text, reason)
        if tool is None:
            return self._fallback(question, reason, card, norm_q.text, norm_q.changes, t0)

        probs = getattr(self.model, "last_completion_probs", None) or []
        margin_info = clarify_mod.extract_margins(probs, self._ctx.get("model_raw", ""))
        self._ctx["margin"] = margin_info
        clarify_thr = fr.conformal_tau()
        asr_conf, asr_thr = clarify_mod.asr_gate_inputs(self._ctx.get("input_mode"), self._ctx.get("asr_confidence"))
        do_clarify, clarify_payload = clarify_mod.evaluate_gate(
            norm_q.text, tool, args, margin_info,
            margin_threshold=clarify_thr, asr_confidence=asr_conf, asr_threshold=asr_thr,
        )
        if do_clarify and clarify_payload is not None:
            return self._clarify_result(clarify_payload, norm_q, tool, args, call_text, margin_info, timings, t0)

        # the window must come from the question (or the inherited previous window), never a default
        used = set(_days_of(args))
        allowed = set(dates)
        if inherited and last is not None:
            allowed |= {d for d in (last.start_day, last.end_day) if d}
        if not used <= allowed:
            return self._fallback(question, f"CALL dates {sorted(used - allowed)} are not in the question",
                                  card, norm_q.text, norm_q.changes, t0, call_text=call_text)
        self.emit("call", {"call": call_text})
        self._step("tool run on the store")

        if (non := oc.precheck(args, *self.run_tool.coverage())) is not None:  # before any SQL
            return self._non_answer(non, norm_q, card, t0, timings, tool, args, None, call_text)
        t_tool = time.perf_counter()
        env = self.run_tool(tool, args)
        timings["tool_ms"] = _ms(t_tool)
        if (non := oc.from_envelope(env)) is not None:
            return self._non_answer(non, norm_q, card, t0, timings, tool, args, env, call_text)
        _, view = norm.convert_envelope(env, norm_q.units)
        facts_text = facts_mod.render(env, self.now_iso, unit_view=view)
        self.emit("facts", {"facts": facts_text})

        messages2 = messages + [prompt_mod.call_turn(call_text), prompt_mod.facts_turn(facts_text)]
        t_ans = time.perf_counter()
        pieces: list[str] = []
        ttft = None
        for piece in self.model.stream(messages2, ANSWER_TOKENS):
            if ttft is None:
                ttft = _ms(t_ans)
            pieces.append(piece)
            self.emit("token", piece)
        answer = "".join(pieces).strip()
        timings["ttft_ms"] = ttft if ttft is not None else _ms(t_ans)
        timings["answer_ms"] = _ms(t_ans)

        has = facts_mod.has_data(env)
        # The window is stated by the system, not left to the model: append it when the model omitted it.
        # The window is the one the CALL asked for (the question's dates), not FACTS' requested span: the
        # tool's end is exclusive, so FACTS shows the day after the last day asked.
        s_day = args.get("start_day") or args.get("day")
        e_day = args.get("end_day") or args.get("day") or s_day
        if has and s_day and not any(d in answer for d in (s_day, e_day)):
            answer = f"{answer} (window {s_day} to {e_day})"
            timings["window_appended"] = True
        verdict = verify_mod.verify_answer(answer, facts_text, has_data=has, units=norm_q.units)
        if not verdict.passed:
            self._step("model ANSWER streamed; verifier FAILED (" + "; ".join(verdict.reasons) +
                       "): the rules template answer is shown instead")
            return self._fallback(question, "verifier: " + "; ".join(verdict.reasons),
                                  card, norm_q.text, norm_q.changes, t0, call_text=call_text)
        self._step(f"model ANSWER streamed ({len(pieces)} pieces); verifier passed")

        self.session.record(Turn(norm_q.text, tool, args, args.get("start_day") or args.get("day"),
                                 args.get("end_day") or args.get("day")))
        timings["total_ms"] = _ms(t0)
        res = Result(path="model", answer=answer, call_text=call_text, tool=tool, args=args,
                     facts=facts_text, env=env, card=card, normalised=norm_q.text,
                     changes=norm_q.changes, timings=timings, verdict=[],
                     margin=margin_info, clarify=None)
        self.emit("final", {"answer": answer, "path": "model"})
        return res

    def _asr_clarify_result(self, payload: dict, question: str, t0: float) -> Result:
        """The ASR gate fired: the transcript is asked back. No router, no LLM, no tool run."""
        timings = {"ttft_ms": _ms(t0), "total_ms": _ms(t0)}
        self._step(f"ASR gate: confidence {payload['asr_confidence']} < threshold {payload['asr_threshold']}; "
                   "asked to repeat (the L3 router and the LLM are not called)")
        self.emit("clarify", payload)
        self.emit("final", {"answer": payload["message"], "path": "clarify", "clarify": payload})
        return Result(path="clarify", answer=payload["message"], normalised=question, timings=timings,
                      reason=clarify_mod.ASR_GATE_REASON, clarify=payload, steps=list(self._ctx.get("steps") or []))

    def _clarify_result(self, payload: dict, norm_q: norm.Normalised, tool: str | None, args: dict | None,
                        call_text: str, margin_info: dict, timings: dict, t0: float) -> Result:
        """A clarify gate fired: the question is asked back instead of answered (no tool run)."""
        timings["ttft_ms"] = _ms(t0)
        timings["total_ms"] = _ms(t0)
        msg = payload["message"]
        self._step(f"clarify gate triggered ({payload['reason']}, min_margin={margin_info.get('min_margin')})")
        self.emit("clarify", payload)
        self.emit("final", {"answer": msg, "path": "clarify", "clarify": payload})
        return Result(
            path="clarify", answer=msg, call_text=call_text, tool=tool or "", args=dict(args or {}),
            normalised=norm_q.text, changes=norm_q.changes, timings=timings,
            verdict=[], model_raw=self._ctx.get("model_raw", ""),
            guard=self._ctx.get("guard") or {}, steps=list(self._ctx.get("steps") or []),
            margin=margin_info, clarify=payload,
        )

    def _call_fast_model(self, messages, grammar: str, allowed, stack: bool) -> str:
        """One CALL from the model. The shipped stack asks for top-2 logprobs (the L1 margin)."""
        if hasattr(self.model, "call_fast"):
            if stack:
                return self.model.call_fast(messages, grammar, fast_mod.FAST_CALL_MAX_TOKENS,
                                            allowed=allowed, abstain=True, n_probs=2)
            return self.model.call_fast(messages, grammar, fast_mod.FAST_CALL_MAX_TOKENS,
                                        allowed=allowed, abstain=False)
        return self.model.call(messages, grammar, fast_mod.FAST_CALL_MAX_TOKENS)

    def _fast_llm(self, question: str, norm_q, dates: list[str], inherited: bool, last, card, t0: float,
                  timings: dict, messages, coverage) -> Result | tuple:
        """L0 (the grammar CALL), L1 (margin gate) and L2 (typed preconditions) on the LLM's reply.

        Returns a finished ``Result`` for a non-answer, or ``(tool, args, call_text, margin_info)`` for a call
        that may run. With ``abstain_lines`` (the shipped path) the reply is checked the way the Pi 5
        certification checked it; without it, the legacy hint narrowing, one retry and margin gate apply."""

        stack = self.abstain_lines
        narrow = (not stack) or os.environ.get("VGPT_FAST_NARROW", "0").strip() == "1"
        hint_tool = self.hint(norm_q.text) if (narrow and self.hint is not None and self.constraint == "hint") else None
        cand = self.candidates(norm_q.text) if (narrow and self.candidates is not None) else None
        if hint_tool:
            allowed: tuple[str, ...] | None = (hint_tool,)
            self._step(f"fast CALL grammar: hinted ({hint_tool})")
        elif cand is not None:
            allowed = tuple(cand.tools)
            self._ctx["candidates"] = list(cand.tools)
            self._step(f"fast CALL candidates: {', '.join(cand.tools)}")
        else:
            allowed = None
            self._step("fast CALL grammar: full 12-tool catalogue"
                       + (" with the six ABSTAIN/CLARIFY lines (L0)" if stack else ""))
        grammar = fast_mod.build_fast_gbnf(allowed, abstain=stack)
        self._ctx["layer"] = "L0_L2_llm"

        t_call = time.perf_counter()
        if stack:
            raw = self._call_fast_model(messages, grammar, allowed, True)
            self._ctx["model_raw"] = raw or ""
            timings["call_ms"] = _ms(t_call)
            line = _first_line(raw)
            if line in oc.ABSTAIN_LINES:  # the model's own choice: final, the rules guard does not override it
                self._step(f"model choice: {line}")
                return self._non_answer(oc.from_line(line, coverage[1]), norm_q, card, t0, timings,
                                        call_text=line, reason=f"model_choice:{line.split()[1]}")
            # L1: a low top1-top2 margin on the emitted tokens turns the answer into a clarification
            probs = getattr(self.model, "last_completion_probs", None) or []
            margin_info = clarify_mod.extract_margins(probs, line)
            margin = fr.min_token_margin(probs)
            tau = fr.conformal_tau()
            margin_info = {**margin_info, "conformal_min_margin": margin, "conformal_tau": tau}
            self._ctx["margin"] = margin_info
            if tau > 0.0 and margin is not None and margin < tau:
                self._step(f"L1 conformal margin gate: min margin {margin} < tau {tau}; clarify instead of an answer")
                payload = {
                    "clarify": True, "reason": "low_margin_conformal", "message": LOW_MARGIN_MESSAGE,
                    "options": [], "margin": margin_info, "asr_confidence": None,
                }
                return self._clarify_result(payload, norm_q, None, None, line, margin_info, timings, t0)
            # L2: typed preconditions before any SQL (the same checks the certification applied)
            typed = fr.typed_precondition(question, line, coverage=coverage, dates=dates)
            if typed is not None:
                self._step(f"L2 typed precondition: {typed} instead of the answer")
                return self._non_answer(oc.from_line(typed, coverage[1]), norm_q, card, t0, timings,
                                        call_text=typed, reason=f"typed_precondition:{typed}")
            try:
                tool, args, call_text = fast_mod.parse_fast_call(line, dates, norm_q.text, True)
            except (ValueError, T.ToolArgError) as exc:  # unreachable after L2; fail closed
                self._step(f"fast CALL invalid after L2 ({exc}): abstain")
                return self._non_answer(oc.from_line("ABSTAIN unsupported_signal", coverage[1]), norm_q, card, t0,
                                        timings, call_text=line, reason="invalid_call")
            self._step(f"fast model CALL: {tool}")
            self._ctx["model_raw"] = call_text
            tool, args, call_text, reason = self._guard(norm_q.text, tool, args, call_text, "")
            if tool is None:
                return self._fallback(question, reason, card, norm_q.text, norm_q.changes, t0)
        else:
            call_text, tool, args, reason = "", None, None, ""
            for attempt in range(MAX_CALL_ATTEMPTS):
                raw = self._call_fast_model(messages, grammar, allowed, False)
                self._ctx["model_raw"] = raw or ""
                try:
                    tool, args, call_text = fast_mod.parse_fast_call(raw, dates, norm_q.text, False)
                    self._step(f"fast model CALL: {tool}")
                    break
                except (ValueError, T.ToolArgError) as exc:
                    reason = f"invalid fast CALL: {exc}"
                    self._step(f"fast CALL invalid ({exc})" + ("; retrying" if attempt < MAX_CALL_ATTEMPTS - 1 else ""))
            timings["call_ms"] = _ms(t_call)
            self._ctx["model_raw"] = call_text if tool is not None else self._ctx["model_raw"]
            if tool is None and not dates:  # no window and no usable call: the refusal above
                return self._refuse(question, DATE_NEEDED_MESSAGE, norm_q.text, card, t0, norm_q.changes)
            tool, args, call_text, reason = self._guard(norm_q.text, tool, args, call_text, reason)
            if tool is None:
                return self._fallback(question, reason, card, norm_q.text, norm_q.changes, t0)
            probs = getattr(self.model, "last_completion_probs", None) or []
            margin_info = clarify_mod.extract_margins(probs, self._ctx.get("model_raw", ""))
            self._ctx["margin"] = margin_info
            clarify_thr = fr.conformal_tau()
            asr_conf, asr_thr = clarify_mod.asr_gate_inputs(self._ctx.get("input_mode"), self._ctx.get("asr_confidence"))
            do_clarify, payload = clarify_mod.evaluate_gate(
                norm_q.text, tool, args, margin_info, margin_threshold=clarify_thr,
                asr_confidence=asr_conf, asr_threshold=asr_thr,
            )
            if do_clarify and payload is not None:
                return self._clarify_result(payload, norm_q, tool, args, call_text, margin_info, timings, t0)
            return tool, args, call_text, margin_info

        # stack path: the ASR gate only (the margin gate was L1 above; the voice gate ran before L3)
        asr_conf, asr_thr = clarify_mod.asr_gate_inputs(self._ctx.get("input_mode"), self._ctx.get("asr_confidence"))
        do_clarify, payload = clarify_mod.evaluate_gate(
            norm_q.text, tool, args, margin_info, margin_threshold=0.0,
            asr_confidence=asr_conf, asr_threshold=asr_thr,
        )
        if do_clarify and payload is not None:
            return self._clarify_result(payload, norm_q, tool, args, call_text, margin_info, timings, t0)
        return tool, args, call_text, margin_info

    def _ask_fast(self, question: str, norm_q, dates: list[str], inherited: bool, last, card, t0: float,
                  timings: dict) -> Result:
        """The fast single-turn path: L3 (the calibrated router, no LLM on a bypass), else L0-L2 on the model's
        CALL, then the tool run and the verified template answer (zero model prose)."""
        # The certified prompt is built from the question as asked (the router and the L2 checks read it the
        # same way); the arguments are parsed from the normalised text, as the certification did.
        prompt_text = question if self.abstain_lines else norm_q.text
        messages = fast_mod.build_fast_messages(prompt_text, self.session.prev_turns())
        coverage = self.run_tool.coverage()

        decision = None
        if self.fast_router is not None:
            decision = self.fast_router.decide(question)
            timings["router_ms"] = decision.latency_ms
            self._ctx["router"] = decision.to_dict()
        bypass = fr.l3_bypass(decision, question, coverage) if decision is not None else None
        margin_info: dict = {}
        if bypass is not None:
            tool, args, call_text = bypass
            self._ctx["layer"] = "L3_fast_path"
            self._ctx["model_raw"] = decision.pred_call or ""
            self._step(f"L3 fast-path router: bypass {decision.pred_call} (confidence {decision.confidence:.2f}, "
                       f"margin {decision.margin:.2f}); the LLM is not called")
        else:
            if decision is not None:
                self._step(f"L3 fast-path router: escalate to the model ({decision.escalate_reason or 'precheck failed'})")
            got = self._fast_llm(question, norm_q, dates, inherited, last, card, t0, timings, messages, coverage)
            if isinstance(got, Result):
                return got
            tool, args, call_text, margin_info = got

        self.emit("call", {"call": call_text})
        if (non := oc.precheck(args, *coverage)) is not None:  # before any SQL
            return self._non_answer(non, norm_q, card, t0, timings, tool, args, None, call_text)
        t_tool = time.perf_counter()
        env = self.run_tool(tool, args)
        timings["tool_ms"] = _ms(t_tool)
        if (non := oc.from_envelope(env)) is not None:
            return self._non_answer(non, norm_q, card, t0, timings, tool, args, env, call_text)
        if tool == "pre_event_replay" and isinstance(env, dict):
            _, clamp_info = fast_mod.pre_event_window_info(norm_q.text)
            if clamp_info is not None:
                env["window_clamped"] = clamp_info
                notes = list(env.get("notes") or [])
                if "window_min" in clamp_info:
                    notes.append(f"Window capped at {clamp_info['window_min']} minutes ({clamp_info['max_s']} s maximum window).")
                else:
                    notes.append(f"Window raised to {clamp_info['applied_s']} s minimum window.")
                env["notes"] = notes
        env_disp, view = norm.convert_envelope(env, norm_q.units)
        facts_text = facts_mod.render(env, self.now_iso, unit_view=view)
        self.emit("facts", {"facts": facts_text})

        t_ren = time.perf_counter()
        rendered = render_mod.render(env_disp, {"kind": "model", "tool": tool, "fast_call": True})
        answer = rendered["spoken"]
        self.emit("token", answer)
        timings["ttft_ms"] = _ms(t0)
        timings["answer_ms"] = _ms(t_ren)
        timings["total_ms"] = _ms(t0)
        self._step("verified template answer emitted immediately (0 model prose hallucination risk)")

        self.session.record(Turn(norm_q.text, tool, args, args.get("start_day") or args.get("day"),
                                 args.get("end_day") or args.get("day")))
        res = Result(path="model", answer=answer, call_text=call_text, tool=tool, args=args,
                     facts=facts_text, env=env, card=card, normalised=norm_q.text,
                     changes=norm_q.changes, timings=timings, verdict=[],
                     margin=margin_info, clarify=None)
        self.emit("final", {"answer": answer, "path": "model"})
        return res


LOW_MARGIN_MESSAGE = ("I am not confident which question you mean. "
                      "Could you rephrase it with the signal or event and the dates?")


def _first_line(text: str) -> str:
    return (text or "").strip().splitlines()[0].strip() if (text or "").strip() else ""


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


def default_run_tool(db_path: str, vehicle_key: str = "synthetic", max_rows: int = 200_000,
                     max_ms: int = 500) -> StoreRunner:
    """Tool runner on the demo store (read-only)."""
    return StoreRunner(db_path, vehicle_key, max_rows, max_ms)


@dataclass
class StoreRunner:
    """The demo store (read-only) as a ``ToolRunner``. Each call opens and closes its own reader."""
    db_path: str
    vehicle_key: str = "synthetic"
    max_rows: int = 200_000
    max_ms: int = 500

    def __call__(self, tool: str, args: dict) -> dict:
        with closing(Reader(self.db_path, max_rows=self.max_rows, max_ms=self.max_ms)) as reader:
            return T.run(reader, tool, args, self.vehicle_key)

    def coverage(self) -> tuple[str, oc.DaySpan | None]:
        with closing(Reader(self.db_path, max_rows=self.max_rows, max_ms=self.max_ms)) as reader:
            v = T.Vehicle(reader, self.vehicle_key)
        days = [cat.ts_to_dt(t).date() for s in v.sources for t in (s["logged_from"], s["logged_to"] - 1)]
        return v.label, (min(days), max(days)) if days else None  # logged_to is exclusive


def default_now_iso(vehicle_key: str = "synthetic") -> str:
    ts = cat.DEFAULT_REFERENCE_TS.get(vehicle_key) if isinstance(cat.DEFAULT_REFERENCE_TS, dict) else None
    if ts is None:
        return "2026-10-21T12:00"
    return cat.fmt_ts(ts)
