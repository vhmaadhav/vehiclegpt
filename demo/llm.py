"""Client for a local llama-server (llama.cpp) and the arm-F prompt for constrained output.

The prompt, the scaffold heads and the grammars are the benchmark's own (bench/run_eval.py
``arm_f_messages`` and bench/compact.py ``scaffold_f``), so the demo sends the same text as
arm F. The model fills only enum slots (signal, event type). Dates and minutes come from the
deterministic extractor in bench/compact.py. Each scaffold is a fixed text head in the assistant
turn, and a grammar that allows exactly one enum value (or one event/signal pair).
"""
from __future__ import annotations

import http.client
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import compact  # bench/compact.py
import prompt_channels  # prompt_channels.py (repo root): trusted system text, question as quoted data
import run_eval  # bench/run_eval.py
from vehicle_tools import EVENT_TYPES, SIGNALS  # bench/vehicle_tools.py

from . import catalogue as cat


class ModelError(RuntimeError):
    """The model answered, but the reply is not a valid enum slot."""


class LlamaClient:
    def __init__(self, base_url: str, timeout: float = 60.0, bos_text: str | None = None,
                 id_slot: int | None = 0, cache_prompt: bool = True):
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        self.bos_text = bos_text  # None keeps the template's <s>, as arm F does (see bench/run_eval.py)
        self.id_slot = id_slot
        self.cache_prompt = cache_prompt
        self._health = (0.0, False)
        self.last_timings: dict = {}
        self.last_completion_probs: list[dict] = []
        self._req_timings: list[dict] = []
        self._http_lock = threading.Lock()
        self._http_conn: http.client.HTTPConnection | None = None
        parsed = urllib.parse.urlsplit(self.base)
        self._http_host = parsed.hostname if parsed.scheme == "http" else None
        self._http_port = parsed.port or (80 if parsed.scheme == "http" else None)
        self._http_prefix = parsed.path.rstrip("/") if parsed.scheme == "http" else ""

    def reset_request_timings(self) -> None:
        self._req_timings = []
        self.last_timings = {}

    def record_timings(self, timings: dict | None) -> None:
        if isinstance(timings, dict) and timings:
            self.last_timings = dict(timings)
            self._req_timings.append(dict(timings))

    def request_timings_summary(self) -> dict:
        """Aggregate llama-server timings across all completions in one user request (CALL + ANSWER)."""
        if not self._req_timings:
            return dict(self.last_timings)
        prompt_n = sum(int(t.get("prompt_n") or 0) for t in self._req_timings)
        cache_n = sum(int(t.get("cache_n") or 0) for t in self._req_timings)
        pred_n = sum(int(t.get("predicted_n") or 0) for t in self._req_timings)
        prompt_ms = sum(float(t.get("prompt_ms") or 0.0) for t in self._req_timings)
        pred_ms = sum(float(t.get("predicted_ms") or 0.0) for t in self._req_timings)
        out = {
            "prompt_n": prompt_n,
            "cache_n": cache_n,
            "predicted_n": pred_n,
            "prompt_ms": round(prompt_ms, 2),
            "predicted_ms": round(pred_ms, 2),
            "completions": len(self._req_timings),
        }
        if prompt_ms > 0 and prompt_n > 0:
            out["prompt_per_second"] = round(prompt_n / (prompt_ms / 1000.0), 2)
        elif self.last_timings.get("prompt_per_second"):
            out["prompt_per_second"] = self.last_timings["prompt_per_second"]
        if pred_ms > 0 and pred_n > 0:
            out["predicted_per_second"] = round(pred_n / (pred_ms / 1000.0), 2)
        elif self.last_timings.get("predicted_per_second"):
            out["predicted_per_second"] = self.last_timings["predicted_per_second"]
        return out

    def healthy(self, ttl: float = 5.0) -> bool:
        """Cached /health check. Returns False when the server is down or still loading."""
        at, ok = self._health
        if time.monotonic() - at < ttl:
            return ok
        try:
            with urllib.request.urlopen(self.base + "/health", timeout=0.5) as resp:
                ok = resp.status == 200
        except (urllib.error.URLError, OSError):
            ok = False
        self._health = (time.monotonic(), ok)
        return ok

    def _post(self, path: str, body: dict) -> dict:
        data = json.dumps(body).encode("utf-8")
        if self._http_host and self._http_port:
            with self._http_lock:
                for attempt in range(2):
                    try:
                        if self._http_conn is None:
                            self._http_conn = http.client.HTTPConnection(
                                self._http_host, self._http_port, timeout=self.timeout
                            )
                        self._http_conn.request(
                            "POST",
                            self._http_prefix + path,
                            body=data,
                            headers={"Content-Type": "application/json", "Connection": "keep-alive"},
                        )
                        resp = self._http_conn.getresponse()
                        raw = resp.read()
                        if resp.status >= 400:
                            raise urllib.error.HTTPError(
                                self.base + path, resp.status, resp.reason, resp.headers, None
                            )
                        return json.loads(raw.decode("utf-8"))
                    except (http.client.HTTPException, OSError):
                        if self._http_conn is not None:
                            try:
                                self._http_conn.close()
                            except Exception:
                                pass
                            self._http_conn = None
                        if attempt == 1:
                            raise
        req = urllib.request.Request(
            self.base + path, data=data,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def complete_early_stop(self, prompt: str, grammar: str, n_predict: int,
                            valid_candidates: tuple[str, ...],
                            stop_strings: tuple[str, ...] | None = None) -> tuple[str, dict]:
        """Complete with llama-server native C++ stop-strings and deterministic suffix completion.

        Uses the persistent keep-alive HTTP connection so llama-server stops in C++ the instant
        the emitted prefix uniquely identifies one GBNF-valid fast_call string, while preserving
        exact server `timings` (`prompt_n`, `predicted_n`, `prompt_ms`, `predicted_ms`).
        """
        from demo.agent import fast_call as fast_mod

        if not valid_candidates:
            return self.complete(prompt, grammar, n_predict)

        stops = list(stop_strings) if stop_strings is not None else list(fast_mod.FAST_CALL_STOP_STRINGS)
        body = {
            "prompt": prompt, "n_predict": n_predict, "temperature": 0,
            "cache_prompt": bool(self.cache_prompt), "grammar": grammar, "stop": stops,
        }
        if self.id_slot is not None:
            body["id_slot"] = self.id_slot
        payload = self._post("/completion", body)
        raw_prefix = (payload.get("content") or "") + (payload.get("stopping_word") or "")
        tim = dict(payload.get("timings") or {})
        resolved = fast_mod.resolve_early_stop(raw_prefix, valid_candidates)
        if resolved is not None:
            out_text = resolved
            if payload.get("stopped_word") or resolved != raw_prefix:
                tim["early_stopped"] = True
        else:
            out_text = raw_prefix
        self.last_completion_probs = payload.get("completion_probabilities") or []
        self.record_timings(tim)
        return out_text, tim

    def apply_template(self, messages: list[dict]) -> str:
        """Chat template as a prompt string, with thinking off, exactly as bench arm C and F send it."""
        payload = self._post("/apply-template", {
            "messages": messages, "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False}})
        prompt = payload["prompt"]
        if self.bos_text and prompt.startswith(self.bos_text):
            prompt = prompt[len(self.bos_text):]  # /completion adds BOS for string prompts
        return prompt

    def warm(self) -> bool:
        """Prefill the static arm G prefix (system text) once, so the first question reuses it. False on failure."""
        try:
            prompt = self.apply_template(arm_g_messages("", "signal_daily_mean", []))
            self.complete(prompt, "", 1)
            return True
        except (OSError, KeyError, ValueError):
            return False

    def complete_cert(self, prompt: str, grammar: str, n_predict: int = 24, n_probs: int = 2) -> tuple[str, dict]:
        """The request of the Pi 5 4-layer certification (``bench.eval_v4_1_cert_pi5.LlamaClient.complete``):
        greedy (temperature 0, top_k 1), top-2 token logprobs for the L1 margin, and ChatML stop strings.
        Stores ``last_completion_probs`` like ``complete``."""
        body = {
            "prompt": prompt, "n_predict": int(n_predict), "temperature": 0.0, "top_k": 1,
            "cache_prompt": bool(self.cache_prompt), "n_probs": int(n_probs),
            "stop": ["<|im_end|>", "\n"], "grammar": grammar,
        }
        if self.id_slot is not None:
            body["id_slot"] = self.id_slot
        payload = self._post("/completion", body)
        tim = payload.get("timings") or {}
        self.last_completion_probs = payload.get("completion_probabilities") or []
        self.record_timings(tim)
        return payload.get("content") or "", tim

    def complete(self, prompt: str, grammar: str, n_predict: int, n_probs: int = 0) -> tuple[str, dict]:
        body = {
            "prompt": prompt, "n_predict": n_predict, "temperature": 0,
            "cache_prompt": bool(self.cache_prompt), "grammar": grammar,
        }
        if self.id_slot is not None:
            body["id_slot"] = self.id_slot
        if n_probs and int(n_probs) > 0:
            body["n_probs"] = int(n_probs)
        payload = self._post("/completion", body)
        tim = payload.get("timings") or {}
        self.last_completion_probs = payload.get("completion_probabilities") or []
        self.record_timings(tim)
        return payload.get("content") or "", tim


ENUM_VALUES = {"signal": SIGNALS, "event_type": EVENT_TYPES}


def arm_f_messages(question: str, family: str) -> list[dict]:
    """The bench's arm F instructions, in the trusted system channel; the question is quoted data.

    The scaffold heads, grammars and n_predict are the bench's. Only the question's container
    changes: it is a JSON string inside <question>, so no text in it can open or close a block.
    """
    trusted = run_eval.arm_f_messages(question, family)[0]["content"]
    return prompt_channels.build_messages(trusted, question=question)


def arm_f_arguments(client, messages: list[dict], family: str, slots: dict,
                    event_type: str | None = None) -> dict:
    """Arm F, as bench/run_eval.arm_scaffold_f: prefilled head, grammar-constrained enum value(s),
    fixed tail from the code-filled slots. Returns the tool's arguments.

    ``event_type`` is set when the keyword rule in pipeline.event_type_from_rule decided the event
    type. The event-type slot is then not asked of the model: find_events needs no model call, and
    signal_before_event asks for the signal alone, with the rule's event type in the prefilled head.
    With ``event_type=None`` the call is arm F, unchanged.

    Raises ModelError when a reply is outside the grammar or the catalogue.
    """
    if event_type is not None:
        return _rule_event_arguments(client, messages, family, slots, event_type)
    prompt = client.apply_template(messages)
    heads, grammars, tail = compact.scaffold_f(family, slots)
    pair = family == "signal_before_event"
    n_predict = 40 if pair else 24
    pattern = compact.F_PAIR_PATTERN if pair else r' "[^"]+"'
    text, body = prompt, ""
    for head, grammar in zip(heads, grammars):
        text += head
        body += head
        out, _timings = client.complete(text, grammar, n_predict)
        if not re.fullmatch(pattern, out):
            raise ModelError(f"bad scaffold value {out!r}")
        text += out
        body += out
    body += tail
    return _checked_arguments(body, family)


def _checked_arguments(body: str, family: str) -> dict:
    try:
        obj = json.loads(body)
    except json.JSONDecodeError as exc:
        raise ModelError(f"json error: {exc.msg}") from exc
    if obj.get("tool") != family:
        raise ModelError(f"tool {obj.get('tool')!r} is not {family!r}")
    args = obj["arguments"]
    for field, allowed in ENUM_VALUES.items():
        if field in args and args[field] not in allowed:
            raise ModelError(f"{field} {args[field]!r} is not in the catalogue")
    return args


# The rule-filled call. The head is the arm F head with the event type already written, so the
# model is asked only for the signal. The grammar for that value is the arm C/E signal grammar
# (compact.SIGNAL_Q_GRAMMAR). The tail is the arm F tail, unchanged.
RULE_EVENT_SIGNAL_PATTERN = r' "[^"]+"'


def _rule_event_arguments(client, messages: list[dict], family: str, slots: dict,
                          event_type: str) -> dict:
    if event_type not in EVENT_TYPES:
        raise ModelError(f"rule event_type {event_type!r} is not in the catalogue")
    if family == "find_events":
        # The event type was the only enum slot: no model call.
        return {"event_type": event_type, "start_day": slots["start_day"], "end_day": slots["end_day"]}
    if family != "signal_before_event":
        raise ModelError(f"no event-type slot in {family!r}")
    prompt = client.apply_template(messages)
    head = ('{"tool": "signal_before_event", "arguments": {"event_type": "%s", "signal":' % event_type)
    tail = f', "day": "{slots["day"]}", "minutes_before": {slots["minutes_before"]}' + "}}"
    out, _timings = client.complete(prompt + head, compact.SIGNAL_Q_GRAMMAR, 24)
    if not re.fullmatch(RULE_EVENT_SIGNAL_PATTERN, out):
        raise ModelError(f"bad scaffold value {out!r}")
    return _checked_arguments(head + out + tail, family)


# ---------- Arm G: VSS-grounded Semantic-Alias GBNF scaffold ----------------------------
ARM_G_SIGNAL_ALIAS = {
    "soc_pct": "battery_charge_level",
    "battery_temp_c": "battery_temperature",
    "energy_kwh_100km": "energy_consumption",
    "range_km": "driving_range",
    "speed_kmh": "vehicle_speed",
    "compressor_power_w": "compressor_power",
}
ARM_G_ALIAS_TO_SIGNAL = {v: k for k, v in ARM_G_SIGNAL_ALIAS.items()}
SIGNAL_UNIVERSE = tuple(SIGNALS)  # the signals arm G may choose from (the same set the retriever ranks)


def _checked_arm_g_arguments(body: str, family: str) -> dict:
    try:
        obj = json.loads(body)
    except json.JSONDecodeError as exc:
        raise ModelError(f"json error: {exc.msg}") from exc
    args = obj.get("arguments")
    if isinstance(args, dict) and isinstance(args.get("signal"), str):
        args["signal"] = ARM_G_ALIAS_TO_SIGNAL.get(args["signal"], args["signal"])
    return _checked_arguments(json.dumps(obj), family)


# Prompt layout for arm G. The bytes of the fixed text never change between requests, so llama-server
# reuses its KV cache up to the first variable byte. "fixed_first" (VGPT_PREFIX_ORDER=1, default on
# after the R2 latency work) moves the per-question candidate list and family line after all the fixed
# text. "legacy" keeps the original order, where the candidate list sat in the middle of the fixed
# text and every token after it was re-prefilled. The content is the same in both layouts.
ARM_G_TASK_FIXED = (
    "You are a vehicle information assistant. Translate the user's question into one tool call.\n"
    "Event types (use these exact names):\n"
    "- ADAS_DISENGAGE: the driver took back control from an ADAS feature\n"
    "- BATTERY_OVERHEAT_WARN: the battery pack overheating warning\n"
    'Reply with a single JSON object only: {"tool": "<name>", "arguments": {...}}.'
)


def _signal_lines(ids: list[str]) -> list[str]:
    lines = []
    for sid in ids:
        s = cat.SIGNAL_BY_ID[sid]
        alias = ARM_G_SIGNAL_ALIAS.get(sid, sid)
        lines.append(f"- {alias}: {s.label} ({s.unit}) [{s.vss_path}]")
    return lines


def arm_g_system(family: str, candidates: list[str], layout: str = "static_list") -> str:
    """The trusted system text for arm G.

    layout "static_list" (default): the full signal list and event list sit in the system text, which
    is identical for every question, so llama-server reuses its KV cache for all of it. The family and
    the per-question candidates are not in the system text: candidates reach the model only through the
    grammar, and the family goes in front of the question (see arm_g_messages).
    layout "fixed_first": fixed text first, then the family and candidate list (the candidates vary).
    layout "legacy": the original order, with the candidate list in the middle of the fixed text.
    """
    if layout == "static_list":
        return (ARM_G_TASK_FIXED + "\nSignals (use these exact names):\n"
                + "\n".join(_signal_lines(list(SIGNAL_UNIVERSE))))
    sig_lines = _signal_lines(candidates)
    variable = (f"The question is about: {family}.\n"
                "Candidate signals (use these exact names):\n" + "\n".join(sig_lines))
    if layout == "legacy":
        return ("You are a vehicle information assistant. Translate the user's question into one tool call.\n"
                + variable + "\n" + ARM_G_TASK_FIXED.split("\n", 1)[1])
    return ARM_G_TASK_FIXED + "\n" + variable


def arm_g_n_predict() -> int:
    """Token cap for the arm G signal value. VGPT_ARM_G_NPREDICT, default 24 (the bench value)."""
    return int(os.environ.get("VGPT_ARM_G_NPREDICT", "24"))


def arm_g_messages(question: str, family: str, candidates: list[str], layout: str | None = None) -> list[dict]:
    """Arm G prompt: Arm F JSON instruction narrowed to top VSS candidates using semantic aliases."""
    if layout is None:
        layout = os.environ.get("VGPT_ARM_G_LAYOUT", "static_list")
    if layout == "static_list":
        # Family after the question: the bytes before the question are the static system text only.
        msgs = prompt_channels.build_messages(arm_g_system(family, candidates, layout), question=question)
        if os.environ.get("VGPT_FAMILY_LINE", "after") == "before":  # ablation switch only
            msgs[1]["content"] = f"The question is about: {family}.\n" + msgs[1]["content"]
            return msgs
        msgs[1]["content"] = msgs[1]["content"] + f"\nThe question is about: {family}."
        return msgs
    return prompt_channels.build_messages(arm_g_system(family, candidates, layout), question=question)


def arm_g_arguments(client, question: str, family: str, slots: dict, candidates: list[str],
                    event_type: str | None = None) -> dict:
    """Arm G: Arm F scaffold with semantic aliases and GBNF restricted to retrieved candidates."""
    cand_aliases = [ARM_G_SIGNAL_ALIAS.get(c, c) for c in candidates]
    cand_rule = compact._enum_rule(cand_aliases)
    sig_grammar = f'root ::= " \\"" ({cand_rule}) "\\""\n'
    messages = arm_g_messages(question, family, candidates)
    prompt = client.apply_template(messages)

    if family == "find_events":
        if event_type is not None:
            return {"event_type": event_type, "start_day": slots["start_day"], "end_day": slots["end_day"]}
        heads, grammars, tail = compact.scaffold_f(family, slots)
        out, _ = client.complete(prompt + heads[0], grammars[0], 24)
        if not re.fullmatch(r' "[^"]+"', out):
            raise ModelError(f"bad scaffold value {out!r}")
        return _checked_arm_g_arguments(heads[0] + out + tail, family)

    if family == "signal_before_event":
        if event_type is not None:
            head = ('{"tool": "signal_before_event", "arguments": {"event_type": "%s", "signal":' % event_type)
            tail = f', "day": "{slots["day"]}", "minutes_before": {slots["minutes_before"]}' + "}}"
            out, _ = client.complete(prompt + head, sig_grammar, 24)
            if not re.fullmatch(RULE_EVENT_SIGNAL_PATTERN, out):
                raise ModelError(f"bad scaffold value {out!r}")
            return _checked_arm_g_arguments(head + out + tail, family)
        head = '{"tool": "signal_before_event", "arguments": {"event_type":'
        pair_grammar = (
            f'root ::= " \\"" ({compact.EVENT_RULE}) "\\", \\"signal\\": \\"" ({cand_rule}) "\\""\n'
        )
        tail = f', "day": "{slots["day"]}", "minutes_before": {slots["minutes_before"]}' + "}}"
        out, _ = client.complete(prompt + head, pair_grammar, 40)
        if not re.fullmatch(compact.F_PAIR_PATTERN, out):
            raise ModelError(f"bad scaffold value {out!r}")
        return _checked_arm_g_arguments(head + out + tail, family)

    head = f'{{"tool": "{family}", "arguments": {{"signal":'
    tail = f', "start_day": "{slots["start_day"]}", "end_day": "{slots["end_day"]}"}}}}'
    out, _ = client.complete(prompt + head, sig_grammar, arm_g_n_predict())
    if not re.fullmatch(r' "[^"]+"', out):
        raise ModelError(f"bad scaffold value {out!r}")
    return _checked_arm_g_arguments(head + out + tail, family)
