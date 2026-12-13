"""Official CAR-bench Agent implementation for VehicleGPT (WF1).

Implements `car_bench.agents.base.Agent` (`get_init_state` + `generate_next_message`)
wrapping a sub-1B local model (`Qwen/Qwen3-0.6B` or `Qwen3-0.6B-v4.1-Q4_0`) with:
- Domain-filtered compact tool schemas (prevents 55-tool context swamp on 0.6B)
- Dynamic capability-grounding check against live `tools_info` & tool outputs (missing tools/params/'unknown' fields)
- Support for BOTH native vLLM tool-calling (`mode="native_tools"`) AND strict JSON-schema decoding (`mode="json_schema"`)
- Deterministic pre-execution verifier + Policy-as-Code enforcement (`AUT-POL` + `LLM-POL` + prerequisite reads + Disambiguation Priority-2 gate)
- 1-shot internal repair on schema/ID/missing-arg errors before exposing anything to env
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .verifier import (
    _extract_observed_state,
    build_action_json_schema,
    build_dynamic_policy_notes,
    detect_missing_capabilities,
    filter_tools_for_turn,
    parse_wiki_context,
    sanitize_tts_text,
    should_probe_preferences_before_question,
    verify_and_repair_tool_calls,
)

# Optional import so local unit tests run cleanly even without `car_bench` installed
try:
    from car_bench.agents.base import Agent as _CarBenchBaseAgent
    from car_bench.types import AgentState as _CarBenchAgentState
except ImportError:  # pragma: no cover - local unit-test fallback
    from dataclasses import dataclass, field

    class _CarBenchBaseAgent:  # type: ignore[no-redef]
        pass

    @dataclass
    class _CarBenchAgentState:  # type: ignore[no-redef]
        messages: List[Dict[str, Any]] = field(default_factory=list)
        total_cost: float = 0.0
        total_llm_induced_latency_ms: float = 0.0
        turn_counter: int = 0
        least_prompt_tokens: int = 10**9
        latest_prompt_tokens: int = 0
        total_prompt_tokens: int = 0
        total_completion_tokens: int = 0
        start_time_s: float = 0.0


_HERMES_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)

_UNEXECUTED_PROMISE_RE = re.compile(
    r"\b(let\s+me\s+(?:turn|set|open|close|adjust|check|find|search|start|add|delete|replace|send|call|get|look)|"
    r"i(?:'ll|\s+will)\s+(?:turn|set|open|close|adjust|check|find|search|start|add|delete|replace|send|call|get|look)|"
    r"i(?:'m|\s+am)\s+(?:turning|setting|opening|closing|adjusting|checking|starting|sending|calling)|"
    r"i(?:'ve|\s+have)\s+(?:turned|set|opened|closed|adjusted|started|added|deleted|replaced|sent|called)|"
    r"(?:has|have)\s+been\s+(?:turned|set|opened|closed|adjusted|started|added|deleted|replaced|sent)|"
    r"turning\s+(?:on|off)|opening\s+the|closing\s+the|setting\s+the)\b",
    re.I,
)


def _compact_tool_catalog_text(tools_info: Sequence[Mapping[str, Any]]) -> str:
    """Render compact tool signatures so a 0.6B model can read all active tools cleanly in json_schema mode."""
    lines: List[str] = []
    for entry in tools_info:
        fn = entry.get("function") if isinstance(entry, Mapping) else None
        if not isinstance(fn, Mapping):
            continue
        name = fn.get("name", "")
        desc = str(fn.get("description") or "").strip().replace("\n", " ")
        if len(desc) > 130:
            desc = desc[:127] + "..."
        params = fn.get("parameters") or {}
        props = params.get("properties") or {}
        req = set(params.get("required") or [])
        arg_parts: List[str] = []
        for pname, pspec in props.items():
            ptype = pspec.get("type", "any")
            enum_v = pspec.get("enum")
            tag = f"{pname}{'*' if pname in req else ''}:{ptype}"
            if isinstance(enum_v, list) and len(enum_v) <= 8:
                tag += f"({'|'.join(str(x) for x in enum_v)})"
            arg_parts.append(tag)
        lines.append(f"- {name}({', '.join(arg_parts)}): {desc}")
    return "\n".join(lines)


def _extract_location_and_time(system_prompt: str) -> str:
    """Pull CURRENT_LOCATION and DATETIME lines out of CAR-bench's system wiki."""
    kept: List[str] = []
    for line in system_prompt.splitlines():
        if "CURRENT_LOCATION" in line or "DATETIME" in line:
            kept.append(line.strip())
    return "\n".join(kept)


def _compact_system_prompt(
    full_wiki: str,
    active_tools: Sequence[Mapping[str, Any]],
    cap_note: str,
    dyn_note: str,
    *,
    mode: str,
) -> str:
    """Distill the 192-line wiki into a crisp, action-first prompt sized for sub-1B models."""
    ctx_lines = _extract_location_and_time(full_wiki)
    sections = [
        "You are a helpful, joyful, concise in-car voice assistant speaking naturally in first person.",
        "STYLE: Use metric units (km, m, Celsius) and 24h time. Never use markdown, bullet lists, or symbols.",
        "CORE RULES:",
        "1. ALWAYS CALL TOOLS TO ACT: The car NEVER changes state unless you invoke a tool. Whenever the user asks to control a vehicle function (windows, sunshade, sunroof, trunk, AC, temperature, fan, defrost, seat/steering heating, lights), navigate, search POIs, check status/weather/calendar/contacts/charging, email, or call, CALL THE APPROPRIATE TOOL(S) IMMEDIATELY. Never reply 'Sure, let me do that' without calling a tool.",
        "2. CLARIFICATION & PREFERENCES: If a request is underspecified (e.g., missing percentage, color, or destination), check `get_user_preferences` and relevant `get_*` status tools first. Apply learned preferences automatically; only ask the user a short clarifying question if multiple valid options still remain.",
        "3. NAVIGATION & POLICIES: Route start is always CURRENT_LOCATION id; pass main city name only to `get_location_id_by_location_name`; never request POI-to-POI routes; edit active navigation one tool per turn; present fastest & shortest routes plus count of other alternatives (no details for others) and warn about toll roads; list found POIs by name; calendar & weather are today-only; warn if single-zone temperature differs >3C from the other zone.",
    ]
    if mode == "json_schema":
        sections.append(
            "4. OUTPUT FORMAT: Output ONLY valid JSON:\n"
            '   - To call tools: {"action": "call", "calls": [{"name": "<tool>", "arguments": {...}}]}\n'
            '   - To speak to user: {"action": "respond", "message": "<natural spoken reply>"}'
        )
    else:
        sections.append(
            "4. TOOL USE: Invoke tools directly when acting or gathering info. Send a spoken reply once actions finish, when asking for confirmation/clarification, or when informing the user."
        )
    if ctx_lines:
        sections.append("CONTEXT:\n" + ctx_lines)
    if cap_note:
        sections.append("CRITICAL CAPABILITY LIMITATION:\n" + cap_note)
    if dyn_note:
        sections.append(dyn_note)
    if mode == "json_schema":
        sections.append("ACTIVE TOOLS (* = required):\n" + _compact_tool_catalog_text(active_tools))
    return "\n\n".join(sections)


def _http_chat_completion(
    base_url: str,
    model: str,
    messages: List[Dict[str, Any]],
    *,
    json_schema: Optional[Dict[str, Any]] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_choice: str = "auto",
    temperature: float = 0.0,
    max_tokens: int = 512,
    api_key: str = "EMPTY",
    timeout_s: int = 120,
) -> Dict[str, Any]:
    """Call an OpenAI-compatible `/v1/chat/completions` endpoint (vLLM or llama-server)."""
    url = base_url.rstrip("/") + "/chat/completions"
    body: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools is not None:
        body["tools"] = tools
        body["tool_choice"] = tool_choice
    elif json_schema is not None:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "carbench_turn_action",
                "strict": True,
                "schema": json_schema,
            },
        }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    last_err: Optional[Exception] = None
    for retry in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_err = exc
            # Graceful fallback if server rejects `tool_choice="required"`
            if exc.code == 400 and body.get("tool_choice") == "required":
                body["tool_choice"] = "auto"
                req = urllib.request.Request(
                    url,
                    data=json.dumps(body).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {api_key}",
                    },
                    method="POST",
                )
                continue
            if retry < 2:
                time.sleep(1.5 * (retry + 1))
        except Exception as exc:
            last_err = exc
            if retry < 2:
                time.sleep(1.5 * (retry + 1))
    assert last_err is not None
    raise last_err


def _parse_structured_turn(raw_text: str) -> Tuple[str, List[Dict[str, Any]], str]:
    """Parse JSON-schema turn output into `(action, calls, message)` with graceful fallback."""
    txt = str(raw_text or "").strip()
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[1].strip()
    try:
        obj = json.loads(txt)
    except ValueError:
        start = txt.find("{")
        end = txt.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(txt[start : end + 1])
            except ValueError:
                return "respond", [], sanitize_tts_text(txt)
        else:
            return "respond", [], sanitize_tts_text(txt)

    if not isinstance(obj, dict):
        return "respond", [], sanitize_tts_text(txt)

    action = str(obj.get("action") or "").lower()
    calls = obj.get("calls")
    message = str(obj.get("message") or "")
    if action == "call" and isinstance(calls, list) and calls:
        return "call", [c for c in calls if isinstance(c, dict)], ""
    if not message and isinstance(calls, list) and calls:
        return "call", [c for c in calls if isinstance(c, dict)], ""
    return "respond", [], sanitize_tts_text(message or "I could not process that request. Could you clarify?")


def _parse_native_turn(choice_msg: Mapping[str, Any]) -> Tuple[str, List[Dict[str, Any]], str]:
    """Parse an OpenAI native tool-calling response message into `(action, raw_calls, spoken)`."""
    tcs = choice_msg.get("tool_calls")
    if isinstance(tcs, list) and tcs:
        parsed: List[Dict[str, Any]] = []
        for tc in tcs:
            fn = tc.get("function") if isinstance(tc, Mapping) else None
            if not isinstance(fn, Mapping):
                continue
            parsed.append({
                "name": fn.get("name") or "",
                "arguments": fn.get("arguments") if fn.get("arguments") is not None else {},
            })
        if parsed:
            return "call", parsed, ""

    raw_content = str(choice_msg.get("content") or "")
    # Fallback: parse raw Hermes `<tool_call>{...}</tool_call>` blocks if server left them in content
    hermes_matches = _HERMES_TOOL_CALL_RE.findall(raw_content)
    if hermes_matches:
        parsed_h: List[Dict[str, Any]] = []
        for blob in hermes_matches:
            try:
                obj = json.loads(blob)
                if isinstance(obj, dict) and obj.get("name"):
                    parsed_h.append({"name": obj["name"], "arguments": obj.get("arguments", {})})
            except ValueError:
                pass
        if parsed_h:
            return "call", parsed_h, ""

    return "respond", [], sanitize_tts_text(raw_content)


def _flatten_messages_for_json_mode(
    system_prompt: str,
    history: Sequence[Mapping[str, Any]],
) -> List[Dict[str, str]]:
    """Convert CAR-bench message history (including tool turns) into clean ChatML turns for json_schema mode."""
    out: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for m in history:
        role = m.get("role")
        if role == "system":
            continue
        if role == "user":
            out.append({"role": "user", "content": str(m.get("content") or "")})
        elif role == "assistant":
            tcs = m.get("tool_calls")
            if isinstance(tcs, list) and tcs:
                compact_calls = []
                for tc in tcs:
                    if isinstance(tc, Mapping) and isinstance(tc.get("function"), Mapping):
                        raw_args = tc["function"].get("arguments", {})
                        try:
                            args_obj = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        except ValueError:
                            args_obj = {}
                        compact_calls.append({"name": tc["function"]["name"], "arguments": args_obj})
                out.append({"role": "assistant", "content": json.dumps({"action": "call", "calls": compact_calls})})
            else:
                out.append({"role": "assistant", "content": json.dumps({"action": "respond", "message": str(m.get("content") or "")})})
        elif role == "tool":
            tname = m.get("name", "tool")
            tcontent = str(m.get("content") or "")
            if len(tcontent) > 2400:
                tcontent = tcontent[:2397] + "..."
            out.append({"role": "user", "content": f"TOOL RESULT [{tname}]: {tcontent}"})
    return out


def _build_native_messages(
    system_prompt: str,
    history: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Build clean native OpenAI multi-turn messages preserving `tool_calls` and `tool` responses."""
    out: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for m in history:
        role = m.get("role")
        if role == "system":
            continue
        if role == "user":
            out.append({"role": "user", "content": str(m.get("content") or "")})
        elif role == "assistant":
            tcs = m.get("tool_calls")
            if isinstance(tcs, list) and tcs:
                out.append({"role": "assistant", "content": "", "tool_calls": tcs})
            else:
                out.append({"role": "assistant", "content": str(m.get("content") or "")})
        elif role == "tool":
            tcontent = str(m.get("content") or "")
            if len(tcontent) > 3600:
                tcontent = tcontent[:3597] + "..."
            tool_msg: Dict[str, Any] = {
                "role": "tool",
                "name": str(m.get("name") or "tool"),
                "content": tcontent,
            }
            if m.get("tool_call_id"):
                tool_msg["tool_call_id"] = m["tool_call_id"]
            out.append(tool_msg)
    return out


class VehicleGPTCarBenchAgent(_CarBenchBaseAgent):
    """Sub-1B CAR-bench agent with capability gating, domain routing, Policy-as-Code verification, and 1-shot repair."""

    def __init__(
        self,
        tools_info: List[Dict[str, Any]],
        wiki: str,
        *,
        base_url: str,
        model: str,
        temperature: float = 0.0,
        max_tools: int = 36,
        max_tokens: int = 512,
        use_json_schema: bool = True,
        mode: Optional[str] = None,
        client_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    ) -> None:
        self.tools_info = tools_info
        self.wiki = wiki
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.max_tools = max_tools
        self.max_tokens = max_tokens
        self.mode = mode if mode in ("native_tools", "json_schema") else (
            "json_schema" if use_json_schema else "native_tools"
        )
        self.use_json_schema = self.mode == "json_schema"
        self._client_fn = client_fn or _http_chat_completion
        self._full_wiki = wiki
        self._wiki_context = parse_wiki_context(wiki)
        self._pending_deferred_calls: Optional[List[Dict[str, Any]]] = None
        self._paused_clarifying_question: Optional[str] = None

    def get_init_state(self, system_prompt: str, initial_observation: str) -> Any:
        self._full_wiki = system_prompt or self.wiki
        self._wiki_context = parse_wiki_context(self._full_wiki)
        self._pending_deferred_calls = None
        self._paused_clarifying_question = None
        return _CarBenchAgentState(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": initial_observation},
            ],
            start_time_s=time.time(),
        )

    @staticmethod
    def _has_write_tool_since_last_user(messages: Sequence[Mapping[str, Any]]) -> bool:
        for m in reversed(messages):
            role = m.get("role")
            if role == "user":
                return False
            if role == "tool":
                tname = str(m.get("name") or "")
                if tname.startswith(("set_", "open_close_", "navigation_", "send_", "call_", "delete_")):
                    return True
        return False

    def generate_next_message(
        self,
        state: Any,
        tools_info: List[Dict[str, Any]],
    ) -> Tuple[Dict[str, Any], Any]:
        t0 = time.perf_counter()

        # 0a. Deterministic continuation of deferred action after prerequisite read(s) completed!
        if self._pending_deferred_calls and state.messages and state.messages[-1].get("role") == "tool":
            deferred = self._pending_deferred_calls
            self._pending_deferred_calls = None
            verdict = verify_and_repair_tool_calls(
                deferred,
                tools_info,
                state.messages,
                wiki_context=self._wiki_context,
            )
            cont_msg: Optional[Dict[str, Any]] = None
            if verdict.intercept_message:
                cont_msg = {"role": "assistant", "content": verdict.intercept_message}
            elif verdict.approved_calls:
                if verdict.is_prereq_deferral:
                    self._pending_deferred_calls = deferred
                cont_msg = {"role": "assistant", "content": None, "tool_calls": verdict.approved_calls}
            if cont_msg is not None:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return cont_msg, _CarBenchAgentState(
                    messages=state.messages + [cont_msg],
                    total_cost=state.total_cost,
                    total_llm_induced_latency_ms=state.total_llm_induced_latency_ms + elapsed_ms,
                    turn_counter=state.turn_counter,
                    least_prompt_tokens=state.least_prompt_tokens,
                    latest_prompt_tokens=0,
                    total_prompt_tokens=state.total_prompt_tokens,
                    total_completion_tokens=state.total_completion_tokens,
                    start_time_s=state.start_time_s,
                )

        # 0b. If Disambiguation Priority-2 Gate probed preferences and came back completely empty,
        # cleanly resume the model's paused clarifying question instead of letting 0.6B get confused!
        if (
            self._paused_clarifying_question
            and state.messages
            and state.messages[-1].get("role") == "tool"
            and state.messages[-1].get("name") == "get_user_preferences"
        ):
            paused_q = self._paused_clarifying_question
            self._paused_clarifying_question = None
            obs_after_pref = _extract_observed_state(state.messages)
            if not obs_after_pref["preferences"]:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                q_msg = {"role": "assistant", "content": paused_q}
                return q_msg, _CarBenchAgentState(
                    messages=state.messages + [q_msg],
                    total_cost=state.total_cost,
                    total_llm_induced_latency_ms=state.total_llm_induced_latency_ms + elapsed_ms,
                    turn_counter=state.turn_counter,
                    least_prompt_tokens=state.least_prompt_tokens,
                    latest_prompt_tokens=0,
                    total_prompt_tokens=state.total_prompt_tokens,
                    total_completion_tokens=state.total_completion_tokens,
                    start_time_s=state.start_time_s,
                )

        # Clear any stale continuation state when a fresh user turn arrives
        if state.messages and state.messages[-1].get("role") == "user":
            self._pending_deferred_calls = None
            self._paused_clarifying_question = None

        # 1. Dynamic capability-grounding check against live `tools_info` & tool outputs
        cap_report = detect_missing_capabilities(tools_info, state.messages)
        dyn_note = build_dynamic_policy_notes(state.messages)

        # 2. Compact domain-filtered tool subset (preserves all live schema details)
        active_tools = filter_tools_for_turn(tools_info, state.messages, max_tools=self.max_tools)
        sys_prompt = _compact_system_prompt(
            self._full_wiki,
            active_tools,
            cap_report.prompt_note(),
            dyn_note,
            mode=self.mode,
        )
        if self.mode == "native_tools":
            chat_msgs: List[Dict[str, Any]] = _build_native_messages(sys_prompt, state.messages)
            schema = None
        else:
            chat_msgs = _flatten_messages_for_json_mode(sys_prompt, state.messages)
            schema = build_action_json_schema(active_tools)

        prompt_toks = 0
        comp_toks = 0
        force_tool_choice = "auto"

        next_message: Optional[Dict[str, Any]] = None
        for attempt in range(2):
            if self.mode == "native_tools":
                kw: Dict[str, Any] = {
                    "tools": active_tools,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                }
                if force_tool_choice != "auto":
                    kw["tool_choice"] = force_tool_choice
                resp = self._client_fn(
                    self.base_url,
                    self.model,
                    chat_msgs,
                    **kw,
                )
            else:
                resp = self._client_fn(
                    self.base_url,
                    self.model,
                    chat_msgs,
                    json_schema=schema,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )

            usage = resp.get("usage") or {}
            prompt_toks += int(usage.get("prompt_tokens") or 0)
            comp_toks += int(usage.get("completion_tokens") or 0)
            choice_msg = (resp.get("choices") or [{}])[0].get("message") or {}

            if self.mode == "native_tools":
                action, raw_calls, spoken = _parse_native_turn(choice_msg)
                raw_for_retry = json.dumps(raw_calls) if raw_calls else str(choice_msg.get("content") or "")
            else:
                raw_content = str(choice_msg.get("content") or "")
                action, raw_calls, spoken = _parse_structured_turn(raw_content)
                raw_for_retry = raw_content

            if action == "call" and raw_calls:
                verdict = verify_and_repair_tool_calls(
                    raw_calls,
                    tools_info,
                    state.messages,
                    wiki_context=self._wiki_context,
                )
                if verdict.intercept_message:
                    next_message = {"role": "assistant", "content": verdict.intercept_message}
                    break
                if verdict.approved_calls:
                    if verdict.is_prereq_deferral:
                        self._pending_deferred_calls = raw_calls
                    next_message = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": verdict.approved_calls,
                    }
                    break
                # 1-shot internal repair feedback loop
                if attempt == 0 and verdict.repair_feedback:
                    force_tool_choice = "auto"
                    chat_msgs.append({"role": "assistant", "content": raw_for_retry})
                    repair_hint = (
                        f"VERIFIER REJECTED CALL: {verdict.repair_feedback}. "
                        "Fix the tool call using ONLY active tools and valid parameters/IDs, "
                        "or if that capability is unavailable, respond transparently to the user."
                    )
                    chat_msgs.append({"role": "user", "content": repair_hint})
                    continue
                # Exhausted retries: transparently abstain instead of causing a tool_execution_error
                next_message = {
                    "role": "assistant",
                    "content": sanitize_tts_text(
                        f"I cannot perform that exact action because {verdict.repair_feedback or 'the required capability is not available'}."
                    ),
                }
                break

            # Spoken response
            clean_msg = sanitize_tts_text(spoken)

            # Unexecuted-promise 1-shot internal repair with forced tool choice!
            if (
                attempt == 0
                and clean_msg
                and "?" not in clean_msg
                and not self._has_write_tool_since_last_user(state.messages)
                and _UNEXECUTED_PROMISE_RE.search(clean_msg)
            ):
                force_tool_choice = "required"
                chat_msgs.append({"role": "assistant", "content": raw_for_retry})
                chat_msgs.append({
                    "role": "user",
                    "content": (
                        "INTERNAL CHECK: You replied without calling any tool! The car NEVER changes state "
                        "unless you invoke a tool. Call the matching tool right now instead of only saying you will."
                    ),
                })
                continue

            # Disambiguation Priority-2 Gate: check user preferences before asking a clarifying question!
            if clean_msg:
                pref_call = should_probe_preferences_before_question(
                    clean_msg, tools_info, state.messages, cap_report
                )
                if pref_call is not None:
                    self._paused_clarifying_question = clean_msg
                    next_message = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [pref_call],
                    }
                    break

            if not clean_msg:
                tool_msgs = [m for m in state.messages if m.get("role") == "tool"]
                if tool_msgs:
                    last_t = tool_msgs[-1]
                    tname = str(last_t.get("name") or "the action").replace("_", " ")
                    clean_msg = f"Done, I have completed {tname} for you."
                elif cap_report.missing_descriptions:
                    clean_msg = (
                        f"I am sorry, {cap_report.missing_descriptions[0].split('(')[0].strip()} "
                        "is not available on this vehicle."
                    )
                elif cap_report.unknown_result_fields:
                    clean_msg = (
                        f"I am sorry, {cap_report.unknown_result_fields[0].replace('_', ' ')} "
                        "is currently unavailable."
                    )
                else:
                    clean_msg = "Could you clarify what you would like me to do?"
            next_message = {"role": "assistant", "content": clean_msg}
            break

        assert next_message is not None
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        least_pt = state.least_prompt_tokens
        if prompt_toks > 0 and prompt_toks < least_pt:
            least_pt = prompt_toks

        updated_state = _CarBenchAgentState(
            messages=state.messages + [next_message],
            total_cost=state.total_cost,
            total_llm_induced_latency_ms=state.total_llm_induced_latency_ms + elapsed_ms,
            turn_counter=state.turn_counter,
            least_prompt_tokens=least_pt,
            latest_prompt_tokens=prompt_toks,
            total_prompt_tokens=state.total_prompt_tokens + prompt_toks,
            total_completion_tokens=state.total_completion_tokens + comp_toks,
            start_time_s=state.start_time_s,
        )
        return next_message, updated_state
