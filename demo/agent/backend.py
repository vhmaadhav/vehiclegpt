"""llama-server backend for the model-first loop: a grammar-constrained CALL and a streamed ANSWER.

Uses the same llama-server endpoints as demo/llm.py (apply-template, completion with a GBNF grammar)
and adds server-sent token streaming on /completion. The chat messages are converted for the
template: the FACTS turn (role "tool") is sent as a user turn when the template has no tool role.
"""
from __future__ import annotations

import hashlib
import json
import os
import urllib.request

from demo import llm as llmlib

from . import chat_template


def slot_cache_filename(gguf_sha256: str, prompt_text: str) -> str:
    """Hash-keyed KV prefix cache filename bound to both GGUF SHA-256 and exact prompt text (Edge #2)."""
    g_tag = (gguf_sha256 or "unknown")[:12]
    p_tag = hashlib.sha256((prompt_text or "").encode("utf-8")).hexdigest()[:12]
    return f"vgpt_prefix_{g_tag}_{p_tag}.bin"


def _n_probs_default() -> int:
    """Top-2 token logprobs (what the L1 margin gate reads) while the gate is on; VGPT_N_PROBS overrides."""
    raw = os.environ.get("VGPT_N_PROBS")
    if raw not in (None, ""):
        return int(raw)
    from demo.agent import fast_router

    return 2 if fast_router.conformal_tau() > 0.0 else 0


def _chat(messages: list[dict], tool_role: bool) -> list[dict]:
    out = []
    for m in messages:
        if m["role"] == "tool" and not tool_role:
            out.append({"role": "user", "content": "Tool result:\n" + m["content"]})
        else:
            out.append(dict(m))
    return out


class LlamaAgentModel:
    _USER_SENTINEL = "__VGPT_TEMPLATE_USER_SENTINEL_7F3A__"

    def __init__(self, client: llmlib.LlamaClient, tool_role: bool = True, chat_family: str | None = None):
        """``chat_family="qwen3"`` builds the non-thinking Qwen3 prompt locally (``chat_template``): the same
        bytes the Pi 5 certification used, instead of llama-server's /apply-template."""
        self.client = client
        self.tool_role = tool_role
        self.chat_family = chat_family
        self._tpl_cache: dict[str, tuple[str, str]] = {}

    def _prompt(self, messages):
        chat = _chat(messages, self.tool_role)
        if self.chat_family == chat_template.QWEN3_FAMILY:
            return chat_template.qwen3_nothink_prompt(chat)
        if (
            len(chat) == 2
            and chat[0].get("role") == "system"
            and chat[1].get("role") == "user"
            and isinstance(chat[0].get("content"), str)
            and isinstance(chat[1].get("content"), str)
            and self._USER_SENTINEL not in chat[1]["content"]
        ):
            sys_txt = chat[0]["content"]
            cached = self._tpl_cache.get(sys_txt)
            if cached is not None:
                return cached[0] + chat[1]["content"] + cached[1]
            probe = self.client.apply_template([
                {"role": "system", "content": sys_txt},
                {"role": "user", "content": self._USER_SENTINEL},
            ])
            if isinstance(probe, str) and probe.count(self._USER_SENTINEL) == 1:
                pre, suf = probe.split(self._USER_SENTINEL, 1)
                self._tpl_cache[sys_txt] = (pre, suf)
                return pre + chat[1]["content"] + suf
        return self.client.apply_template(chat)

    def warm(self, messages=None, *, fast_call: bool = False) -> bool:
        """Prefill the static system prompt into slot 0's KV cache so the first question does not pay for it."""
        from demo.agent import fast_call as fast_mod
        from demo.agent import prompt as prompt_mod

        try:
            if messages is not None:
                msgs = messages
            elif fast_call:
                msgs = fast_mod.build_fast_messages("")
            else:
                msgs = prompt_mod.build_messages("")
            self.client.complete(self._prompt(msgs), "", 1)
            return True
        except Exception:  # a warm-up failure never stops the server from starting
            return False

    def save_slot(self, filename: str = "vgpt_prefix.bin", slot_id: int = 0) -> bool:
        """Persist slot KV cache to disk (requires llama-server --slot-save-path)."""
        try:
            self.client._post(f"/slots/{slot_id}?action=save", {"filename": filename})
            return True
        except Exception:
            return False

    def restore_slot(self, filename: str = "vgpt_prefix.bin", slot_id: int = 0) -> bool:
        """Restore slot KV cache from disk at boot (requires llama-server --slot-save-path)."""
        try:
            self.client._post(f"/slots/{slot_id}?action=restore", {"filename": filename})
            return True
        except Exception:
            return False

    def call(self, messages, grammar: str, max_tokens: int, n_probs: int | None = None) -> str:
        np_val = int(n_probs) if n_probs is not None else _n_probs_default()
        text, _timings = self.client.complete(self._prompt(messages), grammar, max_tokens, n_probs=np_val)
        return text

    def call_fast(self, messages, grammar: str, max_tokens: int,
                  allowed: tuple[str, ...] | None = None, n_probs: int | None = None, abstain: bool = False) -> str:
        """Fast-call entry point with optional client-side early stop (VGPT_FAST_EARLY_STOP=1)."""
        from demo.agent import fast_call as fast_mod

        np_val = int(n_probs) if n_probs is not None else _n_probs_default()
        if self.chat_family == chat_template.QWEN3_FAMILY and hasattr(self.client, "complete_cert"):
            # The certified request: greedy, top-2 logprobs for the L1 margin, ChatML stops (no early stop).
            text, _timings = self.client.complete_cert(
                self._prompt(messages), grammar, max_tokens, n_probs=max(2, np_val))
            return text
        early_on =os.environ.get("VGPT_FAST_EARLY_STOP", "1").strip().lower() not in ("0", "false", "off", "no")
        if early_on and np_val == 0 and hasattr(self.client, "complete_early_stop"):
            cands = fast_mod.valid_fast_calls(allowed, abstain)
            stops = fast_mod.fast_call_stop_strings(allowed)
            text, _timings = self.client.complete_early_stop(
                self._prompt(messages), grammar, max_tokens, cands, stop_strings=stops
            )
            return text
        return self.call(messages, grammar, max_tokens, n_probs=np_val)

    @property
    def last_completion_probs(self) -> list[dict]:
        return getattr(self.client, "last_completion_probs", []) or []

    def stream(self, messages, max_tokens: int):
        body = {"prompt": self._prompt(messages), "n_predict": max_tokens, "temperature": 0,
                "cache_prompt": bool(getattr(self.client, "cache_prompt", True)), "stream": True}
        if getattr(self.client, "id_slot", None) is not None:
            body["id_slot"] = self.client.id_slot
        req = urllib.request.Request(self.client.base + "/completion", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.client.timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = json.loads(line[5:].strip() or "{}")
                if payload.get("timings") and hasattr(self.client, "record_timings"):
                    self.client.record_timings(payload["timings"])
                piece = payload.get("content") or ""
                if piece:
                    yield piece
                if payload.get("stop"):
                    break
