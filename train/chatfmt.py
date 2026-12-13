"""Chat rendering shared by SFT and the llama-server parity check.

The model's own template (MiniCPM5-1B chat_template.jinja, identical to the one embedded in the
GGUF) is rendered with jinja2. Assistant spans are found by character offsets, so the loss can be
restricted to assistant turns (CALL and ANSWER) and nothing else.
"""
from __future__ import annotations

import json
import os

import jinja2

TEMPLATE_PATH = os.environ.get("VGPT_CHAT_TEMPLATE", "/data/vgpt-train/base/chat_template.jinja")
BOS = "<s>"  # bos_token_id 0; rendered by the template itself via {{- bos_token }}


def load_template() -> jinja2.Template:
    src = open(TEMPLATE_PATH, encoding="utf-8").read()
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=False, keep_trailing_newline=True)
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
    return env.from_string(src)


def render(tpl: jinja2.Template, messages: list[dict], add_generation_prompt: bool = False) -> str:
    return tpl.render(messages=messages, add_generation_prompt=add_generation_prompt,
                      bos_token=BOS, tools=None, enable_thinking=False)


def gen_prefix(tpl, messages: list[dict]) -> str:
    """The exact prompt the runtime sends: apply_template with enable_thinking=False (demo/llm.py)."""
    return render(tpl, messages, add_generation_prompt=True)


def call_line(call: dict) -> str:
    return "CALL " + json.dumps(call, ensure_ascii=False, separators=(",", ":"))


def assistant_spans(text: str) -> list[tuple[int, int]]:
    """Char spans of assistant content including the closing <|im_end|> token."""
    spans, i = [], 0
    head = "<|im_start|>assistant\n"
    while True:
        j = text.find(head, i)
        if j < 0:
            break
        start = j + len(head)
        end = text.find("<|im_end|>", start)
        spans.append((start, end + len("<|im_end|>")))
        i = end
    return spans
