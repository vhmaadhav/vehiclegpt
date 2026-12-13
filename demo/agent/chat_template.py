"""Qwen3 non-thinking chat template for the shipped model (Qwen3-0.6B-v4.1-Q4_0).

Byte-identical to ``bench.eval_v4_pi5_q4.format_chat_prompt(messages, family="qwen3")``, the prompt the
Pi 5 4-layer certification (``results/v4_prod/pi5_q4_v4_1_cert616.json``) was measured with. The
parity test (``tests/test_v4_1_demo_parity.py``) pins that equality.

llama-server prepends BOS to a string prompt, so no BOS is written here. The empty ``<think>`` block
is the ``enable_thinking=False`` form of the Qwen3 template.
"""
from __future__ import annotations

from typing import Sequence

QWEN3_FAMILY = "qwen3"
ASSISTANT_PREFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def qwen3_nothink_prompt(messages: Sequence[dict[str, str]]) -> str:
    """ChatML turns, then the open assistant turn with an empty thinking block."""
    parts: list[str] = []
    for m in messages:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    parts.append(ASSISTANT_PREFIX)
    return "".join(parts)


def chat_family_for_model(model_name: object) -> str | None:
    """The chat family implied by a model file or label name: ``"qwen3"`` for any Qwen3 name, else None."""
    if isinstance(model_name, str) and "qwen3" in model_name.lower():
        return QWEN3_FAMILY
    return None
