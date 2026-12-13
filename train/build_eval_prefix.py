#!/usr/bin/env python3
"""Eval prompts (runtime-identical, apply-template with thinking off) for dev and robust items.

Writes /data/vgpt-train/data/{dev,robust}_prefix.jsonl with p_call (CALL prompt) and p_answer
(ANSWER prompt built from the GOLD CALL and its FACTS, so answer quality is scored on the same facts
for base and FT). Scoring is done locally by train/score_gen.py.
"""
import json
import os
import sys

REPO = "/home/maadhav/Documents/Development/vsl-wt-int"
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "train"))
import chatfmt  # noqa: E402
from demo.agent import prompt as prompt_mod  # noqa: E402

DATA = "/data/vgpt-train/data"


def main():
    tpl = chatfmt.load_template()
    for name in ("dev", "robust"):
        items = [json.loads(l) for l in open(os.path.join(DATA, f"{name}_items.jsonl"))]
        with open(os.path.join(DATA, f"{name}_prefix.jsonl"), "w") as f:
            for it in items:
                f.write(json.dumps({
                    "id": it["id"], "variant": it["variant"], "has_data": it["has_data"],
                    "units": it.get("units") or None, "facts": it["facts"], "call_text": it["call_text"],
                    "tool": it["tool"],
                    "p_call": chatfmt.gen_prefix(tpl, it["messages"]),
                    "p_answer": chatfmt.gen_prefix(tpl, it["messages"] + [
                        prompt_mod.call_turn(it["call_text"]), prompt_mod.facts_turn(it["facts"])]),
                }, ensure_ascii=False) + "\n")
        print(name, len(items))


if __name__ == "__main__":
    main()
