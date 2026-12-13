#!/usr/bin/env python3
"""SFT rows: exact runtime prompts (apply-template, thinking off) + target text.

Each train item gives up to two rows, each a single assistant target after the generation prompt:
  call row:   prefix = gen_prefix([system, user])            target = CALL line + <|im_end|>
  answer row: prefix = gen_prefix([system, user, CALL, FACTS]) target = ANSWER text + <|im_end|>
The answer row is kept only when the teacher's answer passes demo/agent/verify.py.
Writes /data/vgpt-train/data/sft_rows.jsonl and dev_prefix.jsonl (prompts only, for dev scoring).
"""
import json
import os
import sys
from collections import Counter

REPO = "/home/maadhav/Documents/Development/vsl-wt-int"
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "train"))
import chatfmt  # noqa: E402
from demo.agent import prompt as prompt_mod, verify as verify_mod  # noqa: E402

DATA = "/data/vgpt-train/data"


def main():
    tpl = chatfmt.load_template()
    items = [json.loads(l) for l in open(os.path.join(DATA, "train_items.jsonl"))]
    ans = {}
    for l in open(os.path.join(DATA, "teacher_out.jsonl")):
        r = json.loads(l)
        ans[r["id"]] = r["answer"]
    rows, stats = [], Counter()
    for it in items:
        msgs = it["messages"]
        rows.append({"id": it["id"], "kind": "call", "prefix": chatfmt.gen_prefix(tpl, msgs),
                     "target": it["call_text"] + "<|im_end|>"})
        stats["call_rows"] += 1
        a = (ans.get(it["id"]) or "").strip()
        stats["teacher_empty"] += (not a)
        v = verify_mod.verify_answer(a, it["facts"], has_data=it["has_data"], units=it.get("units") or None)
        stats["teacher_pass" if v.passed else "teacher_fail"] += 1
        if not v.passed:
            continue
        msgs2 = msgs + [prompt_mod.call_turn(it["call_text"]), prompt_mod.facts_turn(it["facts"])]
        rows.append({"id": it["id"], "kind": "answer", "prefix": chatfmt.gen_prefix(tpl, msgs2),
                     "target": a + "<|im_end|>"})
        stats["answer_rows"] += 1
    with open(os.path.join(DATA, "sft_rows.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    dev = [json.loads(l) for l in open(os.path.join(DATA, "dev_items.jsonl"))]
    with open(os.path.join(DATA, "dev_prefix.jsonl"), "w") as f:
        for it in dev:
            f.write(json.dumps({"id": it["id"], "variant": it["variant"], "has_data": it["has_data"],
                                "units": it.get("units") or None, "facts": it["facts"],
                                "call_text": it["call_text"], "tool": it["tool"],
                                "p_call": chatfmt.gen_prefix(tpl, it["messages"]),
                                "p_answer": chatfmt.gen_prefix(tpl, it["messages"] + [
                                    prompt_mod.call_turn(it["call_text"]), prompt_mod.facts_turn(it["facts"])])},
                               ensure_ascii=False) + "\n")
    print(dict(stats), "rows", len(rows))


if __name__ == "__main__":
    main()
