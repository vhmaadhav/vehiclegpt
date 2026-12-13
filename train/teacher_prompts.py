#!/usr/bin/env python3
"""Teacher input for ANSWER targets: one JSONL row per train item (dev is not teacher-labelled).

The teacher sees the runtime's ANSWER rules (prompt.ROLE, step 2), the normalised question and the
FACTS block. Output: /data/vgpt-train/data/teacher_in.jsonl with {id, prompt_system, prompt_user}.
"""
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from demo.agent import prompt as prompt_mod  # noqa: E402

DATA = "/data/vgpt-train/data"
SYS = (prompt_mod.ROLE + "\n\nWrite only the ANSWER text: at most three short sentences, at most 70 tokens, "
       "driver register (plain words, no jargon). Use only numbers, dates and status words that appear in "
       "FACTS. Keep the unit the FACTS show (converted_from marks a converted value). State the window dates "
       "from FACTS in ISO form, exactly as written in its window=... field (for example 2026-10-18 to 2026-10-23). If FACTS have no value, say: I don't have data for that. Do not add advice you cannot "
       "support from FACTS.")


def main():
    rows = [json.loads(l) for l in open(os.path.join(DATA, "train_items.jsonl"))]
    with open(os.path.join(DATA, "teacher_in.jsonl"), "w") as f:
        for r in rows:
            prev = ""
            if r["prev"]:
                prev = "Previous question: " + r["prev"][-1]["q"] + "\n"
            user = f"Question: {r['question_norm']}\n{prev}{r['facts']}"
            f.write(json.dumps({"id": r["id"], "prompt_system": SYS, "prompt_user": user}, ensure_ascii=False) + "\n")
    print("rows", len(rows))


if __name__ == "__main__":
    main()
