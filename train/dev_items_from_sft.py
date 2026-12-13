#!/usr/bin/env python3
"""Convert dev_fast_eval SFT rows into eval items ({id, vtype, question, gold_tool, gold_args}).

The question is recovered from the last user message (<q>...</q>; any prev= line dropped),
gold args come from the row's call_text. Every item is re-verified against the runtime
normaliser before emission (same rule as the augmentation generator).

Usage: python3 train/dev_items_from_sft.py --in dev_fast_eval.jsonl --out dev_items_v1.jsonl
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from demo.agent import normalise as norm_mod  # noqa: E402

REF_DAY = dt.date(2026, 10, 21)


def question_of(messages: list[dict]) -> str | None:
    for m in reversed(messages):
        if m.get("role") == "user":
            text = m["content"]
            m_q = re.search(r"<q>(.*)</q>", text, re.S)
            if not m_q:
                return None
            return m_q.group(1).strip()
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--infile", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    rows = [json.loads(l) for l in open(args.infile, encoding="utf-8") if l.strip()]
    out, dropped = [], []
    for r in rows:
        q = question_of(r["messages"])
        if not q:
            dropped.append((r["id"], "no <q> in messages"))
            continue
        call = json.loads(r["call_text"][len("CALL "):])
        item = {"id": r["id"], "vtype": r.get("variant") or "dev", "question": q,
                "gold_tool": call["tool"], "gold_args": call["args"]}
        nq = norm_mod.normalise(q, reference=REF_DAY)
        days = sorted(set(nq.dates))
        ok = (not nq.refusal) and days and (
            days[-1] == item["gold_args"]["day"] if "day" in item["gold_args"]
            else (days[0] == item["gold_args"].get("start_day")
                  and days[-1] == item["gold_args"].get("end_day")))
        if not ok:
            dropped.append((r["id"], f"normaliser mismatch: {days} refusal={bool(nq.refusal)}"))
            continue
        out.append(item)

    with open(args.out, "w", encoding="utf-8") as fh:
        for it in out:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(json.dumps({"in": len(rows), "out": len(out), "dropped": len(dropped),
                      "drop_examples": dropped[:10]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
