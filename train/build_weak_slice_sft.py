#!/usr/bin/env python3
"""Convert verified weak-slice augmentation items into fast_call SFT rows.

Input items ({id, vtype, question, gold_tool, gold_args}) are re-verified against the
runtime normaliser here (defence in depth), then emitted in the exact schema of
/data/vgpt-train/fast_call_data/train_fast_sft.jsonl:
  {id, variant, tool, messages, target, call_text}

Usage: python3 train/build_weak_slice_sft.py --items aug_train_items.jsonl \
         [--paraphrases paraphrases.jsonl] --out train_weak_sft.jsonl
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from demo import tools as T  # noqa: E402
from demo.agent import fast_call as fc  # noqa: E402
from demo.agent import normalise as norm_mod  # noqa: E402

REF_DAY = dt.date(2026, 10, 21)


def fast_target(tool: str, args: dict) -> str:
    if tool in fc.SIGNAL_TOOLS:
        return f"{tool} {args['signal']}"
    if tool in fc.EVENT_TOOLS:
        return f"{tool} {args['event_type']}"
    if tool in fc.PAIR_TOOLS:
        return f"{tool} {args['event_type']} {args['signal']}"
    if tool in fc.NO_SLOT_TOOLS:
        return tool
    raise ValueError(f"unsupported tool {tool!r}")


def verify(question: str, gold_args: dict) -> str | None:
    nq = norm_mod.normalise(question, reference=REF_DAY)
    if nq.refusal:
        return f"refusal: {nq.refusal[:80]}"
    days = sorted(set(nq.dates))
    if not days:
        return "no dates"
    if "day" in gold_args:
        if days[-1] != gold_args["day"]:
            return f"day mismatch {days[-1]} != {gold_args['day']}"
    else:
        if days[0] != gold_args.get("start_day") or days[-1] != gold_args.get("end_day"):
            return f"window mismatch {days}"
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--items", required=True, help="aug_*_items.jsonl (template items)")
    ap.add_argument("--paraphrases", default=None,
                    help="paraphrases.jsonl from the Colab teacher: {id, question, vtype, gold_tool, gold_args}")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    rows, dropped = [], []
    seen_q = set()

    def emit(it: dict, variant_tag: str):
        reason = verify(it["question"], it["gold_args"])
        if reason:
            dropped.append((it["id"], reason))
            return
        key = " ".join(it["question"].lower().split())
        if key in seen_q:
            dropped.append((it["id"], "duplicate question"))
            return
        seen_q.add(key)
        clean = dict(T.validate_args(it["gold_tool"], it["gold_args"]))
        ordered = {"tool": it["gold_tool"], "args": clean}
        rows.append({
            "id": it["id"],
            "variant": variant_tag,
            "tool": it["gold_tool"],
            "messages": fc.build_fast_messages(it["question"]),
            "target": fast_target(it["gold_tool"], clean),
            "call_text": "CALL " + json.dumps(ordered, ensure_ascii=False),
        })

    with open(args.items, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                it = json.loads(line)
                emit(it, f"aug_{it['vtype']}")

    para_stats = None
    if args.paraphrases:
        kept_p, dropped_p = 0, 0
        with open(args.paraphrases, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                it = json.loads(line)
                before = len(rows)
                emit(it, f"augpara_{it['vtype']}")
                if len(rows) > before:
                    kept_p += 1
                else:
                    dropped_p += 1
        para_stats = {"kept": kept_p, "dropped": dropped_p}

    with open(args.out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_variant: dict[str, int] = {}
    for r in rows:
        by_variant[r["variant"]] = by_variant.get(r["variant"], 0) + 1
    print(json.dumps({"rows": len(rows), "by_variant": dict(sorted(by_variant.items())),
                      "dropped": len(dropped), "drop_examples": dropped[:15],
                      "paraphrases": para_stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
