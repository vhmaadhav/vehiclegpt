#!/usr/bin/env python3
"""Mechanically convert existing SFT gold calls into compact `fast_call` SFT rows.

Uses the exact same zero-overlap train/dev/robust split as train/build_sft_rows.py
(no teacher needed). Each row maps:
  messages = demo.agent.fast_call.build_fast_messages(question_norm, prev)
  target   = "<tool> [slot...]"  (exact output format constrained by build_fast_gbnf)

Outputs under /data/vgpt-train/fast_call_data/:
  - train_fast_sft.jsonl
  - dev_fast_eval.jsonl
  - robust_fast_eval.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.agent import fast_call as fc  # noqa: E402


def call_to_fast_target(call_text: str) -> str:
    """Convert `CALL {"tool": ..., "args": {...}}` -> `<tool> [slot...]`."""
    raw = (call_text or "").strip()
    if raw.startswith("CALL "):
        raw = raw[5:]
    obj = json.loads(raw)
    tool = obj["tool"]
    args = obj.get("args") or {}
    if tool in fc.SIGNAL_TOOLS:
        return f"{tool} {args['signal']}"
    if tool in fc.EVENT_TOOLS:
        return f"{tool} {args['event_type']}"
    if tool in fc.PAIR_TOOLS:
        return f"{tool} {args['event_type']} {args['signal']}"
    if tool in fc.NO_SLOT_TOOLS:
        return tool
    raise ValueError(f"Unsupported tool for fast_call target: {tool!r}")


def convert_split(src_path: Path, dst_path: Path) -> Counter:
    counts: Counter = Counter()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with src_path.open(encoding="utf-8") as fin, dst_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            it = json.loads(line)
            target = call_to_fast_target(it["call_text"])
            q_norm = it.get("question_norm") or it.get("question_raw") or ""
            prev = it.get("prev") or ()
            msgs = fc.build_fast_messages(q_norm, prev)
            row = {
                "id": it["id"],
                "variant": it.get("variant", ""),
                "tool": it["tool"],
                "messages": msgs,
                "target": target,
                "call_text": it["call_text"],
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts["total"] += 1
            counts[f"tool:{it['tool']}"] += 1
    return counts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default="/data/vgpt-train/data")
    ap.add_argument("--out-dir", default="/data/vgpt-train/fast_call_data")
    args = ap.parse_args(argv)
    d_in = Path(args.data_dir)
    d_out = Path(args.out_dir)
    for src_name, dst_name in (
        ("train_items.jsonl", "train_fast_sft.jsonl"),
        ("dev_items.jsonl", "dev_fast_eval.jsonl"),
        ("robust_items.jsonl", "robust_fast_eval.jsonl"),
    ):
        src = d_in / src_name
        if not src.exists():
            print(f"SKIP missing {src}")
            continue
        c = convert_split(src, d_out / dst_name)
        print(f"{dst_name}: {c['total']} rows ({len(c) - 1} tools)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
