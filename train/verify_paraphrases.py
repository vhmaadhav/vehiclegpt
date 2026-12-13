#!/usr/bin/env python3
"""Local verification of augmentation candidates against ood_v1 (Step 2, rule 2).

Checks every candidate (template items and teacher paraphrases) against the frozen
bench/ood_r2/ood_v1.jsonl questions:
  1. word-level 8-gram overlap: any shared 8-gram -> drop
  2. embedding near-duplicate (Cosine >= 0.90, all-MiniLM-L6-v2, computed on Colab and
     listed in near_dup.json) -> drop
  3. paraphrases only: runtime-normaliser gold-consistency (same as the SFT builder)
Counts for every drop cause are reported; nothing is silently discarded.

Outputs (items schema): items_clean.jsonl (template items), paraphrases.jsonl
(paraphrase items), verify_report.json.

Usage: python3 train/verify_paraphrases.py --ood bench/ood_r2/ood_v1.jsonl \
  --items aug_train_items.jsonl --raw paraphrases_raw.jsonl --near-dup near_dup.json --out-dir DIR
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
WORD_RE = re.compile(r"[a-z0-9]+")


def ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    words = WORD_RE.findall(text.lower())
    return {tuple(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


def gold_consistent(question: str, gold_args: dict) -> bool:
    nq = norm_mod.normalise(question, reference=REF_DAY)
    if nq.refusal or not nq.dates:
        return False
    days = sorted(set(nq.dates))
    if "day" in gold_args:
        return days[-1] == gold_args["day"]
    return days[0] == gold_args.get("start_day") and days[-1] == gold_args.get("end_day")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ood", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--near-dup", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)

    ood_qs = []
    with open(args.ood, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            q = r.get("question") or r.get("q") or ""
            if isinstance(q, str) and q.strip():
                ood_qs.append(q.strip())
    ood_ngrams = set()
    for q in ood_qs:
        ood_ngrams |= ngrams(q)

    flagged = json.load(open(args.near_dup, encoding="utf-8"))
    report = {"n_ood_questions": len(ood_qs), "candidates": {}, "drops": {}, "kept": {}}

    def check(question: str, key: str) -> str | None:
        if ngrams(question) & ood_ngrams:
            return "ngram8_overlap"
        if key in flagged:
            return "embedding_near_dup"
        return None

    # template items
    items = [json.loads(l) for l in open(args.items, encoding="utf-8") if l.strip()]
    clean_items, d = [], {"ngram8_overlap": 0, "embedding_near_dup": 0}
    seen = set()
    for it in items:
        reason = check(it["question"], it["id"])
        if reason is None and " ".join(it["question"].lower().split()) in seen:
            reason = "duplicate"
        if reason:
            d[reason] += 1
            continue
        seen.add(" ".join(it["question"].lower().split()))
        clean_items.append(it)
    report["candidates"]["template"] = len(items)
    report["drops"]["template"] = d
    report["kept"]["template"] = len(clean_items)

    # paraphrases
    raw = [json.loads(l) for l in open(args.raw, encoding="utf-8") if l.strip()]
    para_items, dp = [], {"ngram8_overlap": 0, "embedding_near_dup": 0,
                          "teacher_short_output": 0, "gold_mismatch": 0, "duplicate": 0,
                          "verbatim_copy": 0}
    for r in raw:
        for k, p in enumerate(r.get("paraphrases", [])):
            key = f"{r['id']}::p{k+1}"
            if len(p) < 12:
                dp["teacher_short_output"] += 1
                continue
            if " ".join(p.lower().split()) == " ".join(r["question"].lower().split()):
                dp["verbatim_copy"] += 1
                continue
            reason = check(p, key)
            if reason:
                dp[reason] += 1
                continue
            if not gold_consistent(p, r["gold_args"]):
                dp["gold_mismatch"] += 1
                continue
            if " ".join(p.lower().split()) in seen:
                dp["duplicate"] += 1
                continue
            seen.add(" ".join(p.lower().split()))
            para_items.append({"id": key, "vtype": r["vtype"], "question": p,
                               "gold_tool": r["gold_tool"], "gold_args": r["gold_args"],
                               "source": "teacher_paraphrase_qwen2.5-7b"})
    report["candidates"]["paraphrases"] = sum(len(r.get("paraphrases", [])) for r in raw)
    report["drops"]["paraphrases"] = dp
    report["kept"]["paraphrases"] = len(para_items)

    out = args.out_dir
    os.makedirs(out, exist_ok=True)
    for name, rows in (("items_clean.jsonl", clean_items), ("paraphrases.jsonl", para_items)):
        with open(os.path.join(out, name), "w", encoding="utf-8") as fh:
            for it in rows:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    by = {}
    for it in para_items:
        by[it["vtype"]] = by.get(it["vtype"], 0) + 1
    report["kept"]["paraphrases_by_vtype"] = by
    with open(os.path.join(out, "verify_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
