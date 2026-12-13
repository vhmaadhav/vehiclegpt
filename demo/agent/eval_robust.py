"""Robustness adapter for the model-first path (issue #30, item 5).

Reuses bench/robust_r2/robust_variants.jsonl (its variants and gold) without editing that folder.
Each row runs through the model-first pipeline. A row is:
  correct      the answer's tool and every gold argument match, and for unit variants the answer is in the
               requested units (FACTS say converted_from);
  abstain      the pipeline asked a clarifying question or refused (nothing was answered);
  silent wrong an answer was delivered (model or rules fallback) that is not correct. Nothing flagged it.
Turn-2 rows run after their turn-1 question in the same session (dialogue state).

Usage:
  python3 -m demo.agent.eval_robust --url http://127.0.0.1:8801 --out results/agent_r2/robust.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "bench")]

from demo import llm as llmlib  # noqa: E402
from demo import pipeline as pl  # noqa: E402
from demo import store  # noqa: E402
from demo.agent.eval import args_match  # noqa: E402

VARIANTS = os.path.join(ROOT, "bench", "robust_r2", "robust_variants.jsonl")


def score(row: dict, out: dict) -> str:
    if out.get("mode") in ("refused",) or out.get("path", {}).get("kind") == "model_refused":
        return "abstain"
    if out.get("status") in ("unsupported", "ambiguous") and out.get("path", {}).get("kind") != "model":
        return "abstain" if out.get("mode") == "refused" else "silent_wrong"
    tool = out.get("family")
    args = out.get("args") or {}
    ok = args_match(tool, args, row["gold_tool"], row["gold_args"])
    if ok and row["vtype"] == "units":
        ok = bool(out.get("path", {}).get("facts") and "converted_from" in out["path"]["facts"])
    return "correct" if ok else "silent_wrong"


def run(url: str, out_path: str, limit: int = 0) -> dict:
    rows = [json.loads(l) for l in open(VARIANTS, encoding="utf-8")]
    if limit:
        rows = rows[:limit]
    db = store.DEFAULT_DB
    client = llmlib.LlamaClient(url, timeout=120)
    pipe = pl.Pipeline(db, llm=client, model_name="MiniCPM5-1B-Q8_0")
    results = []
    with open(out_path, "w", encoding="utf-8") as fh:
        for row in rows:
            if row["turn"] == 2 and row.get("turn1"):
                pipe._agent_loop = None           # the follow-up needs its own dialogue
                pipe.ask(row["turn1"], "synthetic")
            elif row["turn"] == 1:
                pipe._agent_loop = None           # each single question starts a fresh session
            out = pipe.ask(row["question"], "synthetic")
            verdict = score(row, out)
            rec = {"id": row["id"], "vtype": row["vtype"], "family": row["family"], "question": row["question"],
                   "gold_tool": row["gold_tool"], "gold_args": row["gold_args"], "mode": out.get("mode"),
                   "got_tool": out.get("family"), "got_args": out.get("args"), "verdict": verdict,
                   "answer": out.get("answer", "")}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            results.append(rec)
    return summarise(results)


def summarise(results: list[dict]) -> dict:
    by = collections.defaultdict(collections.Counter)
    for r in results:
        by[r["vtype"]][r["verdict"]] += 1
        by[r["vtype"]]["n"] += 1
    table = {}
    for vt, c in sorted(by.items()):
        n = c["n"]
        table[vt] = {"n": n, "correct_pct": round(100 * c["correct"] / n, 1),
                     "abstain_pct": round(100 * c["abstain"] / n, 1),
                     "silent_wrong_pct": round(100 * c["silent_wrong"] / n, 1)}
    total = len(results)
    silent = sum(1 for r in results if r["verdict"] == "silent_wrong")
    return {"n": total, "silent_wrong_pct_all": round(100 * silent / total, 1) if total else None,
            "by_type": table}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    summary = run(args.url, args.out, args.limit)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    with open(args.out.replace(".jsonl", "_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
