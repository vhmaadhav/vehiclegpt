"""Grammar overhead on the Pi: same chat prompt (arm C messages), max_tokens 64, with and without
the grammar that arm C's routed schema compiles to. Reports ms per generated token.

Usage: python3 bench/grammar_overhead.py --model MODEL.gguf --binary llama-server --label NAME \
         --out FILE.json [--n 20]
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import router  # noqa: E402
import run_eval  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--queries", default="data/queries.jsonl")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--port", type=int, default=8091)
    args = ap.parse_args()
    with open(args.queries, encoding="utf-8") as fh:
        queries = [json.loads(line) for line in fh][: args.n]
    log = args.out + ".server.log"
    proc, base = run_eval.start_server(args.binary, args.model, args.port, 0, args.threads,
                                       args.ctx, log)
    try:
        llm = run_eval.LLM(base, args.label)
        res = {"none": [], "grammar": []}
        for q in queries:
            family = router.route(q["question"])
            msgs = [{"role": "system", "content": run_eval.SYSTEM_PROMPT + f"\nThe question is about: {family}."},
                    {"role": "user", "content": q["question"]}]
            for mode in ("none", "grammar"):
                schema = run_eval.family_schema(family) if mode == "grammar" else None
                _, dt, t = llm.chat(msgs, schema=schema, max_tokens=64)
                res[mode].append({"id": q["id"], "predicted_n": t.get("predicted_n"),
                                  "predicted_ms": t.get("predicted_ms"),
                                  "prompt_n": t.get("prompt_n"), "wall_s": round(dt, 4)})
    finally:
        run_eval.stop_server(proc)
    summary = {"label": args.label, "n_questions": len(queries), "max_tokens": 64}
    for mode, rows in res.items():
        n_tok = sum(r["predicted_n"] or 0 for r in rows)
        ms = sum(r["predicted_ms"] or 0 for r in rows)
        summary[mode] = {"tokens": n_tok, "predicted_ms": round(ms, 1),
                         "ms_per_token": round(ms / n_tok, 3) if n_tok else None}
    summary["rows"] = res
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
