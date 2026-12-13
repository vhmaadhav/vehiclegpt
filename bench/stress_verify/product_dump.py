"""Run the current product on the 13 verified stress rows (rules + retriever + trained router, no LLM).

This script imports the product (demo/) on purpose: it records what the product answers. The
truth itself is computed by truth.py, which imports nothing from demo/.

Usage: python3 bench/stress_verify/product_dump.py [--db demo/data/vehicle_demo.sqlite] [--out product.json]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from demo.pipeline import Pipeline  # noqa: E402
from bench.stress_verify.truth import ROWS, GOLD  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.path.join(ROOT, "demo", "data", "vehicle_demo.sqlite"))
    ap.add_argument("--out", default=os.path.join(HERE, "product.json"))
    args = ap.parse_args(argv)
    specs = {}
    with open(GOLD, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                if r["id"] in ROWS:
                    specs[r["id"]] = r
    pipe = Pipeline(args.db, llm=None, use_trained_router=True, use_vss_retriever=True)
    out = {}
    for rid in sorted(specs):
        s = specs[rid]
        ref = dt.datetime.fromisoformat(s["reference_time"]) if s["reference_time"] else None
        res = pipe.ask(s["question"], s["vehicle"], reference_time=ref)
        out[rid] = {
            "status": res["status"], "family": res["family"], "args": res["args"],
            "expected_args": s["expected_args"], "expected_tool": s["expected_tool"],
            "value": res["envelope"].get("value"),
        }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False, default=str)
    for rid, v in out.items():
        print(rid, v["status"], v["family"], "args_match=", v["args"] == v["expected_args"])
    print("wrote", args.out)


if __name__ == "__main__":
    main()
