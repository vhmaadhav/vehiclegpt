"""Seeded sample for the bench + Gold CALL-accuracy set: 150 of the 300 questions in
data/queries.jsonl (public bench, 200) and data/stress_100.jsonl (Gold, 100). Seed 20261129.
Re-run to regenerate; the output is the eval input shipped in the code bundle."""
from __future__ import annotations

import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 20261129
N = 150


def main() -> None:
    pool = []
    for rel in ("data/queries.jsonl", "data/stress_100.jsonl"):
        with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
            pool += [(rel, line) for line in fh if line.strip()]
    chosen = sorted(random.Random(SEED).sample(range(len(pool)), N))
    out = os.path.join(ROOT, "kaggle", "sample", "bench_gold_150.jsonl")
    with open(out, "w", encoding="utf-8") as fh:
        for i in chosen:
            fh.write(pool[i][1] if pool[i][1].endswith("\n") else pool[i][1] + "\n")
    srcs = {}
    for i in chosen:
        srcs[pool[i][0]] = srcs.get(pool[i][0], 0) + 1
    print(f"wrote {N} rows to {out}; from {srcs}")


if __name__ == "__main__":
    main()
