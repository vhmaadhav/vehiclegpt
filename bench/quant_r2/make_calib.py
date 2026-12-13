"""Calibration text for the importance matrix: the 210 bench latency questions (not held-out).

Usage: python3 bench/quant_r2/make_calib.py OUT.txt
One question per line, so llama-imatrix sees product-style prompts.
"""
import json
import sys

SRC = "bench/latency_r2/queries/latency_queries.jsonl"

def main(out):
    qs = [json.loads(l)["question"] for l in open(SRC, encoding="utf-8") if l.strip()]
    with open(out, "w", encoding="utf-8") as fh:
        for q in qs:
            fh.write(q.replace("\n", " ") + "\n")
    print(f"wrote {len(qs)} prompts to {out}")

if __name__ == "__main__":
    main(sys.argv[1])
