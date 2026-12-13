"""Aggregate raw run records into the summary tables used in docs/PROPOSAL.md.

Usage: python3 bench/report.py --raw results/raw --out results/summary.md --csv results/summary.csv
Only the final GPU (200 queries, arms A,B,C,R) and CPU-2-thread (first 50 queries, arms A,B,C)
runs are used. Smoke files are ignored.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics
from collections import defaultdict

ARM_NAMES = {"A": "A free+retry", "B": "B union schema", "C": "C router+schema", "R": "R rules only"}


def load(path):
    rows, summary = [], None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            obj = json.loads(line)
            if "_summary" in obj:
                summary = obj["_summary"]
            elif "arm" in obj:
                rows.append(obj)
    return rows, summary


def pct(rows, key):
    return 100.0 * sum(1 for r in rows if r[key]) / len(rows) if rows else float("nan")


def pctile(values, q):
    if not values:
        return float("nan")
    vals = sorted(values)
    idx = min(len(vals) - 1, int(round(q * (len(vals) - 1))))
    return vals[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--out", default="results/summary.md")
    ap.add_argument("--csv", default="results/summary.csv")
    args = ap.parse_args()

    records = []
    for path in sorted(glob.glob(os.path.join(args.raw, "*__*.jsonl"))):
        name = os.path.basename(path)
        if name.startswith("smoke"):
            continue
        rows, summary = load(path)
        if not rows:
            continue
        for arm in sorted({r["arm"] for r in rows}):
            arm_rows = [r for r in rows if r["arm"] == arm]
            lat = [r["latency_s"] for r in arm_rows if arm in ("A", "B", "C")]
            records.append({
                "model": summary["label"] if summary else name.split("__")[0],
                "config": summary["config"] if summary else name.split("__")[1].split(".")[0],
                "arm": arm,
                "n": len(arm_rows),
                "valid": pct(arm_rows, "valid"),
                "tool": pct(arm_rows, "tool_ok"),
                "args": pct(arm_rows, "args_ok"),
                "answer": pct(arm_rows, "answer_ok"),
                "p50_s": pctile(lat, 0.5) if lat else float("nan"),
                "p95_s": pctile(lat, 0.95) if lat else float("nan"),
                "mean_retries": statistics.mean(r["retries"] for r in arm_rows),
                "peak_rss_mb": summary.get("peak_rss_mb") if summary else None,
                "peak_gpu_mib": summary.get("peak_gpu_mib") if summary else None,
                "load_s": summary.get("load_s") if summary else None,
            })

    order = ["MiniCPM5-1B-Q4_K_M", "MiniCPM5-1B-Q8_0", "MiniCPM5-2B-Q4_K_M", "Bonsai-1.7B-Q1_0",
             "Ternary-Bonsai-2-2B-PQ2_0", "Ternary-Bonsai-2-2B-Q2_0", "Ternary-Bonsai-2-4B-PQ2_0"]
    records.sort(key=lambda r: (order.index(r["model"]) if r["model"] in order else 99,
                                r["config"], r["arm"]))

    with open(args.csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    lines = ["# Results summary", ""]
    for config, title in (("gpu", "GPU (RTX 4060 Laptop, 200 queries)"),
                          ("cpu2", "2-thread CPU proxy (first 50 queries, arms A/B/C)")):
        lines += [f"## {title}", "",
                  "| Model | Arm | n | Valid % | Correct tool % | Correct args % | Correct answer % | "
                  "p50 latency s | p95 latency s | Mean retries | Peak RSS MB | Peak GPU MiB |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in records:
            if r["config"] != config:
                continue
            gpu = "" if r["peak_gpu_mib"] is None else f'{r["peak_gpu_mib"]:.0f}'
            rss = "" if r["peak_rss_mb"] is None else f'{r["peak_rss_mb"]:.0f}'
            lines.append(
                f'| {r["model"]} | {ARM_NAMES[r["arm"]]} | {r["n"]} | {r["valid"]:.1f} | '
                f'{r["tool"]:.1f} | {r["args"]:.1f} | {r["answer"]:.1f} | '
                f'{r["p50_s"]:.2f} | {r["p95_s"]:.2f} | {r["mean_retries"]:.2f} | {rss} | {gpu} |')
        lines.append("")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {args.out} and {args.csv} ({len(records)} rows)")


if __name__ == "__main__":
    main()
