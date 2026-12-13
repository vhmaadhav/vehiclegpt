#!/usr/bin/env python3
"""Score every candidate's base and fine-tuned predictions with train/score_gen.py (unchanged harness, CPU only).

Usage: score_all.py  (reads /data/vgpt-train/bakeoff/outputs/<key>/{dev,robust}_pred_{base,ft}.jsonl)
Writes results/bakeoff/summary.json and results/bakeoff/summary.md. Full per-row scores stay in /data/vgpt-train/bakeoff/scores/.
"""
import json
import os
import sys

REPO = "/home/maadhav/Documents/Development/vsl-wt-int"
sys.path.insert(0, os.path.join(REPO, "train"))
import score_gen  # noqa: E402

DATA = "/data/vgpt-train/data"
OUTS = "/data/vgpt-train/bakeoff/outputs"
SCORES = "/data/vgpt-train/bakeoff/scores"
RES = os.path.join(REPO, "results", "bakeoff")
KEYS = {"minicpm5_1b_ctrl": "MiniCPM5-1B (control)", "qwen25_15b": "Qwen2.5-1.5B-Instruct",
        "qwen3_17b": "Qwen3-1.7B", "smollm2_17b": "SmolLM2-1.7B-Instruct"}
ITEMS = {"dev": f"{DATA}/dev_items.jsonl", "robust": f"{DATA}/robust_items.jsonl"}


def main():
    os.makedirs(SCORES, exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    summary = {}
    for key, label in KEYS.items():
        summary[label] = {}
        for tag in ("base", "ft"):
            for split in ("dev", "robust"):
                pred = f"{OUTS}/{key}/{split}_pred_{tag}.jsonl"
                if not os.path.exists(pred):
                    continue
                out = f"{SCORES}/{key}_{split}_{tag}.json"
                score_gen.main(ITEMS[split], pred, out)
                s = json.load(open(out))["summary"]
                summary[label][f"{split}_{tag}"] = s
    json.dump(summary, open(os.path.join(RES, "summary.json"), "w"), indent=1)
    lines = ["| candidate | split | model | call_exact | tool_acc | verifier_pass | silent_wrong |", "|---|---|---|---|---|---|---|"]
    for label, d in summary.items():
        for k, s in d.items():
            split, tag = k.split("_")
            o = s["overall"]
            lines.append(f"| {label} | {split} | {tag} | {o['call_exact']} | {o['tool_acc']} | {o['verifier_pass']} | {o['silent_wrong']} |")
    open(os.path.join(RES, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
