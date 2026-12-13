#!/usr/bin/env python3
"""Build the private Kaggle dataset and one kernel folder per candidate (bake-off).

Usage: make_kernels.py build-dataset | make-kernel <key>
Big files stay in /data/vgpt-train/bakeoff/; this script only copies the three allowed data files.
Kaggle user: maadhavvh (kaggle CLI auth). Everything is created PRIVATE (kaggle default).
"""
import json
import os
import shutil
import sys

SRC = "/data/vgpt-train/data"
ROOT = "/data/vgpt-train/bakeoff"
HERE = os.path.dirname(os.path.abspath(__file__))
USER = "maadhavvh"
DS_SLUG = "vgpt-bakeoff-sft"
FILES = ["sft_rows.jsonl", "dev_prefix.jsonl", "robust_prefix.jsonl"]
CANDIDATES = {
    "minicpm5_1b_ctrl": "openbmb/MiniCPM5-1B",
    "qwen25_15b": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen3_17b": "Qwen/Qwen3-1.7B",
    "smollm2_17b": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
}


def build_dataset():
    d = os.path.join(ROOT, "kaggle_dataset")
    os.makedirs(d, exist_ok=True)
    for f in FILES:
        shutil.copy(os.path.join(SRC, f), os.path.join(d, f))
    meta = {"title": "vgpt bakeoff sft", "id": f"{USER}/{DS_SLUG}", "licenses": [{"name": "other"}]}
    json.dump(meta, open(os.path.join(d, "dataset-metadata.json"), "w"), indent=1)
    print("dataset dir", d, os.listdir(d))


def make_kernel(key):
    model_id = CANDIDATES[key]
    kid = f"{USER}/vgpt-bakeoff-{key.replace('_', '-')}"
    d = os.path.join(ROOT, "kernels", key)
    os.makedirs(d, exist_ok=True)
    src = open(os.path.join(HERE, "kaggle_run.py"), encoding="utf-8").read()
    src = src.replace("__MODEL_ID__", model_id).replace("__NAME__", key)
    open(os.path.join(d, "run.py"), "w", encoding="utf-8").write(src)
    meta = {
        "id": kid,
        "title": f"vgpt-bakeoff-{key.replace('_', '-')}",
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [f"{USER}/{DS_SLUG}"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    print("kernel dir", d, kid, model_id)


if __name__ == "__main__":
    if sys.argv[1] == "build-dataset":
        build_dataset()
    elif sys.argv[1] == "make-kernel":
        make_kernel(sys.argv[2])
