"""Render kaggle/kernel/run.py for one job: job spec baked in, plus kernel-metadata.json.

The notify URL is read from the first line of VGPT_NOTIFY_FILE (the user's ntfy topic) and is
written only into the private kernel file; it is never printed.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from jobs import JOBS  # noqa: E402


def notify_url() -> str:
    f = Path(os.environ.get("VGPT_NOTIFY_FILE", str(Path.home() / ".config/dtg/notify_url")))
    if not f.exists():
        return ""
    lines = f.read_text().splitlines()
    return lines[0].strip() if lines else ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--sha", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset-sources", nargs="*", default=["maadhavvh/vgpt-src", "maadhavvh/vgpt-models"])
    ap.add_argument("--gguf", default="MiniCPM5-1B-Q8_0.gguf", help="the GGUF file name inside the model dataset")
    ap.add_argument("--label", default="", help="content label (7 hex) that keys the completion notice")
    ap.add_argument("--key", default="", help="the run's name (job, or job-tag for another model); default: the job")
    args = ap.parse_args(argv)
    if args.job not in JOBS:
        print(f"render_kernel: unknown job {args.job!r} (have {sorted(JOBS)})", file=sys.stderr)
        return 2
    name = args.key or args.job
    spec = {
        "job": name, "steps": JOBS[args.job], "expect_sha": args.sha, "expect_snapshot": args.sha,
        "gguf": args.gguf, "label": args.label,
        "notify_url": notify_url(),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    template = (HERE / "kernel" / "run.py").read_text()
    assert template.count("__JOB_B64__") == 1
    blob = base64.b64encode(json.dumps(spec).encode()).decode()
    (out / "run.py").write_text(template.replace("__JOB_B64__", blob))
    meta = {
        "id": f"maadhavvh/vgpt-{name}", "title": f"vgpt-{name}", "code_file": "run.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
        "enable_tpu": False, "enable_internet": True, "dataset_sources": args.dataset_sources,
        "competition_sources": [], "kernel_sources": [], "model_sources": [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"render_kernel: {args.job} steps={len(spec['steps'])} notify={'on' if spec['notify_url'] else 'off'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
