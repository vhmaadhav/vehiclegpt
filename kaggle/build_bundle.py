"""Stage the private code dataset for the Kaggle agent jobs (kaggle/run_job.sh).

Allow-list only: the demo package (no brief-5 or ingest stores), the bench modules the demo imports,
cel/, privacy/, prompt_channels.py, and the eval inputs (data/queries.jsonl, data/stress_100.jsonl,
bench/robust_r2/robust_variants.jsonl). It refuses to write a bundle that contains held-out data,
private folders, keys, credentials, or the notify URL file.
Writes <out>/src.tar.gz and <out>/COMMIT (sha of HEAD, dirty flag).
"""
from __future__ import annotations

import argparse
import fnmatch
import os
import subprocess
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INCLUDE_TREES = ["demo", "cel", "privacy", "cyber_physical", "cansec", "qsig", "per", "openset", "diag", "physics", "temporal"]
INCLUDE_FILES = [
    "prompt_channels.py",
    "data/queries.jsonl",
    "data/stress_100.jsonl",
    "kaggle/sample/bench_gold_150.jsonl",
    "bench/robust_r2/robust_variants.jsonl",
    "bench/robust_r2/run_robust.py",
]
INCLUDE_GLOBS = ["bench/*.py"]
# demo/data keeps the two stores the pipeline reads (main demo and the prebuilt brief-5 store); ingest stores stay local.
DEMO_DATA_ALLOW = {"demo/data/vehicle_demo.sqlite", "demo/data/brief5_demo.sqlite"}
EXCLUDE_PATTERNS = [
    "*.key", "*.pem", "*kaggle.json", "*notify_url*", "*.env", "*secret*", "*credential*",
    "*heldout*", "*private*", "*vsl-wt-a1*", "*.gguf", "*-wal", "*-shm", "*.pyc", "*__pycache__*",
]
FORBIDDEN_IN_BUNDLE = ("heldout", "private", ".key", "kaggle.json", "notify_url", "vsl-wt-a1")


def wanted(rel: str) -> bool:
    if any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(os.path.basename(rel), pat) for pat in EXCLUDE_PATTERNS):
        return False
    if rel.startswith("demo/data/"):
        return rel in DEMO_DATA_ALLOW
    return True


def collect() -> list[str]:
    files: list[str] = []
    for tree in INCLUDE_TREES:
        for dirpath, dirnames, filenames in os.walk(os.path.join(ROOT, tree)):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for name in filenames:
                rel = os.path.relpath(os.path.join(dirpath, name), ROOT).replace(os.sep, "/")
                if wanted(rel):
                    files.append(rel)
    for rel in INCLUDE_FILES:
        if os.path.exists(os.path.join(ROOT, rel)):
            files.append(rel)
    import glob
    for pattern in INCLUDE_GLOBS:
        for path in glob.glob(os.path.join(ROOT, pattern)):
            rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
            if wanted(rel):
                files.append(rel)
    return sorted(set(files))


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", ROOT, *args], check=True, capture_output=True, text=True).stdout.strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="directory to write src.tar.gz and COMMIT into")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    files = collect()
    for rel in files:
        low = rel.lower()
        if any(bad in low for bad in FORBIDDEN_IN_BUNDLE):
            print(f"build_bundle: refused {rel} (forbidden material)", file=sys.stderr)
            return 1
    head = git("rev-parse", "HEAD")
    dirty = 1 if git("status", "--porcelain", "--", *[f for f in files]) else 0
    tar_path = os.path.join(args.out, "src.tar.gz")
    with tarfile.open(tar_path, "w:gz") as tar:
        for rel in files:
            tar.add(os.path.join(ROOT, rel), arcname=rel)
    with open(os.path.join(args.out, "COMMIT"), "w", encoding="utf-8") as fh:
        fh.write(f"sha={head}\ndirty={dirty}\nsnapshot={head}\nfiles={len(files)}\n")
    size = os.path.getsize(tar_path) / 1e6
    print(f"build_bundle: {len(files)} files, {size:.1f} MB, sha={head[:7]} dirty={dirty}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
