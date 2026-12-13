"""Freeze and verify the held-out R2 benchmark.

  python3 bench/heldout_r2/verify_freeze.py --write     write MANIFEST.json (refuses to overwrite)
  python3 bench/heldout_r2/verify_freeze.py             verify every hash in MANIFEST.json

Checks: SHA-256 of questions, rubric and telemetry (samples, events) must match when present.
Private or held-back files (answer key, ground truth, 50-item split key) report
"absent (private/held back)" when missing and must match when present. Product files changed
since the freeze are listed under "info" and never fail the check; the frozen A1 product commit
(2aa00e8) stays recorded in the manifest.
Exit 0 when no bench or present-private file differs, 1 otherwise.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import run_on_pi  # noqa: E402  (only for sha256_file, product_meta, PROMPT_FILES)

MANIFEST = os.path.join(HERE, "MANIFEST.json")
FROZEN_COMMIT = "2aa00e8"
FILES = {
    "questions": "data/questions.jsonl",
    "answer_key": "data/private/answer_key.jsonl",
    "telemetry_samples": "data/samples.csv",
    "telemetry_events": "data/events.csv",
    "telemetry_ground_truth": "data/ground_truth.json",
    "rubric": "rubric.json",
    "split_sample_key": "data/private/sample_key.json",
}
# Files that are private or held back until the human raters finish: absent is reported, not failed.
PRIVATE_OR_HELD_BACK = {"answer_key", "telemetry_ground_truth", "split_sample_key"}


def _hash_all() -> dict:
    out = {}
    for name, rel in FILES.items():
        out[name] = {"path": rel, "sha256": run_on_pi.sha256_file(os.path.join(HERE, rel))}
    return out


def write() -> int:
    if os.path.exists(MANIFEST):
        print("MANIFEST.json exists; delete it first to re-freeze", file=sys.stderr)
        return 2
    meta = run_on_pi.product_meta(REPO)
    if not (meta["product_commit"] or "").startswith(FROZEN_COMMIT):
        print(f"product HEAD is {meta['product_commit']}, expected {FROZEN_COMMIT}", file=sys.stderr)
        return 2
    manifest = {
        "benchmark": "VehicleGPT Round 2 held-out product benchmark (R2-H)",
        "frozen_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "product_commit": FROZEN_COMMIT,
        "product_commit_at_freeze": meta["product_commit"],
        "product_dirty_files_at_freeze": meta["product_dirty_files"],
        "prompt_file_sha256": meta["prompt_file_sha256"],
        "files": _hash_all(),
        "store_builder": "bench/heldout_r2/build_store.py (store SHA-256 in run meta)",
        "rules": ["Freeze, then evaluate once per model build.",
                  "Never tune prompts, routes or rules on this set.",
                  "Agents may not write or edit gold or held-out questions."],
    }
    with open(MANIFEST, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    print(json.dumps({"written": MANIFEST, "files": len(manifest["files"])}))
    return 0


def verify() -> int:
    """Bench integrity fails the check; private/held-back files are reported, never failed when
    absent; product changes since the freeze are information only."""
    with open(MANIFEST, encoding="utf-8") as fh:
        man = json.load(fh)
    problems, absent, matched = [], [], []
    for name, rec in man["files"].items():
        path = os.path.join(HERE, rec["path"])
        if not os.path.exists(path):
            if name in PRIVATE_OR_HELD_BACK:
                absent.append(f"{name} ({rec['path']}): absent (private/held back)")
            else:
                problems.append(f"{name}: missing bench file {rec['path']}")
            continue
        if run_on_pi.sha256_file(path) != rec["sha256"]:
            problems.append(f"{name}: hash changed")
        else:
            matched.append(name)

    meta = run_on_pi.product_meta(REPO)
    changed_prompt = sorted(p for p, h in man["prompt_file_sha256"].items()
                            if meta["prompt_file_sha256"].get(p) != h)
    new_dirty = sorted(set(meta["product_dirty_files"]) - set(man["product_dirty_files_at_freeze"]))
    product_changed = sorted(set(changed_prompt) | set(new_dirty))
    info = {
        "product_commit_frozen": man["product_commit"],
        "product_commit_head": meta["product_commit"],
        "product_files_changed_since_freeze": product_changed,
        "note": "product changes are information only: the A1 run's commit is the frozen one",
    }
    print(json.dumps({"manifest": MANIFEST, "frozen_utc": man["frozen_utc"],
                      "product_commit": man["product_commit"], "ok": not problems,
                      "problems": problems, "bench_matched": matched, "absent": absent,
                      "info": info}, indent=1))
    return 0 if not problems else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    return write() if args.write else verify()


if __name__ == "__main__":
    raise SystemExit(main())
