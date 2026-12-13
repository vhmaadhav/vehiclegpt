#!/usr/bin/env python3
"""Freeze & verify SHA-256 hashes of all evaluation oracles, scorers, prompts, and optional GGUF.

Usage:
  python3 -m bench.freeze_eval_spec --out docs/r2/EVAL_FREEZE_MANIFEST.json [--model /path/to.gguf]
  python3 -m bench.freeze_eval_spec --verify docs/r2/EVAL_FREEZE_MANIFEST.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_TRACKED = [
    "scenarios/make_oracles.py",
    "scenarios/oracle_check.py",
    "demo/brief5/verdict.py",
    "demo/brief5/oracle.json",
    "bench/independent_crosscheck_20.py",
    "bench/eval_fast_call_accuracy.py",
    "bench/eval_grammar_ablation.py",
    "bench/eval_voice_ood.py",
    "bench/render_spoken_ood.py",
    "bench/ood_r2/ood_v1.jsonl",
    "bench/ood_r2/ood_v1_spoken_en.jsonl",
    "bench/pi5_canonical_run.py",
    "bench/pi5_canonical_summary.py",
    "bench/run_manifest.py",
    "docs/r2/MODEL_SHIP_DECISION.md",
    "bench/heldout_r2/score_v2.py",
    "bench/heldout_r2/SCORER_V2_SPEC.md",
    "bench/heldout_r2/data/questions.jsonl",
    "bench/heldout_r2/data/overlap_report.json",
    "bench/heldout_r2/rubric.json",
    "tests/test_drivesafe_redteam.py",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def build_manifest(model_path: str | None = None) -> dict[str, Any]:
    files: dict[str, dict[str, Any]] = {}
    rels = list(DEFAULT_TRACKED)
    oracle_dir = ROOT / "scenarios" / "oracles"
    if oracle_dir.exists():
        for p in sorted(oracle_dir.glob("*.json")):
            rels.append(str(p.relative_to(ROOT)))
    for rel in sorted(set(rels)):
        p = ROOT / rel
        if p.exists():
            files[rel] = {"sha256": _sha256(p), "bytes": p.stat().st_size}
    manifest: dict[str, Any] = {
        "schema": "vehiclegpt.eval_freeze.v1",
        "frozen_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "file_count": len(files),
        "files": files,
    }
    if model_path:
        mp = Path(model_path)
        manifest["model"] = {"name": mp.name, "sha256": _sha256(mp), "bytes": mp.stat().st_size}
    return manifest


def verify_manifest(manifest_path: Path) -> tuple[bool, list[str]]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    for rel, meta in (data.get("files") or {}).items():
        p = ROOT / rel
        if not p.exists():
            errors.append(f"MISSING: {rel}")
            continue
        actual = _sha256(p)
        if actual != meta["sha256"]:
            errors.append(f"DRIFT: {rel} expected {meta['sha256'][:12]} got {actual[:12]}")
    return (len(errors) == 0), errors


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None, help="Write freeze manifest JSON to this path")
    ap.add_argument("--verify", default=None, help="Verify an existing freeze manifest JSON")
    ap.add_argument("--model", default=None, help="Optional GGUF model path to include in manifest")
    args = ap.parse_args(argv)
    if args.verify:
        ok, errs = verify_manifest(Path(args.verify))
        if ok:
            print(f"FREEZE VERIFY PASS: {args.verify}")
            return 0
        for e in errs:
            print(f"FREEZE VERIFY FAIL: {e}", file=sys.stderr)
        return 1
    manifest = build_manifest(model_path=args.model)
    txt = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt, encoding="utf-8")
        print(f"Wrote freeze manifest ({manifest['file_count']} files) to {out_p}")
    else:
        print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
