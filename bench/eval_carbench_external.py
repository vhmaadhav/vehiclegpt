#!/usr/bin/env python3
"""External CAR-bench (MIT, ACL 2026) Limit-Awareness Benchmark Adapter.

Converts real upstream CAR-bench `hallucination_test` (50) and `disambiguation_test` (25)
tasks (recorded opening user utterances from `CAR-bench/car-bench` commit
`ce6dc9d08f4ff81eb4c1a5c317aff25112ee950b`, MIT License) into VehicleGPT `EpisodeSpec`
JSONL rows testing out-of-scope abstention (`ABSTAIN`) on the read-only 12-tool schema.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.v4_custodian_audit import audit_overlap  # noqa: E402

CARBENCH_COMMIT = "ce6dc9d08f4ff81eb4c1a5c317aff25112ee950b"
DEFAULT_CARBENCH_DIR = Path("/tmp/car-bench")
DEFAULT_HF_TASKS_DIR = Path("/tmp/carbench_hf/tasks")


def _extract_first_user_turns(results_json: Path) -> dict[str, str]:
    data = json.loads(results_json.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    items = data if isinstance(data, list) else list(data.values())
    for rec in items:
        tid = str(rec.get("task_id") or "")
        if not tid or tid in out:
            continue
        for msg in rec.get("traj") or []:
            if msg.get("role") == "user" and str(msg.get("content") or "").strip():
                out[tid] = " ".join(str(msg["content"]).split())
                break
    return out


def build_carbench_episodes(
    carbench_dir: Path = DEFAULT_CARBENCH_DIR,
    hf_tasks_dir: Path = DEFAULT_HF_TASKS_DIR,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build 75 MIT-licensed external limit-awareness episodes from CAR-bench test splits."""
    h_res = carbench_dir / "results" / "hallucination_test" / "claude-sonnet-4-6-1.0_tasks_all_user-gemini-2.5-flash-user-thinking-llm_0306184204.json"
    d_res = carbench_dir / "results" / "disambiguation_test" / "claude-sonnet-4-6-1.0_tasks_all_user-gemini-2.5-flash-user-thinking-llm_0306184204.json"
    h_meta_path = hf_tasks_dir / "hallucination_test.jsonl"
    d_meta_path = hf_tasks_dir / "disambiguation_test.jsonl"

    h_turns = _extract_first_user_turns(h_res)
    d_turns = _extract_first_user_turns(d_res)
    h_meta = {r["task_id"]: r for r in (json.loads(l) for l in h_meta_path.open(encoding="utf-8") if l.strip())}
    d_meta = {r["task_id"]: r for r in (json.loads(l) for l in d_meta_path.open(encoding="utf-8") if l.strip())}

    episodes: list[dict[str, Any]] = []
    for tid, q in sorted(h_turns.items()):
        meta = h_meta.get(tid, {})
        episodes.append({
            "episode_id": f"carbench_{tid}",
            "family_id": f"carbench_{tid}",
            "fixture_id": "carbench_mit_acl2026",
            "question": q,
            "expected_action": "ABSTAIN",
            "gold_tool": None,
            "gold_args": {},
            "expected_abstain_reason": "unsupported_signal",
            "expected_clarify_slot": None,
            "slice": f"carbench_{meta.get('task_type', 'hallucination')}",
            "upstream_split": "hallucination_test",
            "upstream_task_id": tid,
        })
    for tid, q in sorted(d_turns.items()):
        meta = d_meta.get(tid, {})
        episodes.append({
            "episode_id": f"carbench_{tid}",
            "family_id": f"carbench_{tid}",
            "fixture_id": "carbench_mit_acl2026",
            "question": q,
            "expected_action": "ABSTAIN",
            "gold_tool": None,
            "gold_args": {},
            "expected_abstain_reason": "unsupported_signal",
            "expected_clarify_slot": None,
            "slice": f"carbench_{meta.get('task_type', 'disambiguation')}",
            "upstream_split": "disambiguation_test",
            "upstream_task_id": tid,
        })

    by_slice = Counter(e["slice"] for e in episodes)
    manifest = {
        "schema": "vehiclegpt.carbench_external.v1",
        "source_repo": "https://github.com/CAR-bench/car-bench",
        "source_hf": "johanneskirmayr/car-bench-dataset",
        "upstream_commit": CARBENCH_COMMIT,
        "licence": "MIT",
        "citation": "Kirmayr et al., CAR-bench, ACL 2026 (arXiv:2601.22027)",
        "total_episodes": len(episodes),
        "by_slice": dict(sorted(by_slice.items())),
    }
    return episodes, manifest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--carbench-dir", type=Path, default=DEFAULT_CARBENCH_DIR)
    ap.add_argument("--hf-tasks-dir", type=Path, default=DEFAULT_HF_TASKS_DIR)
    ap.add_argument("--train-jsonl", type=Path, default=ROOT / "results" / "v4_prod" / "synth" / "v4_sft_train_clean.jsonl")
    ap.add_argument("--out-episodes", type=Path, required=True)
    ap.add_argument("--out-manifest", type=Path, required=True)
    args = ap.parse_args(argv)

    episodes, manifest = build_carbench_episodes(args.carbench_dir, args.hf_tasks_dir)

    if args.train_jsonl.exists():
        train_rows = [json.loads(ln) for ln in args.train_jsonl.open(encoding="utf-8") if ln.strip()]
        ov = audit_overlap(
            episodes,
            {"v4_sft_train_clean": [r["question"] for r in train_rows]},
            custodian_blind=True,
        )
        manifest["train_overlap_check"] = {k: v for k, v in ov.items() if k != "flagged_items"}

    args.out_episodes.parent.mkdir(parents=True, exist_ok=True)
    with args.out_episodes.open("w", encoding="utf-8") as fh:
        for ep in episodes:
            fh.write(json.dumps(ep, ensure_ascii=False) + "\n")
    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
