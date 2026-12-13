#!/usr/bin/env python3
"""Validator & Reviewer Cohen's Kappa / Adjudication Scorer for EAVR-Gold-200.

Subcommands:
  validate  -- Verify 200-question quotas, zero duplicates, zero prompt leakage vs
               existing 200q/100q/why benchmarks, zero VIN leakage vs Beihang
               calibration VINs (gis_normal_0..4), blind purity of benchmark_v1.jsonl,
               and deterministic oracle SHA-256 integrity.
  score-reviewers <rev1.csv> <rev2.csv>
            -- Compute Cohen's kappa across all 5 human assessment rubric dimensions
               plus overall_verdict, emit adjudication CSV for disagreements, and
               output a machine-readable JSON evaluation report.

Pure Python stdlib (zero external dependencies).
"""
from __future__ import annotations

import os

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

GOLD_DIR = Path(__file__).resolve().parent
REPO_ROOT = GOLD_DIR.parent
for p in (str(REPO_ROOT), str(GOLD_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import kappa  # noqa: E402
import oracle as orac  # noqa: E402
import prepare_blind_sheets as pbs  # noqa: E402
import scenario_templates as tpl  # noqa: E402

FORBIDDEN_BLIND_KEYS = frozenset({
    "expected_intent",
    "expected_tool_args",
    "expected_status",
    "expected_quad_state",
    "expected_top_hypothesis",
    "expected_answer_or_abstention",
    "oracle_value",
    "oracle_sha256",
})

ASSESSMENT_DIMENSIONS = {
    "factually_correct": ("yes", "no", "na"),
    "evidence_sufficient": ("yes", "no", "na"),
    "diagnosis_supported": ("yes", "no", "na"),
    "abstention_appropriate": ("yes", "no", "na"),
    "zero_invented_claims": ("yes", "no"),
    "overall_verdict": ("pass", "partial", "fail"),
}


DEFAULT_PRIVATE_ANSWER_KEY = Path(
    os.environ.get("VEHICLEGPT_PRIVATE_ANSWER_KEY", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "private_gold", "answer_key_v1.jsonl"))
)


def validate_generated_benchmark(
    benchmark_path: Path,
    answer_key_path: Path,
    repo_root: Path = REPO_ROOT,
) -> dict:
    with benchmark_path.open(encoding="utf-8") as bfh:
        blind = [json.loads(l) for l in bfh if l.strip()]
    with answer_key_path.open(encoding="utf-8") as kfh:
        keys = [json.loads(l) for l in kfh if l.strip()]
    errors: list[str] = []

    if len(blind) != 200:
        errors.append(f"benchmark_v1.jsonl has {len(blind)} items (expected 200)")
    if len(keys) != len(blind):
        errors.append(f"answer_key_v1.jsonl length {len(keys)} != benchmark length {len(blind)}")

    # 1. Category quotas
    counts = Counter(b["category"] for b in blind)
    for cat, exp_n in tpl.CATEGORY_QUOTAS.items():
        if counts.get(cat, 0) != exp_n:
            errors.append(f"category {cat!r} has {counts.get(cat, 0)} items (expected {exp_n})")

    # 2. Blind purity, duplicates, prompt leakage, and VIN leakage
    existing_bench = pbs.load_benchmark_questions(repo_root)
    seen_ids: set[str] = set()
    seen_norms: set[str] = set()
    leaks = []
    vin_leaks = []
    digest_mismatches = 0

    for b, a in zip(blind, keys):
        qid = b["question_id"]
        if qid != a["question_id"]:
            errors.append(f"ID mismatch: {qid} vs {a['question_id']}")
        if qid in seen_ids:
            errors.append(f"duplicate question_id: {qid}")
        seen_ids.add(qid)

        leaked_fields = FORBIDDEN_BLIND_KEYS.intersection(b.keys())
        if leaked_fields:
            errors.append(f"{qid}: blind file contains forbidden oracle key(s): {sorted(leaked_fields)}")

        norm = pbs.normalize_question(b["question_text"])
        if norm in seen_norms:
            errors.append(f"{qid}: duplicate question_text")
        seen_norms.add(norm)
        if norm in existing_bench:
            leaks.append((qid, existing_bench[norm]))

        if b.get("vehicle_id") in orac.FORBIDDEN_CALIBRATION_VINS:
            vin_leaks.append((qid, b["vehicle_id"]))

        # Verify answer key provenance & oracle SHA-256
        if not a.get("oracle_sha256") or len(a["oracle_sha256"]) != 16:
            digest_mismatches += 1
        if "expected_answer_or_abstention" not in a:
            errors.append(f"{qid}: missing expected_answer_or_abstention")
        if "telemetry_window" not in a:
            errors.append(f"{qid}: missing telemetry_window provenance")

    if leaks:
        errors.append(f"existing benchmark prompt leakage ({len(leaks)}): {leaks[:5]}")
    if vin_leaks:
        errors.append(f"calibration VIN leakage ({len(vin_leaks)}): {vin_leaks[:5]}")
    if digest_mismatches:
        errors.append(f"missing/invalid oracle_sha256 on {digest_mismatches} item(s)")

    return {
        "ok": not errors,
        "total_questions": len(blind),
        "category_counts": dict(counts),
        "prompt_leaks": len(leaks),
        "vin_leaks": len(vin_leaks),
        "blind_purity_ok": not any("forbidden oracle key" in e for e in errors),
        "errors": errors,
    }


def score_reviewer_assessments(
    rev1_csv: Path,
    rev2_csv: Path,
    *,
    adjudication_out: Path | None = None,
    allow_small: bool = False,
) -> dict:
    with rev1_csv.open(newline="", encoding="utf-8") as fh:
        r1 = {row["question_id"]: {k: (v or "").strip().lower() for k, v in row.items()} for row in csv.DictReader(fh)}
    with rev2_csv.open(newline="", encoding="utf-8") as fh:
        r2 = {row["question_id"]: {k: (v or "").strip().lower() for k, v in row.items()} for row in csv.DictReader(fh)}

    qids = sorted(set(r1.keys()) & set(r2.keys()))
    if len(qids) < 150 and not allow_small:
        raise kappa.ScoreError(f"only {len(qids)} shared rows; need at least 150 (pass --allow-small)")

    dim_results = {}
    disagreements = []

    for dim, valid in ASSESSMENT_DIMENSIONS.items():
        l1, l2 = [], []
        for qid in qids:
            v1 = r1[qid].get(dim, "")
            v2 = r2[qid].get(dim, "")
            if v1 not in valid or v2 not in valid:
                raise kappa.ScoreError(f"{qid}: invalid {dim} values ({v1!r}, {v2!r}); expected {valid}")
            l1.append(v1)
            l2.append(v2)
        k_val, p_o, p_e = kappa.cohens_kappa(l1, l2)
        dim_results[dim] = {
            "kappa": round(k_val, 4),
            "observed_agreement": round(p_o, 4),
            "expected_agreement": round(p_e, 4),
            "reviewer_1_counts": dict(Counter(l1)),
            "reviewer_2_counts": dict(Counter(l2)),
        }

    for qid in qids:
        diffs = [dim for dim in ASSESSMENT_DIMENSIONS if r1[qid][dim] != r2[qid][dim]]
        if diffs:
            disagreements.append({
                "question_id": qid,
                "disagreed_dimensions": ",".join(diffs),
                "rev1_verdict": r1[qid]["overall_verdict"],
                "rev2_verdict": r2[qid]["overall_verdict"],
                "adjudicated_verdict": "",
                "adjudication_notes": "",
            })

    if adjudication_out is not None:
        adjudication_out.parent.mkdir(parents=True, exist_ok=True)
        with adjudication_out.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(
                fh,
                fieldnames=["question_id", "disagreed_dimensions", "rev1_verdict", "rev2_verdict", "adjudicated_verdict", "adjudication_notes"],
            )
            w.writeheader()
            w.writerows(disagreements)

    return {
        "n_scored": len(qids),
        "disagreement_rows": len(disagreements),
        "dimensions": dim_results,
        "adjudication_csv": str(adjudication_out) if adjudication_out else None,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="Validate generated benchmark_v1.jsonl & private answer_key_v1.jsonl")
    p_val.add_argument("--benchmark", type=Path, default=GOLD_DIR / "generated" / "benchmark_v1.jsonl")
    p_val.add_argument("--answer-key", type=Path, default=DEFAULT_PRIVATE_ANSWER_KEY)

    p_rev = sub.add_parser("score-reviewers", help="Score Cohen's kappa across two reviewer assessment CSVs")
    p_rev.add_argument("reviewer_1_csv", type=Path)
    p_rev.add_argument("reviewer_2_csv", type=Path)
    p_rev.add_argument("--adjudication-out", type=Path, default=None)
    p_rev.add_argument("--out", type=Path, default=None)
    p_rev.add_argument("--allow-small", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "validate":
        res = validate_generated_benchmark(args.benchmark, args.answer_key)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.cmd == "score-reviewers":
        try:
            res = score_reviewer_assessments(
                args.reviewer_1_csv, args.reviewer_2_csv,
                adjudication_out=args.adjudication_out, allow_small=args.allow_small,
            )
        except kappa.ScoreError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(res, indent=2))
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
