#!/usr/bin/env python3
"""Human Gold Set blinding, leakage-check, merge, and adjudication tooling.

Strictly tooling only — never generates questions or answers. Pure Python stdlib.

Subcommands:
  validate <authored.csv>
      Check schema, unique IDs/questions, zero overlap with data/queries.jsonl and
      data/stress_100.jsonl, and quota coverage across the 9 tool families + other.
  split <authored.csv> --out-dir <dir>
      Write blinded reviewer_1_blind.csv and reviewer_2_blind.csv with author labels
      and notes stripped so both reviewers annotate independently.
  merge <authored.csv> <reviewer_1_blind.csv> <reviewer_2_blind.csv> --out <merged.csv>
      Combine independent reviewer labels, report Cohen's kappa (tool_family & status),
      and optionally emit disagreements.csv for adjudication.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

GOLD_DIR = Path(__file__).resolve().parent
REPO_ROOT = GOLD_DIR.parent
if str(GOLD_DIR) not in sys.path:
    sys.path.insert(0, str(GOLD_DIR))

import kappa  # noqa: E402

ROUND2_LABELS = (
    "signal_daily_mean",
    "largest_daily_drop",
    "find_events",
    "signal_before_event",
    "compare_modes",
    "explain_change",
    "pre_event_replay",
    "list_anomalies",
    "trip_summary",
    "other",
)

VALID_STATUSES = (
    "ok",
    "partial_coverage",
    "no_events",
    "outside_retention",
    "signal_unavailable",
    "ambiguous",
    "unsupported",
)

VALID_VEHICLES = ("synthetic", "ev_diag", "mach_e")

ROUND2_HEADER = [
    "question_id",
    "author_id",
    "vehicle",
    "reference_time",
    "question_text",
    "tool_family",
    "expected_status",
    "expected_signal_or_event",
    "expected_answer_notes",
    "reviewer_1_label",
    "reviewer_1_status",
    "reviewer_2_label",
    "reviewer_2_status",
    "reviewer_notes",
]

QUOTA_TARGETS = {
    "signal_daily_mean": 25,
    "largest_daily_drop": 15,
    "find_events": 20,
    "signal_before_event": 20,
    "compare_modes": 15,
    "explain_change": 20,
    "pre_event_replay": 15,
    "list_anomalies": 15,
    "trip_summary": 15,
    "other": 40,
}

_WS_PUNCT_RE = re.compile(r"[^a-z0-9]+")


def normalize_question(text: str) -> str:
    return _WS_PUNCT_RE.sub(" ", (text or "").lower()).strip()


def load_benchmark_questions(repo_root: Path = REPO_ROOT) -> dict[str, str]:
    """Return {normalized_question: source_name} from existing repo benchmarks."""
    seen: dict[str, str] = {}
    for rel in ("data/queries.jsonl", "data/stress_100.jsonl", "data/why_queries.jsonl"):
        p = repo_root / rel
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                q = obj.get("question", "")
                norm = normalize_question(q)
                if norm:
                    seen[norm] = f"{rel}:{obj.get('id', '?')}"
    return seen


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames or [])
        rows = [{k: (v or "").strip() for k, v in row.items()} for row in reader]
    return fields, rows


def validate_authored(path: Path, repo_root: Path = REPO_ROOT, strict_quota: bool = False) -> dict:
    fields, rows = read_csv_rows(path)
    required = ("question_id", "author_id", "question_text")
    missing_cols = [c for c in required if c not in fields]
    errors: list[str] = []
    if missing_cols:
        errors.append(f"missing required column(s): {missing_cols}")
        return {"ok": False, "n": len(rows), "errors": errors, "leaks": [], "counts": {}}

    bench_qs = load_benchmark_questions(repo_root)
    seen_ids: set[str] = set()
    seen_qs: dict[str, str] = {}
    leaks: list[tuple[str, str]] = []
    fam_counts: Counter[str] = Counter()
    veh_counts: Counter[str] = Counter()

    for idx, row in enumerate(rows, start=2):
        qid = row["question_id"]
        qtxt = row["question_text"]
        if not qid:
            errors.append(f"line {idx}: blank question_id")
        elif qid in seen_ids:
            errors.append(f"line {idx}: duplicate question_id {qid!r}")
        else:
            seen_ids.add(qid)

        if not row["author_id"]:
            errors.append(f"line {idx} ({qid}): blank author_id")
        if not qtxt:
            errors.append(f"line {idx} ({qid}): blank question_text")
        else:
            norm = normalize_question(qtxt)
            if norm in seen_qs:
                errors.append(f"line {idx} ({qid}): duplicate question_text (matches {seen_qs[norm]})")
            else:
                seen_qs[norm] = qid
            if norm in bench_qs:
                leaks.append((qid, bench_qs[norm]))

        veh = row.get("vehicle") or "synthetic"
        if veh not in VALID_VEHICLES:
            errors.append(f"line {idx} ({qid}): invalid vehicle {veh!r}")
        else:
            veh_counts[veh] += 1

        fam = row.get("tool_family", "")
        if fam:
            if fam not in ROUND2_LABELS:
                errors.append(f"line {idx} ({qid}): invalid tool_family {fam!r}")
            else:
                fam_counts[fam] += 1

        st = row.get("expected_status", "")
        if st and st not in VALID_STATUSES:
            errors.append(f"line {idx} ({qid}): invalid expected_status {st!r}")

    if leaks:
        errors.append(f"benchmark leakage detected on {len(leaks)} row(s): {leaks[:5]}")
    if strict_quota and len(rows) < 150:
        errors.append(f"only {len(rows)} rows; minimum target is 150 (recommended 200)")

    return {
        "ok": not errors,
        "n": len(rows),
        "errors": errors,
        "leaks": leaks,
        "family_counts": dict(fam_counts),
        "vehicle_counts": dict(veh_counts),
    }


def split_blind_sheets(authored_path: Path, out_dir: Path) -> tuple[Path, Path]:
    _fields, rows = read_csv_rows(authored_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for reviewer_num in (1, 2):
        label_col = f"reviewer_{reviewer_num}_label"
        status_col = f"reviewer_{reviewer_num}_status"
        out_path = out_dir / f"reviewer_{reviewer_num}_blind.csv"
        header = [
            "question_id",
            "vehicle",
            "reference_time",
            "question_text",
            label_col,
            status_col,
            f"reviewer_{reviewer_num}_notes",
        ]
        with out_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            for row in rows:
                w.writerow([
                    row["question_id"],
                    row.get("vehicle") or "synthetic",
                    row.get("reference_time", ""),
                    row["question_text"],
                    "",
                    "",
                    "",
                ])
        paths.append(out_path)
    return paths[0], paths[1]


def merge_reviewer_sheets(
    authored_path: Path,
    rev1_path: Path,
    rev2_path: Path,
    out_path: Path,
    disagreements_path: Path | None = None,
    allow_small: bool = False,
) -> dict:
    _af, authored_rows = read_csv_rows(authored_path)
    _f1, r1_rows = read_csv_rows(rev1_path)
    _f2, r2_rows = read_csv_rows(rev2_path)

    r1_map = {r["question_id"]: r for r in r1_rows}
    r2_map = {r["question_id"]: r for r in r2_rows}

    merged_rows: list[dict[str, str]] = []
    disagreements: list[dict[str, str]] = []
    s1_list: list[str] = []
    s2_list: list[str] = []

    for row in authored_rows:
        qid = row["question_id"]
        if qid not in r1_map or qid not in r2_map:
            raise kappa.ScoreError(f"question_id {qid!r} missing from one or both reviewer files")
        r1 = r1_map[qid]
        r2 = r2_map[qid]
        l1 = r1.get("reviewer_1_label", "")
        l2 = r2.get("reviewer_2_label", "")
        s1 = r1.get("reviewer_1_status", "")
        s2 = r2.get("reviewer_2_status", "")
        notes_parts = []
        if r1.get("reviewer_1_notes"):
            notes_parts.append(f"R1: {r1['reviewer_1_notes']}")
        if r2.get("reviewer_2_notes"):
            notes_parts.append(f"R2: {r2['reviewer_2_notes']}")

        agreed_label = l1 if (l1 and l1 == l2) else row.get("tool_family", "")
        agreed_status = s1 if (s1 and s1 == s2) else row.get("expected_status", "")

        merged = {
            "question_id": qid,
            "author_id": row.get("author_id", ""),
            "vehicle": row.get("vehicle") or "synthetic",
            "reference_time": row.get("reference_time", ""),
            "question_text": row["question_text"],
            "tool_family": agreed_label,
            "expected_status": agreed_status,
            "expected_signal_or_event": row.get("expected_signal_or_event", ""),
            "expected_answer_notes": row.get("expected_answer_notes", ""),
            "reviewer_1_label": l1,
            "reviewer_1_status": s1,
            "reviewer_2_label": l2,
            "reviewer_2_status": s2,
            "reviewer_notes": " | ".join(notes_parts),
        }
        merged_rows.append(merged)
        if l1 != l2 or (s1 and s2 and s1 != s2):
            disagreements.append(merged)
        if s1 and s2:
            s1_list.append(s1)
            s2_list.append(s2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=ROUND2_HEADER)
        w.writeheader()
        w.writerows(merged_rows)

    if disagreements_path is not None:
        disagreements_path.parent.mkdir(parents=True, exist_ok=True)
        with disagreements_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=ROUND2_HEADER)
            w.writeheader()
            w.writerows(disagreements)

    l1_list, l2_list = kappa.load_labels(out_path, ROUND2_LABELS, allow_small=allow_small)
    k_fam, po_fam, pe_fam = kappa.cohens_kappa(l1_list, l2_list)

    status_kappa = None
    if len(s1_list) == len(merged_rows) and merged_rows:
        for st in s1_list + s2_list:
            if st not in VALID_STATUSES:
                raise kappa.ScoreError(f"unknown status label {st!r}")
        ks, pos, pes = kappa.cohens_kappa(s1_list, s2_list)
        status_kappa = {"kappa": round(ks, 4), "p_o": round(pos, 4), "p_e": round(pes, 4)}

    return {
        "n": len(merged_rows),
        "disagreements": len(disagreements),
        "tool_family_kappa": {"kappa": round(k_fam, 4), "p_o": round(po_fam, 4), "p_e": round(pe_fam, 4)},
        "status_kappa": status_kappa,
        "out": str(out_path),
        "disagreements_csv": str(disagreements_path) if disagreements_path else None,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="Validate authored gold CSV & check benchmark leakage")
    p_val.add_argument("authored_csv", type=Path)
    p_val.add_argument("--strict-quota", action="store_true")

    p_spl = sub.add_parser("split", help="Generate blinded reviewer_1 and reviewer_2 CSVs")
    p_spl.add_argument("authored_csv", type=Path)
    p_spl.add_argument("--out-dir", type=Path, required=True)

    p_mrg = sub.add_parser("merge", help="Merge blinded reviewer sheets and compute Cohen's kappa")
    p_mrg.add_argument("authored_csv", type=Path)
    p_mrg.add_argument("reviewer_1_csv", type=Path)
    p_mrg.add_argument("reviewer_2_csv", type=Path)
    p_mrg.add_argument("--out", type=Path, required=True)
    p_mrg.add_argument("--disagreements", type=Path, default=None)
    p_mrg.add_argument("--allow-small", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "validate":
        res = validate_authored(args.authored_csv, strict_quota=args.strict_quota)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.cmd == "split":
        res = validate_authored(args.authored_csv)
        if not res["ok"]:
            print("Validation failed:", json.dumps(res["errors"], indent=2), file=sys.stderr)
            return 1
        p1, p2 = split_blind_sheets(args.authored_csv, args.out_dir)
        print(f"Wrote blinded sheets:\n  {p1}\n  {p2}")
        return 0
    if args.cmd == "merge":
        try:
            res = merge_reviewer_sheets(
                args.authored_csv,
                args.reviewer_1_csv,
                args.reviewer_2_csv,
                args.out,
                disagreements_path=args.disagreements,
                allow_small=args.allow_small,
            )
        except kappa.ScoreError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(res, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
