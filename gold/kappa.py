#!/usr/bin/env python3
"""Cohen's kappa between the two reviewers of the gold set.

Reads a labelled CSV (layout in gold/README.md) and reports Cohen's kappa
between reviewer_1_label and reviewer_2_label. Standard library only.

Usage:
    python3 gold/kappa.py path/to/labelled.csv
    python3 gold/kappa.py path/to/labelled.csv --allow-small
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

MIN_ROWS = 150

# The five tool families from bench/vehicle_tools.py (TOOLS). Kept as a literal
# so the scorer does not import bench code.
TOOL_FAMILIES = (
    "signal_daily_mean",
    "largest_daily_drop",
    "find_events",
    "signal_before_event",
    "compare_modes",
)
# "other" is the answer category for questions that no tool family can answer.
DEFAULT_LABELS = TOOL_FAMILIES + ("other",)

REVIEWER_COLUMNS = ("reviewer_1_label", "reviewer_2_label")
MAX_PROBLEMS_SHOWN = 20


class ScoreError(Exception):
    """An input problem. The message is shown to the user as-is."""


def load_labels(path, valid_labels, allow_small=False, min_rows=MIN_ROWS):
    """Return (labels_1, labels_2) for every row, or raise ScoreError.

    Every row must carry both reviewer labels, and each label must be in
    valid_labels. Rows with a blank label are errors, not skipped, so a
    half-finished file cannot be scored by accident.
    """
    path = Path(path)
    try:
        handle = path.open(newline="", encoding="utf-8")
    except OSError as exc:
        raise ScoreError(f"cannot open {path}: {exc}") from exc

    with handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        missing_cols = [c for c in REVIEWER_COLUMNS if c not in fields]
        if missing_cols:
            raise ScoreError(f"{path}: missing column(s) {missing_cols}")

        first, second, problems = [], [], []
        for row in reader:
            line = reader.line_num
            a = (row.get("reviewer_1_label") or "").strip()
            b = (row.get("reviewer_2_label") or "").strip()
            blank = [name for name, value in (("reviewer_1_label", a), ("reviewer_2_label", b)) if not value]
            if blank:
                problems.append(f"line {line}: missing {', '.join(blank)}")
                continue
            for value in (a, b):
                if value not in valid_labels:
                    problems.append(f"line {line}: unknown label {value!r}")
            first.append(a)
            second.append(b)

    if problems:
        shown = problems[:MAX_PROBLEMS_SHOWN]
        extra = len(problems) - len(shown)
        detail = "\n  ".join(shown)
        if extra:
            detail += f"\n  ... and {extra} more"
        raise ScoreError(f"{path}: {len(problems)} label problem(s):\n  {detail}")

    if len(first) < min_rows and not allow_small:
        raise ScoreError(
            f"{path}: only {len(first)} fully labelled rows; need at least {min_rows} "
            "(pass --allow-small to score anyway)"
        )
    if not first:
        raise ScoreError(f"{path}: no labelled rows to score")
    return first, second


def cohens_kappa(labels_1, labels_2):
    """Return (kappa, observed_agreement, expected_agreement).

    kappa = (p_o - p_e) / (1 - p_e). When p_e is 1 both reviewers used one
    identical label for every row, so kappa is 0/0; we return 1.0 because the
    reviewers agree perfectly (the same convention sklearn uses).
    """
    if len(labels_1) != len(labels_2):
        raise ScoreError("label lists differ in length")
    n = len(labels_1)
    if n == 0:
        raise ScoreError("no rows to score")
    p_o = sum(1 for a, b in zip(labels_1, labels_2) if a == b) / n
    count_1 = Counter(labels_1)
    count_2 = Counter(labels_2)
    p_e = sum((count_1[k] / n) * (count_2[k] / n) for k in set(count_1) | set(count_2))
    if abs(1.0 - p_e) < 1e-12:
        return 1.0, p_o, p_e
    return (p_o - p_e) / (1.0 - p_e), p_o, p_e


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Cohen's kappa between reviewer_1_label and reviewer_2_label."
    )
    parser.add_argument("csv_path", type=Path, help="labelled CSV (see gold/README.md)")
    parser.add_argument(
        "--allow-small",
        action="store_true",
        help=f"score even when there are fewer than {MIN_ROWS} labelled rows",
    )
    parser.add_argument(
        "--labels",
        help="comma-separated valid labels (default: the five tool families plus 'other')",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.labels:
        valid = tuple(x.strip() for x in args.labels.split(",") if x.strip())
    else:
        valid = DEFAULT_LABELS

    try:
        labels_1, labels_2 = load_labels(args.csv_path, valid, allow_small=args.allow_small)
        kappa, p_o, p_e = cohens_kappa(labels_1, labels_2)
    except ScoreError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    n = len(labels_1)
    agree = sum(1 for a, b in zip(labels_1, labels_2) if a == b)
    width = max(len(k) for k in valid)
    counts_1 = Counter(labels_1)
    counts_2 = Counter(labels_2)

    print(f"rows used: {n}")
    if n < MIN_ROWS:
        print(
            f"warning: only {n} rows (target is {MIN_ROWS}+); "
            "this kappa is not a gold-set figure"
        )
    print(f"observed agreement: {p_o:.3f} ({agree}/{n})")
    print(f"expected agreement: {p_e:.3f}")
    print("per-label counts:")
    print(f"  {'label':<{width}}  reviewer_1  reviewer_2")
    for label in sorted(set(valid) | set(counts_1) | set(counts_2)):
        print(f"  {label:<{width}}  {counts_1[label]:>10}  {counts_2[label]:>10}")
    print(f"kappa: {kappa:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
