"""Unit tests for gold/kappa.py.

The CSV files in these tests are SYNTHETIC FIXTURES that exercise the scorer.
They are NOT gold data. They are written to pytest's temp directory, and their
question text says so. Never copy them into gold/ or use them as questions or
answers.
"""
import csv
import sys
from pathlib import Path

import pytest

GOLD_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOLD_DIR))

import kappa  # noqa: E402
from kappa import DEFAULT_LABELS, ScoreError, cohens_kappa, load_labels, main  # noqa: E402

HEADER = [
    "question_id",
    "author_id",
    "question_text",
    "tool_family",
    "expected_answer_notes",
    "reviewer_1_label",
    "reviewer_2_label",
    "reviewer_notes",
]


def write_fixture(tmp_path, name, pairs):
    """Write a synthetic fixture CSV. pairs is a list of (label_1, label_2)."""
    path = tmp_path / name
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        for i, (a, b) in enumerate(pairs, start=1):
            writer.writerow(
                [f"FIX-{i:03d}", "fixture", "SYNTHETIC FIXTURE ROW, NOT GOLD DATA", "", "", a, b, ""]
            )
    return path


def cycle_pairs(n):
    """n rows where both reviewers always pick the same label (perfect agreement)."""
    labels = list(DEFAULT_LABELS)
    return [(labels[i % len(labels)], labels[i % len(labels)]) for i in range(n)]


# Hand-computed case (10 rows):
#   row:        1  2  3  4  5  6  7  8  9  10
#   reviewer 1: A  A  A  A  B  B  B  C  C  C
#   reviewer 2: A  A  A  B  B  B  C  C  C  C
# Agreements: rows 1,2,3,5,6,8,9,10 = 8, so p_o = 8/10 = 0.80.
# Reviewer 1 counts: A=4, B=3, C=3. Reviewer 2 counts: A=3, B=3, C=4.
# p_e = (4*3 + 3*3 + 3*4) / 10^2 = (12 + 9 + 12) / 100 = 0.33.
# kappa = (p_o - p_e) / (1 - p_e) = (0.80 - 0.33) / (1 - 0.33) = 0.47 / 0.67
#       = 0.7014925... which prints as 0.701.
HAND_PAIRS = [
    ("A", "A"),
    ("A", "A"),
    ("A", "A"),
    ("A", "B"),
    ("B", "B"),
    ("B", "B"),
    ("B", "C"),
    ("C", "C"),
    ("C", "C"),
    ("C", "C"),
]
HAND_LABELS = ("A", "B", "C")


def test_perfect_agreement_gives_kappa_one(tmp_path, capsys):
    kappa_value, p_o, p_e = cohens_kappa(["A", "B", "C", "A"], ["A", "B", "C", "A"])
    assert kappa_value == pytest.approx(1.0)
    assert p_o == pytest.approx(1.0)

    path = write_fixture(tmp_path, "kappa_fixture_perfect.csv", cycle_pairs(150))
    assert main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "rows used: 150" in out
    assert "kappa: 1.000" in out


def test_all_same_label_is_kappa_one_not_a_division_error():
    # Every row is "other" for both reviewers: p_e = 1, so kappa is 0/0.
    kappa_value, _, p_e = cohens_kappa(["other"] * 5, ["other"] * 5)
    assert p_e == pytest.approx(1.0)
    assert kappa_value == 1.0


def test_hand_computed_case_matches_arithmetic(tmp_path, capsys):
    expected = 0.47 / 0.67  # see the arithmetic in the comment above HAND_PAIRS
    labels_1 = [a for a, _ in HAND_PAIRS]
    labels_2 = [b for _, b in HAND_PAIRS]
    kappa_value, p_o, p_e = cohens_kappa(labels_1, labels_2)
    assert p_o == pytest.approx(0.80)
    assert p_e == pytest.approx(0.33)
    assert kappa_value == pytest.approx(expected)

    # The same case through the CLI, with the labels passed explicitly.
    path = write_fixture(tmp_path, "kappa_fixture_hand.csv", HAND_PAIRS)
    assert main([str(path), "--allow-small", "--labels", ",".join(HAND_LABELS)]) == 0
    out = capsys.readouterr().out
    assert "kappa: 0.701" in out
    assert "observed agreement: 0.800 (8/10)" in out
    assert "expected agreement: 0.330" in out


def test_missing_label_is_rejected(tmp_path):
    pairs = cycle_pairs(150)
    pairs[42] = (pairs[42][0], "")  # reviewer 2 left row 43 blank
    path = write_fixture(tmp_path, "kappa_fixture_missing.csv", pairs)
    # Data row index 42 sits on file line 44 (line 1 is the header).
    with pytest.raises(ScoreError, match="line 44: missing reviewer_2_label"):
        load_labels(path, DEFAULT_LABELS)
    assert main([str(path)]) == 1


def test_missing_label_is_rejected_even_with_allow_small(tmp_path, capsys):
    path = write_fixture(tmp_path, "kappa_fixture_missing_small.csv", [("other", "")] * 3)
    assert main([str(path), "--allow-small"]) == 1
    assert "missing reviewer_2_label" in capsys.readouterr().err


def test_unknown_label_is_rejected(tmp_path, capsys):
    pairs = cycle_pairs(150)
    pairs[0] = ("not_a_family", pairs[0][1])
    path = write_fixture(tmp_path, "kappa_fixture_unknown.csv", pairs)
    assert main([str(path)]) == 1
    err = capsys.readouterr().err
    assert "unknown label 'not_a_family'" in err


def test_too_few_rows_rejected_without_flag(tmp_path, capsys):
    path = write_fixture(tmp_path, "kappa_fixture_small.csv", HAND_PAIRS)
    assert main([str(path), "--labels", ",".join(HAND_LABELS)]) == 1
    assert "only 10 fully labelled rows" in capsys.readouterr().err


def test_too_few_rows_scored_with_allow_small(tmp_path, capsys):
    path = write_fixture(tmp_path, "kappa_fixture_small_ok.csv", HAND_PAIRS)
    assert main([str(path), "--allow-small", "--labels", ",".join(HAND_LABELS)]) == 0
    out = capsys.readouterr().out
    assert "kappa: 0.701" in out
    assert "warning: only 10 rows" in out


def test_exactly_150_rows_is_accepted(tmp_path):
    path = write_fixture(tmp_path, "kappa_fixture_150.csv", cycle_pairs(150))
    labels_1, labels_2 = load_labels(path, DEFAULT_LABELS)
    assert len(labels_1) == 150 == len(labels_2)


def test_149_rows_is_rejected(tmp_path):
    path = write_fixture(tmp_path, "kappa_fixture_149.csv", cycle_pairs(149))
    with pytest.raises(ScoreError, match="only 149 fully labelled rows"):
        load_labels(path, DEFAULT_LABELS)


def test_missing_reviewer_column_is_rejected(tmp_path, capsys):
    path = tmp_path / "kappa_fixture_nocol.csv"
    path.write_text("question_id,reviewer_1_label\nFIX-001,other\n", encoding="utf-8")
    assert main([str(path), "--allow-small"]) == 1
    assert "missing column(s) ['reviewer_2_label']" in capsys.readouterr().err


def test_header_only_template_has_no_rows_to_score(capsys):
    template = GOLD_DIR / "template.csv"
    assert main([str(template)]) == 1
    assert "only 0 fully labelled rows" in capsys.readouterr().err
    assert main([str(template), "--allow-small"]) == 1
    assert "no labelled rows to score" in capsys.readouterr().err


def test_kappa_module_imports_only_stdlib():
    # The scorer must stay standard-library only.
    imported = set()
    for line in Path(kappa.__file__).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith(("import ", "from ")):
            imported.add(stripped.split()[1].split(".")[0])
    assert imported <= {"__future__", "argparse", "csv", "sys", "collections", "pathlib"}
