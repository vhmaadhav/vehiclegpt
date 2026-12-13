"""Unit tests for gold/prepare_blind_sheets.py and gold/eval_gold.py.

All CSV rows constructed here are SYNTHETIC TOOLING FIXTURES written to a temp
directory — they are NOT gold data and must never be used as human evaluation rows.
"""
from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

GOLD_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = GOLD_DIR.parent
for p in (str(REPO_ROOT), str(GOLD_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_gold  # noqa: E402
import prepare_blind_sheets as pbs  # noqa: E402
from demo import pipeline  # noqa: E402
from demo.tests import helpers  # noqa: E402


def _write_authored(path: Path, rows: list[dict[str, str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=pbs.ROUND2_HEADER)
        w.writeheader()
        for r in rows:
            full = {k: "" for k in pbs.ROUND2_HEADER}
            full.update(r)
            w.writerow(full)
    return path


class GoldToolingTests(unittest.TestCase):
    def test_validate_split_merge_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            authored = _write_authored(
                tmp_path / "authored.csv",
                [
                    {
                        "question_id": "FIX-001",
                        "author_id": "fixture_author",
                        "vehicle": "ev_diag",
                        "reference_time": "2026-10-15T14:30:00Z",
                        "question_text": "FIXTURE ROW 1: daily speed 2026-10-10 to 2026-10-12",
                        "tool_family": "signal_daily_mean",
                        "expected_status": "ok",
                        "expected_signal_or_event": "speed_kmh",
                        "expected_answer_notes": "author secret note",
                    },
                    {
                        "question_id": "FIX-002",
                        "author_id": "fixture_author",
                        "vehicle": "synthetic",
                        "reference_time": "",
                        "question_text": "FIXTURE ROW 2: unrelated weather query",
                        "tool_family": "other",
                        "expected_status": "unsupported",
                        "expected_signal_or_event": "",
                        "expected_answer_notes": "must refuse",
                    },
                ],
            )

            val = pbs.validate_authored(authored)
            self.assertTrue(val["ok"])
            self.assertEqual(val["leaks"], [])

            r1_path, r2_path = pbs.split_blind_sheets(authored, tmp_path / "blind")
            r1_fields, r1_rows = pbs.read_csv_rows(r1_path)
            self.assertNotIn("tool_family", r1_fields)
            self.assertNotIn("expected_answer_notes", r1_fields)
            self.assertEqual(len(r1_rows), 2)

            def _annotate(p: Path, rev: int, labels: list[tuple[str, str]]):
                fields, rows = pbs.read_csv_rows(p)
                for row, (lbl, st) in zip(rows, labels):
                    row[f"reviewer_{rev}_label"] = lbl
                    row[f"reviewer_{rev}_status"] = st
                with p.open("w", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=fields)
                    w.writeheader()
                    w.writerows(rows)

            _annotate(r1_path, 1, [("signal_daily_mean", "ok"), ("other", "unsupported")])
            _annotate(r2_path, 2, [("signal_daily_mean", "ok"), ("find_events", "unsupported")])

            merged_path = tmp_path / "merged.csv"
            dis_path = tmp_path / "disagreements.csv"
            res = pbs.merge_reviewer_sheets(
                authored, r1_path, r2_path, merged_path, disagreements_path=dis_path, allow_small=True
            )
            self.assertEqual(res["n"], 2)
            self.assertEqual(res["disagreements"], 1)
            self.assertEqual(res["status_kappa"]["kappa"], 1.0)
            _df, dis_rows = pbs.read_csv_rows(dis_path)
            self.assertEqual(len(dis_rows), 1)
            self.assertEqual(dis_rows[0]["question_id"], "FIX-002")

    def test_validate_catches_benchmark_leakage(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            bench_qs = pbs.load_benchmark_questions(REPO_ROOT)
            self.assertTrue(bench_qs)
            leaked_text = next(iter(bench_qs.keys()))
            authored = _write_authored(
                tmp_path / "leaked.csv",
                [
                    {
                        "question_id": "FIX-LEAK-1",
                        "author_id": "fixture_author",
                        "vehicle": "synthetic",
                        "question_text": leaked_text,
                        "tool_family": "signal_daily_mean",
                        "expected_status": "ok",
                    }
                ],
            )
            val = pbs.validate_authored(authored)
            self.assertFalse(val["ok"])
            self.assertEqual(len(val["leaks"]), 1)

    def test_eval_gold_runs_pipeline_and_reports_metrics(self):
        db = helpers.demo_db()
        try:
            with tempfile.TemporaryDirectory() as td:
                tmp_path = Path(td)
                gold_csv = _write_authored(
                    tmp_path / "adjudicated.csv",
                    [
                        {
                            "question_id": "FIX-E1",
                            "author_id": "fixture_author",
                            "vehicle": "ev_diag",
                            "reference_time": "2026-10-15T14:30:00Z",
                            "question_text": "Show speed from 2026-10-10 to 2026-10-12.",
                            "tool_family": "signal_daily_mean",
                            "expected_status": "ok",
                            "expected_signal_or_event": "speed_kmh",
                            "reviewer_1_label": "signal_daily_mean",
                            "reviewer_2_label": "signal_daily_mean",
                        },
                        {
                            "question_id": "FIX-E2",
                            "author_id": "fixture_author",
                            "vehicle": "ev_diag",
                            "reference_time": "2026-10-15T14:30:00Z",
                            "question_text": "Show speed on 2026-12-25.",
                            "tool_family": "other",
                            "expected_status": "unsupported",
                            "expected_signal_or_event": "",
                            "reviewer_1_label": "other",
                            "reviewer_2_label": "other",
                        },
                    ],
                )
                pipe = pipeline.Pipeline(
                    db, use_trained_router=True, use_vss_retriever=True, enable_qsig=True, enable_cel=True
                )
                report = eval_gold.evaluate_gold_csv(gold_csv, pipe, allow_small=True)
                s = report["summary"]
                self.assertEqual(s["n"], 2)
                self.assertEqual(s["overall_passed"], 2)
                self.assertEqual(s["true_refusal_rate"], 1.0)
                self.assertEqual(s["false_refusal_rate"], 0.0)
                self.assertEqual(s["cel_pass"], "2/2")
                self.assertEqual(s["inter_annotator"]["tool_family_kappa"], 1.0)
                md = eval_gold.render_markdown_summary(report, "rules-only")
                self.assertIn("Human Gold Evaluation Summary", md)
        finally:
            helpers.cleanup()


if __name__ == "__main__":
    unittest.main()
