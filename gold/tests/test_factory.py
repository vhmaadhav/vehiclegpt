"""Unit tests for the Automated Gold Benchmark Factory (gold/generate_benchmark.py & validate_benchmark.py)."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

GOLD_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = GOLD_DIR.parent
for p in (str(REPO_ROOT), str(GOLD_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import validate_benchmark as vb  # noqa: E402


class AutomatedGoldFactoryTests(unittest.TestCase):
    def test_generated_v1_passes_full_integrity_and_leakage_validation(self):
        gen_dir = GOLD_DIR / "generated"
        self.assertFalse(
            (gen_dir / "answer_key_v1.jsonl").exists(),
            "answer_key_v1.jsonl must stay private outside git!",
        )
        ak_path = vb.DEFAULT_PRIVATE_ANSWER_KEY
        if not ak_path.exists():
            self.skipTest("private answer_key_v1.jsonl not present in this checkout")
        res = vb.validate_generated_benchmark(gen_dir / "benchmark_v1.jsonl", ak_path)
        self.assertTrue(res["ok"], f"validation failed: {res['errors']}")
        self.assertEqual(res["total_questions"], 200)
        self.assertEqual(res["prompt_leaks"], 0)
        self.assertEqual(res["vin_leaks"], 0)
        self.assertTrue(res["blind_purity_ok"])

    def test_validator_rejects_blind_oracle_leak(self):
        ak_path = vb.DEFAULT_PRIVATE_ANSWER_KEY
        if not ak_path.exists():
            self.skipTest("private answer_key_v1.jsonl not present in this checkout")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            gen_dir = GOLD_DIR / "generated"
            with (gen_dir / "benchmark_v1.jsonl").open(encoding="utf-8") as fh:
                blind = [json.loads(l) for l in fh if l.strip()]
            blind[0]["expected_intent"] = "LEAKED_ORACLE_FIELD"
            b_path = tmp / "bad_blind.jsonl"
            with b_path.open("w", encoding="utf-8") as fh:
                for row in blind:
                    fh.write(json.dumps(row) + "\n")
            res = vb.validate_generated_benchmark(b_path, ak_path)
            self.assertFalse(res["ok"])
            self.assertFalse(res["blind_purity_ok"])

    def test_score_reviewers_computes_kappa_and_adjudication_csv(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            header = [
                "question_id", "category", "vehicle_id", "question_text", "system_response_summary",
                "factually_correct", "evidence_sufficient", "diagnosis_supported",
                "abstention_appropriate", "zero_invented_claims", "overall_verdict", "reviewer_notes",
            ]
            r1 = tmp / "r1.csv"
            r2 = tmp / "r2.csv"
            adj = tmp / "adj.csv"
            rows1 = [
                ["Q1", "c", "v", "q", "s", "yes", "yes", "yes", "na", "yes", "pass", ""],
                ["Q2", "c", "v", "q", "s", "yes", "yes", "no", "na", "yes", "partial", ""],
                ["Q3", "c", "v", "q", "s", "no", "no", "no", "no", "no", "fail", ""],
            ]
            rows2 = [
                ["Q1", "c", "v", "q", "s", "yes", "yes", "yes", "na", "yes", "pass", ""],
                ["Q2", "c", "v", "q", "s", "yes", "no", "no", "na", "yes", "partial", ""],
                ["Q3", "c", "v", "q", "s", "no", "no", "no", "no", "no", "fail", ""],
            ]
            for p, rs in ((r1, rows1), (r2, rows2)):
                with p.open("w", newline="", encoding="utf-8") as fh:
                    w = csv.writer(fh)
                    w.writerow(header)
                    w.writerows(rs)
            res = vb.score_reviewer_assessments(r1, r2, adjudication_out=adj, allow_small=True)
            self.assertEqual(res["n_scored"], 3)
            self.assertEqual(res["disagreement_rows"], 1)
            self.assertEqual(res["dimensions"]["overall_verdict"]["kappa"], 1.0)
            self.assertTrue(adj.exists())


if __name__ == "__main__":
    unittest.main()
