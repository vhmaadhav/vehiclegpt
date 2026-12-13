"""Unit tests for the read-only NHTSA 55% ceiling audit and Pi 5 denominator table."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from bench.audit_nhtsa_55pct import (
    DEFAULT_V4_DIR,
    build_diagnosis_report,
    clopper_pearson_upper,
)


class TestNhtsa55PctDiagnosis(unittest.TestCase):
    def test_clopper_pearson_upper_known_bounds(self) -> None:
        # 0 errors in 75 trials at 95% one-sided (alpha=0.05): 1 - 0.05^(1/75) ~= 0.039159
        ub_75 = clopper_pearson_upper(0, 75, alpha=0.05)
        self.assertIsNotNone(ub_75)
        self.assertAlmostEqual(ub_75, 0.039159, places=4)

        # 0 errors in 368 trials at 97.5% one-sided (alpha=0.025): <= 0.01
        ub_368 = clopper_pearson_upper(0, 368, alpha=0.025)
        self.assertIsNotNone(ub_368)
        self.assertLessEqual(ub_368, 0.01)

        self.assertIsNone(clopper_pearson_upper(0, 0, alpha=0.05))
        self.assertEqual(clopper_pearson_upper(5, 5, alpha=0.05), 1.0)

    def test_controls_and_structural_defects(self) -> None:
        report, md = build_diagnosis_report(DEFAULT_V4_DIR)
        self.assertEqual(report["schema"], "vehiclegpt.nhtsa_55pct_diagnosis.v1")
        self.assertEqual(report["total_episodes"], 80)

        by_name = {c["name"]: c for c in report["controls"]}
        self.assertEqual(by_name["always_abstain_unsupported_signal"]["exact_count"], 40)
        self.assertEqual(by_name["always_abstain_unsupported_signal"]["silent_wrong_count"], 0)
        self.assertEqual(by_name["always_clarify_date_window"]["exact_count"], 20)
        self.assertEqual(by_name["always_clarify_date_window"]["silent_wrong_count"], 0)
        self.assertEqual(by_name["always_answer_list_dtcs"]["exact_count"], 0)
        self.assertEqual(by_name["always_answer_list_dtcs"]["silent_wrong_count"], 80)
        self.assertEqual(by_name["raw_jsonl_target"]["exact_count"], 60)
        self.assertEqual(by_name["raw_jsonl_target"]["answer_exact_count"], 0)
        self.assertEqual(by_name["oracle_best_valid_fastcall"]["exact_count"], 60)
        self.assertEqual(by_name["oracle_best_valid_fastcall"]["answer_exact_count"], 0)
        self.assertEqual(by_name["oracle_best_valid_fastcall"]["by_slice"]["nhtsa_ood_grounded"]["silent_wrong_count"], 20)

        grounded = report["structural_defects"]["grounded"]
        self.assertEqual(grounded["non_fastcall_tool_count"], 4)
        self.assertEqual(grounded["gold_arg_day_vs_start_day_mismatch_count"], 20)
        self.assertEqual(grounded["outside_snapshot_retention_count"], 20)
        self.assertEqual(report["structural_defects"]["snapshot_retention_utc"]["min_day"], "2026-10-01")
        self.assertEqual(report["structural_defects"]["snapshot_retention_utc"]["max_day"], "2026-10-21")

        clarify = report["structural_defects"]["clarify"]
        self.assertEqual(clarify["excerpts_with_normalised_dates_count"], 4)
        self.assertIn("NHTSA EV OOD 55% Safety Ceiling", md)

    def test_pi5_denominator_table_matches_raw_jsons(self) -> None:
        report, _ = build_diagnosis_report(DEFAULT_V4_DIR)
        rows = [r for r in report["pi5_denominator_table"] if r["split"] == "audit_holdout"]
        # 4 Pi 5 Q4_0 files x 2 modes = 8 rows
        self.assertEqual(len(rows), 8)

        by_key = {(r["model_label"], r["mode"]): r for r in rows}

        mp = by_key[("Qwen3-0.6B-v4-multiparent-Q4_0", "conformal_gated_q4_0")]
        self.assertEqual((mp["silent_wrong_w"], mp["accepted_a"], mp["n"]), (6, 138, 256))
        self.assertAlmostEqual(mp["w_over_n"], 6 / 256, places=4)
        self.assertAlmostEqual(mp["w_over_a"], 6 / 138, places=4)
        self.assertAlmostEqual(mp["a_over_n"], 138 / 256, places=4)

        pm = by_key[("Qwen3-0.6B-v4-postmerge-rlvr-Q4_0", "conformal_gated_q4_0")]
        self.assertEqual((pm["silent_wrong_w"], pm["accepted_a"], pm["n"]), (9, 154, 256))
        self.assertAlmostEqual(pm["w_over_n"], 9 / 256, places=4)
        self.assertAlmostEqual(pm["w_over_a"], 9 / 154, places=4)
        self.assertAlmostEqual(pm["a_over_n"], 154 / 256, places=4)

        # Cross-check against raw file counts
        raw_pm = json.loads((Path(DEFAULT_V4_DIR) / "pi5_q4_qwen3_0.6b_postmerge_rlvr.json").read_text(encoding="utf-8"))
        self.assertEqual(pm["exact_count"], raw_pm["conformal_gated_q4_0"]["audit_holdout"]["exact_count"])


if __name__ == "__main__":
    unittest.main()
