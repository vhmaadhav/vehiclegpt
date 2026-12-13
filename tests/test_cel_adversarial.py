"""Regression & certification tests for the 320-case CEL & Agent Claim Verifier adversarial stress test."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from bench.eval_cel_adversarial import ATTACK_CLASSES, build_adversarial_suite, evaluate_suite
from cel import build_evidence_record, verify_claim
from demo.agent import verify as verify_mod

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = REPO_ROOT / "results" / "v4_prod" / "cel_adversarial_stress_report.json"


class CELAdversarialStressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = build_adversarial_suite()
        cls.report = evaluate_suite(cls.cases)

    def test_suite_size_and_all_eight_classes_present(self):
        self.assertGreaterEqual(len(self.cases), 200)
        self.assertEqual(len(self.cases), 320)
        s = self.report["summary"]
        self.assertEqual(set(s["by_class"].keys()), set(ATTACK_CLASSES))
        for cls in ATTACK_CLASSES:
            self.assertGreaterEqual(s["by_class"][cls]["n"], 20, cls)

    def test_100_percent_attack_catch_rate_across_all_seven_attack_classes(self):
        s = self.report["summary"]
        self.assertEqual(s["attacks_missed"], 0, self.report["missed_samples"])
        self.assertEqual(s["overall_attack_catch_rate"], 1.0)
        for cls in ATTACK_CLASSES:
            if cls == "clean_control":
                continue
            st = s["by_class"][cls]
            self.assertEqual(st["missed"], 0, f"Missed cases in {cls}: {st['missed_case_ids']}")
            self.assertEqual(st["catch_rate"], 1.0)

    def test_zero_percent_false_reject_on_clean_controls(self):
        s = self.report["summary"]
        self.assertEqual(s["clean_false_rejects"], 0, self.report["missed_samples"])
        self.assertEqual(s["clean_false_reject_rate"], 0.0)
        for vname, vs in self.report["by_verifier"].items():
            self.assertEqual(vs["clean_false_rejects"], 0, f"Clean FP on {vname}")
            self.assertEqual(vs["attacks_missed"], 0, f"Attack FN on {vname}")

    def test_cel_verifier_handles_dd_mon_hh_mm_without_false_positive(self):
        """Regression test: '23 Oct 18:39' must NOT trigger false date mismatch on 'Oct 18'."""
        env = {
            "tool": "pre_event_replay",
            "status": "ok",
            "vehicle_id": "EV-DIAG-01",
            "unit": "°C",
            "requested": {"start": "2026-10-23 18:36", "end": "2026-10-23 18:39"},
            "covered": {"start": "2026-10-23 18:36", "end": "2026-10-23 18:39"},
            "coverage": 1.0,
            "covered_seconds": 180,
            "count": 180,
            "count_kind": "frames",
            "sql_template": "pre_event_buffer_replay",
            "value": {
                "event_time": "2026-10-23 18:39",
                "window_s": 180,
                "cadence_s": 1,
                "frame_count": 180,
                "start_temp_c": 38.0,
                "peak_temp_c": 55.4,
                "delta_temp_c": 17.4,
            },
            "sources": [{"id": "s1", "kind": "synthetic", "name": "s1", "licence": "CC0", "revision": "r1", "sha256": "deadbeef" * 8}],
        }
        rec = build_evidence_record(env)
        spoken = (
            "In the 180 s buffer before the battery overheating warning at 23 Oct 18:39 "
            "(180 frames at 1 s), battery temperature rose by 17.4 °C from 38.0 °C to 55.4 °C."
        )
        ver = verify_claim(rec, spoken, None, envelope=env)
        self.assertTrue(ver.passed, ver.violations)

    def test_agent_verifier_exact_unit_and_exclusive_end_checks(self):
        facts = (
            "FACTS\nF0 now=2026-10-21T12:00\n"
            "F1 tool=signal_daily_mean status=ok window=2026-10-13..2026-10-14 unit=°C\n"
            "F2 signal=\"battery temperature\"\n"
            "F3 \"2026-10-13\" 30.57\n"
            "EVID 125 rows (synthetic)"
        )
        self.assertTrue(verify_mod.verify_answer("Battery temp averaged 30.6 °C on 2026-10-13.", facts, has_data=True).passed)
        # Same-family unit flip (°C -> °F) must fail
        self.assertFalse(verify_mod.verify_answer("Battery temp averaged 30.6 °F on 2026-10-13.", facts, has_data=True).passed)
        # Exclusive end date claimed standalone (2026-10-13 -> 2026-10-14) must fail
        self.assertFalse(verify_mod.verify_answer("Battery temp averaged 30.6 °C on 2026-10-14.", facts, has_data=True).passed)
        # F0 clock date hijack must fail even when valid window is cited
        self.assertFalse(
            verify_mod.verify_answer("Battery temp averaged 30.6 °C on 2026-10-21 (window 2026-10-13..2026-10-14).", facts, has_data=True).passed
        )
        # Paired range wording ("between 2026-10-13 and 2026-10-14") must still pass
        self.assertTrue(
            verify_mod.verify_answer("Battery temp averaged 30.6 °C between 2026-10-13 and 2026-10-14.", facts, has_data=True).passed
        )

    def test_committed_json_report_matches_live_run_and_has_before_vs_after(self):
        self.assertTrue(REPORT_PATH.exists(), f"Missing committed report {REPORT_PATH}")
        saved = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(saved["schema"], "vehiclegpt.cel_adversarial_stress.v1")
        self.assertEqual(saved["summary"]["total_cases"], 320)
        self.assertEqual(saved["summary"]["overall_attack_catch_rate"], 1.0)
        self.assertEqual(saved["summary"]["clean_false_reject_rate"], 0.0)
        self.assertIn("before_remediation", saved)
        self.assertLess(saved["before_remediation"]["summary"]["overall_attack_catch_rate"], 1.0)
        # Wilson 95% CIs present on overall and every class
        self.assertEqual(len(saved["summary"]["overall_attack_catch_wilson95"]), 2)
        for cls in ATTACK_CLASSES:
            st = saved["summary"]["by_class"][cls]
            ci_key = "false_reject_wilson95" if cls == "clean_control" else "catch_rate_wilson95"
            self.assertEqual(len(st[ci_key]), 2, cls)


if __name__ == "__main__":
    unittest.main()
