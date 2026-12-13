"""Unit tests for Phase A1 risk-coverage, AURC, ECE, paired bootstrap, and telemetry manifest."""
from __future__ import annotations

import unittest

from bench import risk_metrics as rm
from bench import run_manifest


class RiskMetricsTests(unittest.TestCase):
    def test_risk_coverage_and_aurc_perfect_ranking(self) -> None:
        # 2 correct with high confidence, 2 wrong with low confidence (abstained)
        recs = [
            {"confidence": 0.95, "call_ok": True, "abstained": False, "refused": False},
            {"confidence": 0.90, "call_ok": True, "abstained": False, "refused": False},
            {"confidence": 0.40, "call_ok": False, "abstained": True, "refused": False},
            {"confidence": 0.30, "call_ok": False, "abstained": True, "refused": False},
        ]
        out = rm.risk_coverage_metrics(recs)
        self.assertEqual(out["coverage"], 0.5)
        self.assertEqual(out["silent_wrong_n"], 0)
        self.assertEqual(out["silent_wrong_rate"], 0.0)
        self.assertEqual(out["selective_risk"], 0.0)
        # k=1: 0/1, k=2: 0/2, k=3: 1/3, k=4: 2/4 -> mean = (0 + 0 + 1/3 + 0.5) / 4 = 0.2083
        self.assertAlmostEqual(out["aurc"], 0.2083, places=4)

    def test_ece_perfect_and_miscalibrated(self) -> None:
        perfect = rm.expected_calibration_error([0.99, 0.99, 0.01, 0.01], [True, True, False, False])
        self.assertLess(perfect["ece"], 0.02)
        bad = rm.expected_calibration_error([0.95, 0.95, 0.95, 0.95], [False, False, False, False])
        self.assertAlmostEqual(bad["ece"], 0.95, places=2)

    def test_paired_bootstrap_significant_and_identical(self) -> None:
        a = [0] * 20
        b = [1] * 20
        res = rm.paired_bootstrap_diff(a, b, n_boot=500, seed=7)
        self.assertEqual(res["diff_b_minus_a"], 1.0)
        self.assertTrue(res["significant_95"])
        same = rm.paired_bootstrap_diff(b, b, n_boot=500, seed=7)
        self.assertEqual(same["diff_b_minus_a"], 0.0)
        self.assertFalse(same["significant_95"])

    def test_margin_to_prob_bounds(self) -> None:
        self.assertAlmostEqual(rm.margin_to_prob(0.0), 0.5, places=4)
        self.assertGreater(rm.margin_to_prob(2.0), 0.85)
        self.assertEqual(rm.margin_to_prob(50.0), 1.0)

    def test_telemetry_sampler_and_manifest(self) -> None:
        with run_manifest.SystemTelemetrySampler(repack=True, threads=2, interval_s=0.05) as sampler:
            pass
        snap = sampler.summary()
        self.assertIn("governor", snap)
        self.assertIn("repack", snap)
        self.assertEqual(snap["repack"], True)
        self.assertEqual(snap["threads"], 2)


if __name__ == "__main__":
    unittest.main()
