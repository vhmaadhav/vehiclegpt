"""Offline dry-run and unit tests for `bench/eval_v4_1_cert_pi5.py`."""
from __future__ import annotations

import unittest

from bench.eval_v4_1_cert_pi5 import DEFAULT_V4_DIR, _DryRunClient, run_evaluation


@unittest.skipUnless((DEFAULT_V4_DIR / "synth/v4_sft_audit.jsonl").exists(), "v4 synth data is not in this checkout")
class TestEvalV41CertPi5(unittest.TestCase):
    def test_dry_run_all_4_layers_and_616_pooled(self) -> None:
        report, md = run_evaluation(_DryRunClient(), collect_hw=False)
        self.assertEqual(report["schema"], "vehiclegpt.pi5_v4_1_cert616.v1")
        pooled = report["cert_616_pooled"]
        self.assertEqual(set(pooled.keys()), {
            "L0_raw_v4_1_gbnf",
            "L1_conformal_gate",
            "L2_typed_tools",
            "L3_full_4layer_router",
        })
        for lname, m in pooled.items():
            self.assertEqual(m["n"], 616, f"Expected 616 pooled rows for {lname}")
        # L2 typed preconditions must catch out-of-retention/missing-date/unit list_dtcs calls from dry-run stub
        self.assertLessEqual(
            pooled["L2_typed_tools"]["silent_wrong_w"],
            pooled["L0_raw_v4_1_gbnf"]["silent_wrong_w"],
        )
        # Routine 200 should execute cleanly with >50% router bypass
        q200 = report["by_split"]["queries_200_routine"]["L3_full_4layer_router"]
        self.assertEqual(q200["n"], 200)
        self.assertGreaterEqual(q200["router_bypass_count"], 140)
        self.assertEqual(q200["router_wrong_count"], 0)
        self.assertIn("Live Raspberry Pi 5 4-Layer Certification", md)


if __name__ == "__main__":
    unittest.main()
