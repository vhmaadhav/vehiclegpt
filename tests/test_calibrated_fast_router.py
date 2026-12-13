"""Unit tests for the calibrated <50 ms fast-path router and low-margin second-look verifier."""
from __future__ import annotations

import json
import unittest

from bench.calibrated_fast_router import (
    DEFAULT_V4_DIR,
    build_router_report,
    second_look_select,
)
from train.v4_reward_oracle import RewardOracle


class TestCalibratedFastRouter(unittest.TestCase):
    @unittest.skipUnless((DEFAULT_V4_DIR / "synth/v4_sft_dev_clean.jsonl").exists(), "v4 synth data is not in this checkout")
    def test_router_calibration_zero_wrong_accepts_and_fast_latency(self) -> None:
        report, md = build_router_report(DEFAULT_V4_DIR)
        self.assertEqual(report["schema"], "vehiclegpt.calibrated_fast_router.v1")
        self.assertEqual(report["calibration"]["dev_wrong_accept_count"], 0)
        self.assertGreater(report["calibration"]["dev_bypass_count"], 0)
        self.assertIn("Calibrated <50 ms Routine Bypass Router", md)

        by_split = {s["split"]: s for s in report["split_evaluations"]}
        # Zero wrong accepts on every split
        for name, s in by_split.items():
            self.assertEqual(s["bypass_wrong_count"], 0, f"Unexpected wrong bypass on {name}")
            self.assertLess(s["router_p50_ms"], 5.0)

        # Routine queries achieve >50% bypass at <5 ms projected Pi 5 p50
        self.assertGreaterEqual(by_split["queries_200_routine"]["bypass_rate"], 0.50)
        self.assertLess(by_split["queries_200_routine"]["projected_pi5_mix_p50_ms"], 50.0)

        # Out-of-scope CAR-bench & narrative NHTSA v2 must have 0% bypass
        self.assertEqual(by_split["carbench_mit"]["bypass_count"], 0)
        self.assertEqual(by_split["nhtsa_ev_ood_v2"]["bypass_count"], 0)

    def test_second_look_all_branches_on_snapshot_a(self) -> None:
        with RewardOracle() as oracle:
            reader = oracle.reader_a

            # 1. High margin -> keep top1 unchanged
            r_keep = second_look_select(
                "What was daily battery temp on 2026-10-05?",
                "signal_daily_mean battery_temp_c",
                "list_dtcs",
                margin=1.8,
                tau=1.15,
                reader=reader,
            )
            self.assertEqual(r_keep["action"], "keep_top1")
            self.assertEqual(r_keep["final_call"], "signal_daily_mean battery_temp_c")

            # 2. Low margin, top1 valid, top2 invalid -> keep verified top1
            r_v1 = second_look_select(
                "What was daily battery temp on 2026-10-05?",
                "signal_daily_mean battery_temp_c",
                "signal_before_event BATTERY_OVERHEAT_WARN speed_kmh",
                margin=0.4,
                tau=1.15,
                reader=reader,
            )
            self.assertEqual(r_v1["action"], "second_look_verified_top1")
            self.assertEqual(r_v1["final_call"], "signal_daily_mean battery_temp_c")

            # 3. Low margin, top1 invalid (out of retention), top2 valid ABSTAIN -> promote top2
            r_p2 = second_look_select(
                "Show fault codes on 2025-01-15.",
                "list_dtcs",
                "ABSTAIN outside_retention",
                margin=0.3,
                tau=1.15,
                reader=reader,
            )
            self.assertEqual(r_p2["action"], "second_look_promoted_top2")
            self.assertEqual(r_p2["final_call"], "ABSTAIN outside_retention")

            # 4. Low margin, both top1 & top2 valid -> clarify ambiguous
            r_both = second_look_select(
                "What was daily battery temp on 2026-10-05?",
                "signal_daily_mean battery_temp_c",
                "signal_daily_mean soc_pct",
                margin=0.2,
                tau=1.15,
                reader=reader,
            )
            self.assertEqual(r_both["action"], "second_look_clarify_ambiguous")
            self.assertEqual(r_both["final_call"], "CLARIFY signal_ambiguous")

            # 5. Low margin, neither valid (no date in question) -> deterministic CLARIFY date_window
            r_none = second_look_select(
                "Check stored fault codes please.",
                "list_dtcs",
                "trip_summary",
                margin=0.2,
                tau=1.15,
                reader=reader,
            )
            self.assertEqual(r_none["action"], "second_look_abstain")
            self.assertEqual(r_none["final_call"], "CLARIFY date_window")


if __name__ == "__main__":
    unittest.main()
