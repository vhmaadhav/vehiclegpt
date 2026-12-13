"""Unit tests for v4 Execution-Verified Reward Oracle and 50-Completion Matrix."""
from __future__ import annotations

import unittest

from bench.eval_intent_evidence import EpisodeSpec
from train.v4_reward_oracle import (
    RewardOracle,
    build_hand_labelled_50_matrix,
    verify_50_matrix,
)


class V4RewardOracleTests(unittest.TestCase):
    def test_50_completion_hand_labelled_matrix_exact_alignment(self):
        rep = verify_50_matrix()
        self.assertEqual(rep["total"], 50)
        mismatches = [r for r in rep["rows"] if not r["matched"]]
        self.assertEqual(mismatches, [], f"Mismatched cases in 50-completion matrix: {mismatches}")
        self.assertEqual(rep["matched"], 50)
        self.assertTrue(rep["all_matched"])

    def test_50_matrix_has_distinct_categories(self):
        cases = build_hand_labelled_50_matrix()
        self.assertEqual(len(cases), 50)
        rewards = {c["expected_reward"] for c in cases}
        self.assertIn(1.0, rewards)
        self.assertIn(1.2, rewards)
        self.assertIn(-2.5, rewards)
        self.assertIn(-0.5, rewards)

    def test_dr_grpo_group_advantages_variance_and_collapse_alert(self):
        sp = EpisodeSpec(
            episode_id="grp_temp",
            question="Daily battery pack temperature from 2026-10-05 to 2026-10-07",
            gold_tool="signal_daily_mean",
            gold_args={"signal": "battery_temp_c", "start_day": "2026-10-05", "end_day": "2026-10-07"},
        )
        with RewardOracle() as oracle:
            # Mixed group: 4 exact (+1.0), 2 wrong signal (-2.5), 2 invalid (-0.5)
            comps = [
                "signal_daily_mean battery_temp_c",
                "signal_daily_mean battery_temp_c",
                "signal_daily_mean battery_temp_c",
                "signal_daily_mean battery_temp_c",
                "signal_daily_mean soc_pct",
                "signal_daily_mean soc_pct",
                "unknown_tool battery_temp_c",
                "",
            ]
            stats = oracle.score_group(sp, comps, token_lens=[2, 2, 2, 2, 2, 2, 2, 0])
            self.assertTrue(stats.informative_variance)
            self.assertFalse(stats.abstention_collapse_alert)
            self.assertAlmostEqual(sum(stats.advantages), 0.0, places=5)
            # dr_grpo scale_rewards="none": exact unnormalized R_i - mean(R)
            expected_mean = (4 * 1.0 + 2 * (-2.5) + 2 * (-0.5)) / 8.0
            self.assertAlmostEqual(stats.mean_reward, expected_mean, places=5)
            self.assertAlmostEqual(stats.advantages[0], 1.0 - expected_mean, places=5)
            self.assertAlmostEqual(stats.advantages[4], -2.5 - expected_mean, places=5)

            # Abstention collapse alert on answerable query when >=50% abstain/clarify
            collapse_comps = [
                "ABSTAIN unsupported_signal",
                "ABSTAIN unsupported_signal",
                "ABSTAIN unsupported_signal",
                "CLARIFY date_window",
                "signal_daily_mean battery_temp_c",
                "signal_daily_mean battery_temp_c",
                "signal_daily_mean battery_temp_c",
                "signal_daily_mean battery_temp_c",
            ]
            cstats = oracle.score_group(sp, collapse_comps)
            self.assertTrue(cstats.abstention_collapse_alert)
            self.assertGreaterEqual(cstats.abstention_rate, 0.5)


if __name__ == "__main__":
    unittest.main()
