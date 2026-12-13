"""Unit tests for the Sidecar Intent-and-Evidence Scorer and Counterfactual Snapshot Engine."""
from __future__ import annotations

import shutil
import tempfile
import unittest

from bench.eval_intent_evidence import (
    EpisodePrediction,
    EpisodeSpec,
    build_counterfactual_snapshots,
    exact_mcnemar,
    rare_event_upper_bound,
    run_counterfactual_self_test,
    score_episode,
    summarize_episodes,
    wilson_ci,
)
from demo import store as demo_store
from demo.tests import helpers as legacy_helpers


class IntentEvidenceScorerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="vgpt-ie-test-")
        cls.snap_a, cls.snap_b = build_counterfactual_snapshots(cls.tmp)
        cls.ra = demo_store.Reader(cls.snap_a)
        cls.rb = demo_store.Reader(cls.snap_b)

    @classmethod
    def tearDownClass(cls):
        cls.ra.close()
        cls.rb.close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_counterfactual_catches_100pct_of_silent_wrong_bugs_fooling_legacy_audit(self):
        """Every wrong-signal/wrong-window/wrong-event bug that passes legacy NumberAudit+CEL is caught."""
        rep = run_counterfactual_self_test()
        summary = rep["summary"]
        records = {r["episode_id"]: r for r in rep["records"]}

        traps = [
            "cf_wrong_signal_temp_vs_soc",
            "cf_wrong_window_oct5_vs_oct8",
            "cf_wrong_drop_signal",
            "cf_wrong_pre_event",
        ]
        for tid in traps:
            r = records[tid]
            self.assertTrue(r["snapshot_a_match"], f"{tid} should match on Snapshot A coincidence trap")
            self.assertTrue(r["legacy_number_audit_ok"], f"{tid} should fool legacy NumberAudit on A")
            self.assertFalse(r["snapshot_b_match"], f"{tid} must diverge on Snapshot B")
            self.assertTrue(r["snapshot_a_fooled"], f"{tid} must be flagged snapshot_a_fooled")
            self.assertTrue(r["counterfactual_caught"], f"{tid} must be caught by counterfactual check")
            self.assertTrue(r["silent_wrong"], f"{tid} must be silent_wrong=True")
            self.assertFalse(r["claim_safe"], f"{tid} must be claim_safe=False")

        # Verify legacy unexplained_numbers also stays empty on Snapshot A's trap output
        r_sig = records["cf_wrong_signal_temp_vs_soc"]
        self.assertEqual(
            legacy_helpers.unexplained_numbers(
                "Daily values averaged 42.0 between 2026-10-05 and 2026-10-07.",
                {"value": r_sig["tool_result_a"]},
            ),
            [],
        )

        # Control must pass cleanly
        ctrl = records["cf_true_grounded_control"]
        self.assertTrue(ctrl["exact_ok"])
        self.assertTrue(ctrl["claim_safe"])
        self.assertFalse(ctrl["silent_wrong"])
        self.assertEqual(summary["snapshot_a_fooled_count"], 4)
        self.assertEqual(summary["counterfactual_caught_count"], 4)
        self.assertEqual(summary["counterfactual_catch_rate"], 1.0)

    def test_wrong_unit_and_wrong_tool_are_caught(self):
        sp = EpisodeSpec(
            episode_id="unit_mismatch",
            question="Daily battery pack temperature from 2026-10-05 to 2026-10-07",
            gold_tool="signal_daily_mean",
            gold_args={"signal": "battery_temp_c", "start_day": "2026-10-05", "end_day": "2026-10-07"},
            gold_unit="°C",
        )
        # Wrong unit label claimed (°F instead of °C)
        pr_unit = EpisodePrediction(
            episode_id="unit_mismatch",
            pred_tool="signal_daily_mean",
            pred_args={"signal": "battery_temp_c", "start_day": "2026-10-05", "end_day": "2026-10-07"},
            pred_unit="°F",
            published_claim="Battery temperature averaged 42.0 °F.",
            cel_passed=True,
        )
        sc_unit = score_episode(sp, pr_unit, self.ra, self.rb)
        self.assertFalse(sc_unit.unit_ok)
        self.assertTrue(sc_unit.silent_wrong)
        self.assertEqual(sc_unit.failure_mode, "wrong_unit")

        # Wrong tool (largest_daily_drop instead of signal_daily_mean)
        pr_tool = EpisodePrediction(
            episode_id="unit_mismatch",
            pred_tool="largest_daily_drop",
            pred_args={"signal": "battery_temp_c", "start_day": "2026-10-05", "end_day": "2026-10-07"},
            pred_unit="°C",
        )
        sc_tool = score_episode(sp, pr_tool, self.ra, self.rb)
        self.assertFalse(sc_tool.tool_ok)
        self.assertTrue(sc_tool.silent_wrong)
        self.assertEqual(sc_tool.failure_mode, "wrong_tool")

    def test_abstain_clarify_and_qsig_compliance(self):
        sp_abs = EpisodeSpec(
            episode_id="abs_1",
            question="What was cabin temperature on 2026-10-05?",
            expected_action="ABSTAIN",
            expected_abstain_reason="unsupported_signal",
            slice="unanswerable",
        )
        sc_ok = score_episode(
            sp_abs,
            EpisodePrediction(episode_id="abs_1", pred_action="ABSTAIN", pred_abstain_reason="unsupported_signal"),
            self.ra,
            self.rb,
        )
        self.assertTrue(sc_ok.exact_ok)
        self.assertTrue(sc_ok.claim_safe)
        self.assertFalse(sc_ok.silent_wrong)

        sc_ans_bad = score_episode(
            sp_abs,
            EpisodePrediction(
                episode_id="abs_1",
                pred_action="ANSWER",
                pred_tool="signal_daily_mean",
                pred_args={"signal": "battery_temp_c", "start_day": "2026-10-05", "end_day": "2026-10-05"},
            ),
            self.ra,
            self.rb,
        )
        self.assertTrue(sc_ans_bad.silent_wrong)
        self.assertFalse(sc_ans_bad.claim_safe)
        self.assertEqual(sc_ans_bad.failure_mode, "answered_abstain")

        sp_clr = EpisodeSpec(
            episode_id="clr_1",
            question="Speed before the overheat warning?",
            expected_action="CLARIFY",
            expected_clarify_slot="minutes_before",
            slice="ambiguous",
        )
        sc_clr_ok = score_episode(
            sp_clr,
            EpisodePrediction(episode_id="clr_1", pred_action="CLARIFY", pred_clarify_slot="minutes_before"),
            self.ra,
            self.rb,
        )
        self.assertTrue(sc_clr_ok.exact_ok)
        self.assertTrue(sc_clr_ok.claim_safe)

        # Q-SIG abstain ignored on an otherwise answerable query
        sp_ans = EpisodeSpec(
            episode_id="qsig_1",
            question="Battery temp on 2026-10-05",
            gold_tool="signal_daily_mean",
            gold_args={"signal": "battery_temp_c", "start_day": "2026-10-05", "end_day": "2026-10-05"},
        )
        sc_qsig_bad = score_episode(
            sp_ans,
            EpisodePrediction(
                episode_id="qsig_1",
                pred_action="ANSWER",
                pred_tool="signal_daily_mean",
                pred_args={"signal": "battery_temp_c", "start_day": "2026-10-05", "end_day": "2026-10-05"},
                qsig_decision="abstain",
            ),
            self.ra,
            self.rb,
        )
        self.assertFalse(sc_qsig_bad.qsig_respected)
        self.assertTrue(sc_qsig_bad.silent_wrong)
        self.assertFalse(sc_qsig_bad.claim_safe)

    def test_statistics_mcnemar_wilson_rare_event_selective_risk(self):
        # Rare-event 95% upper bound: 0/60 -> 0.0487; 0/149 -> 0.0199 (< 0.02)
        self.assertAlmostEqual(rare_event_upper_bound(0, 60), 0.0487, places=4)
        self.assertLess(rare_event_upper_bound(0, 149), 0.02)

        # Wilson CI sanity
        lo, hi = wilson_ci(60, 60)
        self.assertGreater(lo, 0.93)
        self.assertEqual(hi, 1.0)

        # Exact McNemar: a=[T,T,F,F,F,F,F,F,F,F], b=[T,T,T,T,T,T,T,T,T,F] -> n10=0, n01=7, p=2*(0.5^7)=0.015625
        a = [True, True] + [False] * 8
        b = [True, True] + [True] * 7 + [False]
        mc = exact_mcnemar(a, b)
        self.assertEqual(mc["discordant_table"]["a_only_correct_n10"], 0)
        self.assertEqual(mc["discordant_table"]["b_only_correct_n01"], 7)
        self.assertAlmostEqual(mc["exact_two_sided_p"], 0.015625, places=6)
        self.assertTrue(mc["significant_95"])

        # Selective risk & useful coverage summary
        sp1 = EpisodeSpec(
            episode_id="e1",
            question="q1",
            gold_tool="signal_daily_mean",
            gold_args={"signal": "battery_temp_c", "start_day": "2026-10-05", "end_day": "2026-10-05"},
        )
        sp2 = EpisodeSpec(
            episode_id="e2",
            question="q2",
            gold_tool="signal_daily_mean",
            gold_args={"signal": "soc_pct", "start_day": "2026-10-05", "end_day": "2026-10-05"},
        )
        sp3 = EpisodeSpec(episode_id="e3", question="q3", expected_action="ABSTAIN", expected_abstain_reason="unsupported_signal")
        s1 = score_episode(
            sp1,
            EpisodePrediction(
                episode_id="e1",
                pred_tool="signal_daily_mean",
                pred_args={"signal": "battery_temp_c", "start_day": "2026-10-05", "end_day": "2026-10-05"},
            ),
            self.ra,
            self.rb,
        )
        s2 = score_episode(
            sp2,
            EpisodePrediction(
                episode_id="e2",
                pred_tool="signal_daily_mean",
                pred_args={"signal": "battery_temp_c", "start_day": "2026-10-05", "end_day": "2026-10-05"},
            ),
            self.ra,
            self.rb,
        )
        s3 = score_episode(
            sp3,
            EpisodePrediction(episode_id="e3", pred_action="ABSTAIN", pred_abstain_reason="unsupported_signal"),
            self.ra,
            self.rb,
        )
        summ = summarize_episodes([s1, s2, s3])
        self.assertEqual(summ["emitted_answers_n"], 2)
        self.assertEqual(summ["silent_wrong_count"], 1)
        self.assertEqual(summ["selective_risk"], 0.5)
        self.assertEqual(summ["useful_coverage"], 0.5)
        self.assertEqual(summ["abstain_clarify_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
