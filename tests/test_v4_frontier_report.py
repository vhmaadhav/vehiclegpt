"""Unit tests for the unified Stream A frontier report generator."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bench.v4_frontier_report import build_frontier_report


class TestV4FrontierReport(unittest.TestCase):
    def test_report_builds_with_partial_and_full_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            v4 = Path(td) / "v4_prod"
            dry = Path(td) / "dry"
            v4.mkdir()
            dry.mkdir()
            (v4 / "custodian_overlap_clean.json").write_text(
                json.dumps({"zero_leakage_gate_passed": True, "n_candidates": 1825}), encoding="utf-8"
            )
            (v4 / "blind_review_gate_auto.json").write_text(
                json.dumps({"valid_count": 98, "n_total": 100, "valid_rate": 0.98}), encoding="utf-8"
            )
            (v4 / "v4_minicpm5_comparison.json").write_text(
                json.dumps({
                    "total_wall_clock_s": 76.19,
                    "sft_train_summary": {"elapsed_s": 311.2},
                    "grpo_768_summary": {"cost_usd": 0.4693},
                    "arm_evaluations": {
                        "v4_sft_dr_grpo_768": {
                            "audit_holdout": {
                                "n": 256,
                                "exact_count": 235,
                                "exact_rate": 0.918,
                                "exact_wilson95": [0.878, 0.946],
                                "answer_exact_rate": 0.97,
                                "abstain_clarify_exact_rate": 0.72,
                                "silent_wrong_count": 12,
                                "silent_wrong_rate": 0.0469,
                                "selective_risk": 0.055,
                                "rare_event_silent_wrong_ub95": 0.075,
                            }
                        }
                    },
                    "paired_mcnemar": {
                        "audit_holdout": {
                            "grpo768_vs_sft_ep2_exact": {
                                "discordant_table": {"a_only_correct_n10": 1, "b_only_correct_n01": 9},
                                "exact_two_sided_p": 0.0215,
                            }
                        }
                    },
                }),
                encoding="utf-8",
            )
            (v4 / "v4_distill_rlvr_report.json").write_text(
                json.dumps({
                    "estimated_cost_usd": 1.25,
                    "teacher_evals": {
                        "audit_holdout": {"n": 256, "exact_count": 240, "exact_rate": 0.9375, "silent_wrong_count": 6}
                    },
                    "students": {
                        "qwen3_1.7b": {
                            "distill_plus_grpo": {
                                "nhtsa_ev_ood": {"n": 80, "exact_count": 72, "exact_rate": 0.9, "silent_wrong_count": 3}
                            }
                        }
                    },
                }),
                encoding="utf-8",
            )
            (v4 / "v4_multiparent_merge_report.json").write_text(
                json.dumps({
                    "estimated_cost_usd": 0.45,
                    "tracks": {
                        "qwen3_0.6b": {
                            "parents": ["p0", "p1"],
                            "selected_recipe": {"name": "ties_d0.7_equal4"},
                            "winner_evals": {
                                "audit_holdout": {"n": 256, "exact_count": 236, "exact_rate": 0.9219, "claim_safety_rate": 0.95, "silent_wrong_count": 10},
                                "nhtsa_ev_ood": {"n": 80, "exact_count": 70, "exact_rate": 0.875, "silent_wrong_count": 4},
                            },
                        }
                    },
                }),
                encoding="utf-8",
            )
            (v4 / "v4_postmerge_rlvr_report.json").write_text(
                json.dumps({
                    "estimated_cost_usd": 0.25,
                    "tracks": {
                        "qwen3_0.6b": {
                            "adopted": True,
                            "merged_dev_pareto_utility": 0.83,
                            "best_polish_dev_pareto_utility": 0.86,
                            "post_rlvr_evals": {
                                "audit_holdout": {"n": 256, "exact_count": 238, "exact_rate": 0.9297, "claim_safety_rate": 0.957, "silent_wrong_count": 8},
                            },
                        }
                    },
                }),
                encoding="utf-8",
            )
            (v4 / "pi5_q4_qwen3_0.6b_multiparent.json").write_text(
                json.dumps({
                    "schema": "vehiclegpt.pi5_q4_conformal_eval.v1",
                    "model_label": "Qwen3-0.6B-v4-multiparent-Q4_0",
                    "peak_rss_vmhwm_mib": 482.5,
                    "llama_bench": {"pp256_tps": 94.2, "tg16_tps": 31.8},
                    "ungated_q4_0": {
                        "audit_holdout": {"exact_rate": 0.86, "claim_safety_rate": 0.96, "latency_p50_ms": 142.0, "latency_p95_ms": 210.5},
                        "carbench_mit": {"exact_rate": 0.2, "claim_safety_rate": 0.9867},
                    },
                    "conformal_calibration_dev": {"threshold": 0.65},
                    "conformal_gated_q4_0": {
                        "audit_holdout": {"exact_rate": 0.82, "claim_safety_rate": 0.9922},
                        "carbench_mit": {"exact_rate": 0.5, "claim_safety_rate": 1.0},
                    },
                }),
                encoding="utf-8",
            )
            (v4 / "v4_weightspace_learn_report.json").write_text(
                json.dumps({
                    "estimated_cost_usd": 0.3102,
                    "selection": {"winner_name": "es_16", "winner_dev_pareto": 0.8613, "n_candidates": 39},
                    "blind_eval": {
                        "winner": {
                            "dev_clean": {"exact_rate": 0.8994, "claim_safety_rate": 0.9787},
                            "audit_holdout": {"exact_rate": 0.8672, "claim_safety_rate": 0.9648},
                            "carbench_mit": {"exact_rate": 0.0933, "claim_safety_rate": 0.9867},
                            "nhtsa_ev_ood": {"exact_rate": 0.0375, "claim_safety_rate": 0.55},
                        }
                    },
                }),
                encoding="utf-8",
            )
            summary, md = build_frontier_report(v4, dry)
            self.assertEqual(len(summary["comparison_rows"]), 6)
            self.assertEqual(summary["artifacts_present"]["pi5_hardware_runs"], 1)
            self.assertTrue(summary["artifacts_present"]["weightspace_ablation"])
            self.assertAlmostEqual(summary["costs_usd"]["minicpm5_sft_and_grpo_768_usd"], 0.5877, places=4)
            self.assertAlmostEqual(summary["costs_usd"]["weightspace_ablation_usd"], 0.3102, places=4)
            self.assertIn("v4_merge_postrlvr_adopted", md)
            self.assertIn("REJECTED (kept v4_postmerge_rlvr)", md)
            self.assertIn("Qwen3-0.6B-v4-multiparent-Q4_0", md)
            self.assertIn("94.2 / 31.8 tok/s", md)
            self.assertEqual(summary["comparison_rows"][0]["model"], "MiniCPM5-1B")
            self.assertIn("MiniCPM5-1B", md)
            self.assertIn("Qwen3-8B", md)
            self.assertIn("ties_d0.7_equal4", md)
            self.assertIn("auto_rubric_judge:gpt-4.1-mini", md)


if __name__ == "__main__":
    unittest.main()
