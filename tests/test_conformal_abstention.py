"""Unit tests for Split-Conformal Logit-Margin Calibration & Pi 5 evaluator helpers."""
from __future__ import annotations

import math
import unittest

from bench.eval_v4_pi5_q4 import (
    apply_conformal_gate,
    extract_min_token_margin,
    fit_conformal_margin_threshold,
    format_chat_prompt,
)


class TestConformalAbstention(unittest.TestCase):
    def test_extract_min_token_margin_both_schemas(self) -> None:
        resp_top = {
            "completion_probabilities": [
                {"top_logprobs": [{"token": "CALL", "logprob": -0.02}, {"token": "ABSTAIN", "logprob": -3.02}]},
                {"top_logprobs": [{"token": "speed", "logprob": -0.10}, {"token": "soc", "logprob": -0.60}]},
            ]
        }
        self.assertAlmostEqual(extract_min_token_margin(resp_top) or 0.0, 0.5, places=4)

        resp_probs = {
            "completion_probabilities": [
                {"probs": [{"prob": 0.9}, {"prob": 0.09}]},
            ]
        }
        self.assertAlmostEqual(extract_min_token_margin(resp_probs) or 0.0, math.log(0.9 / 0.09), places=4)

    def test_fit_and_apply_conformal_gate_reduces_selective_risk(self) -> None:
        dev = [
            {"expected_action": "ANSWER", "is_pred_answer": True, "exact": True, "safe": True, "min_margin": 3.5},
            {"expected_action": "ANSWER", "is_pred_answer": True, "exact": True, "safe": True, "min_margin": 2.4},
            {"expected_action": "ANSWER", "is_pred_answer": True, "exact": True, "safe": True, "min_margin": 1.8},
            {"expected_action": "ANSWER", "is_pred_answer": True, "exact": False, "safe": False, "min_margin": 0.25},
        ]
        cal = fit_conformal_margin_threshold(dev, target_risk=0.05)
        self.assertGreater(cal["threshold"], 0.25)
        self.assertEqual(cal["dev_selective_risk"], 0.0)

        audit = [
            {"pred": "CALL A", "expected_action": "ANSWER", "is_pred_answer": True, "exact": True, "safe": True, "min_margin": 2.9, "wall_ms": 100.0},
            {"pred": "CALL B", "expected_action": "ABSTAIN", "is_pred_answer": True, "exact": False, "safe": False, "min_margin": 0.15, "wall_ms": 120.0},
        ]
        gated_sum, _ = apply_conformal_gate(audit, cal["threshold"])
        self.assertEqual(gated_sum["silent_wrong_count"], 0)
        self.assertEqual(gated_sum["claim_safety_rate"], 1.0)
        self.assertEqual(gated_sum["gated_to_abstain_n"], 1)

    def test_format_chat_prompt_disables_thinking(self) -> None:
        prompt = format_chat_prompt([{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}])
        self.assertIn("<think>\n\n</think>\n\n", prompt)


if __name__ == "__main__":
    unittest.main()
