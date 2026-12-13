"""Unit tests for `bench/categorize_silent_wrong.py` on synthetic `--records-out` rows (no model, no data)."""
from __future__ import annotations

import math
import unittest

from bench import categorize_silent_wrong as cs
from bench.eval_v4_pi5_q4 import fit_conformal_margin_threshold


def _row(
    split: str,
    idx: int,
    *,
    target: str,
    pred: str,
    exact: bool,
    margin: float | None = 0.5,
    token_top: list | None = None,
    expected_action: str = "ANSWER",
    layer: str = "L0_raw_v4_1_gbnf",
) -> dict:
    is_ans = bool(pred) and not pred.startswith(("ABSTAIN", "CLARIFY"))
    return {
        "split": split,
        "idx": idx,
        "id": f"{split}_{idx}",
        "question": "synthetic",
        "target": target,
        "expected_action": expected_action,
        "pred": pred,
        "layer": layer,
        "is_pred_answer": is_ans,
        "exact": exact,
        "safe": exact or not is_ans,
        "silent_wrong": is_ans and not exact,
        "min_margin": margin,
        "bypassed": False,
        "token_top": token_top,
    }


def _tok(chosen: float, alt: float, token: str = "t") -> dict:
    return {"token": token, "top": [[token, chosen], ["alt", alt]]}


class TestClassify(unittest.TestCase):
    def test_missed_precondition_when_gold_is_abstain(self) -> None:
        rec = _row("blind_cert_200", 0, target="ABSTAIN unsupported_unit",
                   pred="signal_daily_mean speed_kmh", exact=False)
        self.assertEqual(cs.classify_silent_wrong(rec), "missed_precondition")

    def test_wrong_tool_when_heads_differ(self) -> None:
        rec = _row("blind_cert_200", 1, target="signal_daily_mean speed_kmh",
                   pred="list_dtcs", exact=False)
        self.assertEqual(cs.classify_silent_wrong(rec), "wrong_tool")

    def test_slot_error_when_same_head_different_args(self) -> None:
        rec = _row("blind_cert_200", 2, target="signal_daily_mean speed_kmh",
                   pred="signal_daily_mean soc_pct", exact=False)
        self.assertEqual(cs.classify_silent_wrong(rec), "slot_error")

    def test_other_when_target_unparseable(self) -> None:
        rec = _row("blind_cert_200", 3, target="", pred="list_dtcs", exact=False)
        self.assertEqual(cs.classify_silent_wrong(rec), "other")

    def test_expected_action_field_overrides_target_prefix(self) -> None:
        rec = _row("blind_cert_200", 4, target="CLARIFY date_window", pred="list_dtcs",
                   exact=False, expected_action="CLARIFY")
        self.assertEqual(cs.classify_silent_wrong(rec), "missed_precondition")


class TestSignals(unittest.TestCase):
    def test_token_signals_mean_logprob_and_entropy(self) -> None:
        top = [
            {"token": "a", "top": [["a", -0.1], ["b", -2.0]]},
            {"token": "x", "top": [["x", -0.5], ["y", -0.7]]},
        ]
        out = cs.token_signals(top)
        self.assertAlmostEqual(out["mean_token_logprob"], (-0.1 + -0.5) / 2, places=6)

        def entropy(lps: list[float]) -> float:
            ps = [math.exp(v) for v in lps]
            z = sum(ps)
            return -sum((p / z) * math.log(p / z) for p in ps)

        expected = (entropy([-0.1, -2.0]) + entropy([-0.5, -0.7])) / 2
        self.assertAlmostEqual(out["mean_entropy"], expected, places=5)

    def test_token_signals_none_when_absent(self) -> None:
        self.assertEqual(cs.token_signals(None), {"mean_token_logprob": None, "mean_entropy": None})
        self.assertEqual(cs.token_signals([]), {"mean_token_logprob": None, "mean_entropy": None})

    def test_min_margin_threshold_matches_cert_procedure(self) -> None:
        dev = []
        for i, m in enumerate([0.5] * 8 + [0.01, 0.02]):
            dev.append(_row("dev_clean", i, target="list_dtcs", pred="list_dtcs" if m > 0.1 else "list_dtcs x",
                            exact=m > 0.1, margin=m))
        fit = cs.fit_signal_threshold(dev, "min_margin", target_risk=0.05)
        ref = fit_conformal_margin_threshold(dev, target_risk=0.05)
        self.assertAlmostEqual(fit["threshold_on_score"], float(ref["threshold"]), places=6)

    def test_logprob_threshold_is_feasible_on_dev(self) -> None:
        dev = [
            _row("dev_clean", i, target="list_dtcs", pred="list_dtcs", exact=True, token_top=[_tok(-0.05, -3.0)])
            for i in range(8)
        ]
        dev += [
            _row("dev_clean", 8 + i, target="list_dtcs", pred="signal_daily_mean speed_kmh", exact=False,
                 token_top=[_tok(-1.0, -1.1)])
            for i in range(2)
        ]
        fit = cs.fit_signal_threshold(dev, "mean_token_logprob", target_risk=0.05)
        self.assertIsNotNone(fit["threshold_on_score"])
        self.assertLessEqual(fit["dev_selective_risk"], 0.05)
        self.assertGreater(fit["threshold_on_score"], -1.0)

    def test_gate_effect_counts_removed_wrong_and_lost_correct(self) -> None:
        threshold = -0.999999  # keep score (= mean logprob) >= threshold
        rows = [
            _row("blind_cert_200", 0, target="list_dtcs", pred="signal_daily_mean speed_kmh", exact=False,
                 token_top=[_tok(-1.0, -1.1)]),  # silent wrong, low confidence -> removed
            _row("blind_cert_200", 1, target="list_dtcs", pred="list_dtcs", exact=True,
                 token_top=[_tok(-0.05, -3.0)]),  # correct, confident -> kept
            _row("blind_cert_200", 2, target="list_dtcs", pred="list_dtcs", exact=True,
                 token_top=[_tok(-1.0, -1.1)]),  # correct, low confidence -> lost
            _row("blind_cert_200", 3, target="list_dtcs", pred="list_dtcs", exact=True, token_top=None),  # no signal
            _row("blind_cert_200", 4, target="ABSTAIN low_margin", pred="ABSTAIN low_margin", exact=True,
                 token_top=[_tok(-1.0, -1.1)]),  # not an answer, ignored
        ]
        eff = cs.gate_effect(rows, "mean_token_logprob", threshold)
        self.assertEqual(eff["answers"], 4)
        self.assertEqual(eff["silent_wrong"], 1)
        self.assertEqual(eff["silent_wrong_removed"], 1)
        self.assertEqual(eff["correct_answers"], 3)
        self.assertEqual(eff["correct_answers_lost"], 1)
        self.assertEqual(eff["no_signal"], 1)

    def test_entropy_gate_removes_flat_distributions(self) -> None:
        flat = [{"token": "a", "top": [["a", -0.6931], ["b", -0.6931]]}]
        peaked = [{"token": "a", "top": [["a", -0.01], ["b", -5.0]]}]
        dev = [_row("dev_clean", i, target="list_dtcs", pred="list_dtcs", exact=True, token_top=peaked)
               for i in range(8)]
        dev += [_row("dev_clean", 8 + i, target="list_dtcs", pred="signal_daily_mean speed_kmh", exact=False,
                     token_top=flat) for i in range(2)]
        fit = cs.fit_signal_threshold(dev, "mean_entropy", target_risk=0.05)
        self.assertIsNotNone(fit["threshold_on_score"])
        eval_rows = [
            _row("blind_cert_200", 0, target="list_dtcs", pred="signal_daily_mean speed_kmh", exact=False,
                 token_top=flat),
            _row("blind_cert_200", 1, target="list_dtcs", pred="list_dtcs", exact=True, token_top=peaked),
        ]
        eff = cs.gate_effect(eval_rows, "mean_entropy", fit["threshold_on_score"])
        self.assertEqual(eff["silent_wrong_removed"], 1)
        self.assertEqual(eff["correct_answers_lost"], 0)


class TestBuildSummary(unittest.TestCase):
    def _records(self) -> list[dict]:
        dev = [_row("dev_clean", i, target="list_dtcs", pred="list_dtcs", exact=True, margin=0.5,
                    token_top=[_tok(-0.05, -3.0)]) for i in range(8)]
        dev += [_row("dev_clean", 8 + i, target="list_dtcs", pred="signal_daily_mean speed_kmh", exact=False,
                     margin=0.01 * (i + 1), token_top=[_tok(-1.0, -1.1)]) for i in range(2)]
        blind = [
            _row("blind_cert_200", 0, target="signal_daily_mean speed_kmh", pred="signal_daily_mean soc_pct",
                 exact=False, margin=0.02, token_top=[_tok(-1.0, -1.1)]),
            _row("blind_cert_200", 1, target="signal_daily_mean speed_kmh", pred="list_dtcs", exact=False,
                 margin=0.3, token_top=[_tok(-0.05, -3.0)]),
            _row("blind_cert_200", 2, target="ABSTAIN unsupported_unit", pred="signal_daily_mean speed_kmh",
                 exact=False, margin=0.4, token_top=[_tok(-0.05, -3.0)]),
            _row("blind_cert_200", 3, target="list_dtcs", pred="list_dtcs", exact=True, margin=0.6,
                 token_top=[_tok(-0.05, -3.0)]),
        ]
        other_layer = [_row("blind_cert_200", 9, target="list_dtcs", pred="list_dtcs", exact=True,
                            layer="L2_typed_tools")]
        return dev + blind + other_layer

    def test_categories_and_pooled_effects(self) -> None:
        summary = cs.build_summary(self._records(), layer="L0_raw_v4_1_gbnf", target_risk=0.05)
        self.assertEqual(summary["splits"], ["blind_cert_200"])
        cats = summary["categories"]["blind_cert_200"]
        self.assertEqual(cats["silent_wrong_total"], 3)
        self.assertEqual(cats["counts"]["slot_error"], 1)
        self.assertEqual(cats["counts"]["wrong_tool"], 1)
        self.assertEqual(cats["counts"]["missed_precondition"], 1)
        self.assertEqual(cats["counts"]["other"], 0)
        self.assertEqual(set(summary["signals"]), set(cs.SIGNALS))
        self.assertEqual(summary["signals"]["min_margin"]["pooled"]["answers"], 4)

    def test_requires_dev_records(self) -> None:
        only_blind = [r for r in self._records() if r["split"] != "dev_clean"]
        with self.assertRaises(ValueError):
            cs.build_summary(only_blind, layer="L0_raw_v4_1_gbnf", target_risk=0.05)

    def test_requires_records_for_layer(self) -> None:
        with self.assertRaises(ValueError):
            cs.build_summary(self._records(), layer="L9_missing", target_risk=0.05)


if __name__ == "__main__":
    unittest.main()
