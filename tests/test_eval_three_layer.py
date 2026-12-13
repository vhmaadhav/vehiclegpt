"""Offline tests for bench/eval_three_layer_pi5.py: metrics, the rescore golden and resume.

unittest-native (no pytest dependency): the checks run as TestCase methods, so
`python3 -m unittest discover` executes them; plain `assert` reports as a failure.
"""

import json
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

from bench import eval_three_layer_pi5 as h
from bench.eval_intent_evidence import wilson_ci
from bench.pi5_ops import loads
from demo.agent import outcome as oc
from demo.tests import helpers

RUN = Path(__file__).resolve().parents[1] / "results/pi5/three_layer"
SIG, SOC = "signal_daily_mean range_km", "signal_daily_mean soc_pct"


def rec(i: int, target: str, pred: str, margin: float = 1.0) -> h.Record:
    return h.score(i, h.Item(str(i), "s", target), pred, margin, 1.0)


def ten() -> list[h.Record]:
    """6 right answers, 2 wrong answers, 1 right abstain, 1 wrong non-answer."""
    out = [rec(i, SIG, SIG) for i in range(6)] + [rec(6, SIG, SOC), rec(7, SIG, SOC)]
    out.append(rec(8, "ABSTAIN unsupported_unit", "ABSTAIN unsupported_unit"))
    return [*out, rec(9, "CLARIFY date_window", "ABSTAIN outside_retention")]


@dataclass
class Res:
    path: str
    non_answer: oc.NonAnswer | None = None
    call_text: str = ""
    env: object = None


class Fake(h.V4Model):
    def __init__(self, line: str) -> None:
        super().__init__(0)
        self.fixed: str = line

    def complete(self, prompt: str, grammar: str | None, n: int) -> h.Row:
        return {"content": self.fixed, "completion_probabilities": []}


class EvalThreeLayerTests(unittest.TestCase):
    def test_score_marks_accepted_exact_and_silent_wrong(self) -> None:
        wrong = rec(0, "ABSTAIN unsupported_signal", SIG)
        assert (wrong.is_pred_answer, wrong.exact, wrong.silent_wrong, wrong.safe) == (1, 0, 1, 0)
        assert wrong.expected_action == "ABSTAIN"
        right = rec(1, "ABSTAIN unsupported_signal", "ABSTAIN unsupported_signal")
        assert (right.is_pred_answer, right.exact, right.silent_wrong) == (0, 1, 0)
        assert not rec(2, SIG, "REFUSED").is_pred_answer

    def test_risk_coverage_counts_rates_and_wilson(self) -> None:
        pooled = h.summarize_arm(ten())["pooled"]
        assert isinstance(pooled, dict)
        assert (pooled["N"], pooled["A"], pooled["W"], pooled["exact_count"]) == (10, 8, 2, 7)
        assert pooled["W_over_A"] == {"count": 2, "of": 8, "rate": 0.25, "wilson95": wilson_ci(2, 8)}
        assert pooled["A_over_N"] == {"count": 8, "of": 10, "rate": 0.8, "wilson95": wilson_ci(8, 10)}
        none = h.summarize_arm([rec(0, "ABSTAIN unsupported_unit", "ABSTAIN unsupported_unit")])
        assert isinstance(p := none["pooled"], dict)
        assert p["W_over_A"] == {"count": 0, "of": 0, "rate": None, "wilson95": None}

    def test_gate_turns_low_margin_answers_into_abstain(self) -> None:
        low = rec(0, SIG, SOC, margin=0.05).gated(0.5)
        assert (low.pred, low.is_pred_answer, low.silent_wrong, low.safe) == (
            "ABSTAIN low_margin",
            False,
            False,
            True,
        )
        assert not low.exact
        assert rec(1, "ABSTAIN unsupported_unit", SIG, margin=0.1).gated(0.5).exact
        assert rec(2, SIG, SIG, margin=0.9).gated(0.5).pred == SIG

    def test_mcnemar_and_markdown_against_arm_a(self) -> None:
        a, c = ten(), [r.gated(2.0) for r in ten()]  # the gate takes every answer
        mc = h.mcnemar_vs_a({"a": a, "c": c})
        table = mc["c_vs_a"]["discordant_table"]
        assert table == {
            "both_correct_n11": 1,
            "a_only_correct_n10": 6,
            "b_only_correct_n01": 0,
            "both_wrong_n00": 3,
        }
        md = h.to_markdown({"a": a, "c": c}, mc)
        assert "| a | 10 | 7/10 = 0.700" in md
        assert md.splitlines()[-1].endswith(f"| {mc['c_vs_a']['exact_two_sided_p']} |")

    def test_loop_outcomes_map_to_the_nearest_v4_line(self) -> None:
        f = h.loop_outcome_to_pred
        assert f(Res("model")) is None
        assert f(Res("clarify", oc.Clarify("minutes", ""), "CLARIFY minutes_before")) is None
        assert f(Res("refused", oc.Clarify("unit", ""))) == "ABSTAIN unsupported_unit"
        assert f(Res("refused", oc.Clarify("dates", ""))) == f(Res("refused")) == "CLARIFY date_window"
        assert f(Res("clarify", oc.Clarify("dates", ""))) == "ABSTAIN outside_retention"
        assert f(Res("abstain", oc.Abstain("no_rows", ""), env={})) == "NO_ROWS"
        assert f(Res("abstain", oc.Abstain("no_rows", ""), env={}), declared=True) is None
        assert f(Res("abstain", oc.Abstain("not_recorded", ""))) == "ABSTAIN unsupported_signal"
        assert f(Res("clarify")) == "REFUSED"

    def test_arm_d_scores_a_declared_v4_call_as_the_call(self) -> None:
        q = "Average compressor power from 2026-10-05 to 2026-10-07?"
        item = h.Item("v", "v4_audit", "signal_daily_mean compressor_power_w", q)
        one = h.arm_run("d", lambda: Fake(item.target), helpers.demo_db())
        assert one(0, item).exact
        helpers.cleanup()

    def test_resume_skips_done_items_and_redoes_a_torn_line(self) -> None:
        tmp_path = Path(tempfile.mkdtemp(prefix="three-layer-ckpt-"))
        items = [h.Item(f"i{k}", "s", SIG) for k in range(4)]
        calls: list[str] = []

        def one(idx: int, it: h.Item) -> h.Record:
            calls.append(it.id)
            return h.score(idx, it, SIG, 1.0, 2.0)

        first = h.run_checkpointed(tmp_path, "a", items[:2], one)
        path = tmp_path / "a__s.jsonl"
        path.write_text(path.read_text() + '{"idx": 2, "id": "i2", "se', encoding="utf-8")  # torn
        second = h.run_checkpointed(tmp_path, "a", items, one)
        assert calls == ["i0", "i1", "i2", "i3"]
        assert second[:2] == first
        assert [json.loads(x)["id"] for x in path.read_text().splitlines()] == ["i0", "i1", "i2", "i3"]

    @unittest.skipUnless((RUN / "ckpt_d2").is_dir(), "recorded Pi checkpoints absent")
    def test_rescore_of_the_recorded_checkpoints_gives_the_committed_result(self) -> None:
        out = Path(tempfile.mkdtemp(prefix="three-layer-rescore-")) / "three_layer.json"
        argv = ["--rescore", str(RUN / "ckpt_d2"), "--tau", "1.148982", "--out", str(out)]
        assert h.main(argv) == 0
        new, old = (loads(p.read_text(encoding="utf-8")) for p in (out, RUN / "three_layer.json"))
        assert isinstance(new, dict)
        assert isinstance(old, dict)
        for key in ("arms", "mcnemar", "records"):  # every per-arm count, per set, and every record
            assert new[key] == old[key], key
        table = (RUN / "three_layer.md").read_text(encoding="utf-8").splitlines()[-8:-2]
        assert out.with_suffix(".md").read_text(encoding="utf-8").splitlines()[-6:] == table


if __name__ == "__main__":
    unittest.main()
