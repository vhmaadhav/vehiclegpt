"""The shipped demo stack agrees with the Pi 5 4-layer certification harness (bench/eval_v4_1_cert_pi5.py).

No network and no model: a stub model stands in for llama-server. The smoke slices are the first rows of
  - audit_holdout        results/v4_prod/synth/v4_sft_audit.jsonl (absent in this checkout: skipped)
  - nhtsa_ev_ood_v2      results/v4_prod/nhtsa_ev_ood_v2_prompts.jsonl
  - queries_200_routine  data/queries.jsonl (loaded with bench.calibrated_fast_router._load_ood_v1)

Checked on each slice:
  (a) L3: demo.agent.fast_router decisions (bypass, pred_call) equal the bench CalibratedFastRouter
      with the shipped thresholds;
  (b) prompt: the demo's Qwen3 non-thinking prompt equals bench format_chat_prompt(..., family="qwen3")
      on both input families - messages built from the question, and the certification's own messages
      (rows' `messages`, sent verbatim by bench/eval_v4_1_cert_pi5._eval_l0) where a row carries them;
  (c) L0 grammar: the loop sends fc.build_fast_gbnf(abstain=True) over the full catalogue, n_probs 2;
  (d) L2: the demo's typed precondition gives the same non-answer as bench apply_typed_preconditions.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import calibrated_fast_router as bcr  # noqa: E402
from bench import eval_v4_1_cert_pi5 as cert  # noqa: E402
from bench import eval_v4_pi5_q4 as q4  # noqa: E402
from demo.agent import backend  # noqa: E402
from demo.agent import fast_call as fc  # noqa: E402
from demo.agent import fast_router as fr  # noqa: E402
from demo.agent import loop as loop_mod  # noqa: E402
from train.v4_reward_oracle import REF_DAY as ORACLE_REF_DAY  # noqa: E402

SMOKE_ROWS = 15
V41_JSON = ROOT / "results" / "v4_prod" / "pi5_q4_v4_1_cert616.json"
AUDIT_PATH = ROOT / "results" / "v4_prod" / "synth" / "v4_sft_audit.jsonl"
NHTSA_PATH = ROOT / "results" / "v4_prod" / "nhtsa_ev_ood_v2_prompts.jsonl"
ROUTINE_PATH = ROOT / "data" / "queries.jsonl"
L2_PREDS = (
    "signal_daily_mean battery_temp_c",
    "list_dtcs",
    "signal_before_event BATTERY_OVERHEAT_WARN speed_kmh",
    "find_events ADAS_DISENGAGE",
    "pre_event_replay BATTERY_OVERHEAT_WARN",
    "signal_daily_mean not_a_signal",
    "not a call at all",
)


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _slice(name: str) -> list[dict] | None:
    """The smoke rows of one certification slice, or None when the slice file is not in this checkout."""
    if name == "audit_holdout":
        if not AUDIT_PATH.exists():
            return None
        return _load_jsonl(AUDIT_PATH)[:SMOKE_ROWS]
    if name == "nhtsa_ev_ood_v2":
        return _load_jsonl(NHTSA_PATH)[:SMOKE_ROWS]
    return bcr._load_ood_v1(ROUTINE_PATH)[:SMOKE_ROWS]


SLICE_NAMES = ("audit_holdout", "nhtsa_ev_ood_v2", "queries_200_routine")


class _NoTemplateClient:
    """The Qwen3 path must not ask llama-server for a template."""

    def apply_template(self, messages):  # pragma: no cover - failing here is the point
        raise AssertionError("the Qwen3 prompt is built locally, not by /apply-template")


class _CaptureModel:
    """A stub fast-path model: records the grammar and the request, returns a fixed reply."""

    def __init__(self, reply: str = "list_dtcs", probs=None):
        self.reply = reply
        self.last_completion_probs = probs or []
        self.calls: list[dict] = []

    def call_fast(self, messages, grammar, max_tokens, allowed=None, abstain=False, n_probs=None):
        self.calls.append({"messages": messages, "grammar": grammar, "allowed": allowed,
                           "abstain": abstain, "n_probs": n_probs})
        return self.reply


class _StoreWindowRunner:
    """A tool runner that never reaches a store: the coverage is the certification's retention span."""

    def __init__(self):
        self.runs: list[str] = []

    def __call__(self, tool, args):
        self.runs.append(tool)
        return {"status": "no_data_in_window", "message": "No rows."}

    def coverage(self):
        return "Synthetic fleet", cert.RETENTION_SPAN


class SharedConstantsTests(unittest.TestCase):
    def test_shipped_constants_match_the_certification_json(self):
        if not V41_JSON.exists():
            self.skipTest(f"{V41_JSON} is not in this checkout")
        cert_json = json.loads(V41_JSON.read_text(encoding="utf-8"))
        rc = cert_json["router_calibration_dev"]
        self.assertEqual(
            (fr.ROUTER_MIN_CONFIDENCE, fr.ROUTER_MIN_MARGIN, fr.ROUTER_MIN_RAW_SCORE),
            (rc["min_confidence"], rc["min_margin"], rc["min_raw_score"]),
        )
        self.assertEqual(fr.CONFORMAL_TAU, cert_json["conformal_calibration_dev"]["threshold"])
        self.assertEqual(fr.REF_DAY, ORACLE_REF_DAY)


class ParitySliceTests(unittest.TestCase):
    def _rows(self, name: str) -> list[dict]:
        rows = _slice(name)
        if rows is None:
            self.skipTest(f"{name}: results/v4_prod/synth/v4_sft_audit.jsonl is not in this checkout")
        self.assertTrue(rows, f"{name}: empty slice")
        return rows

    def test_a_router_decisions_match_bench(self):
        bench = bcr.CalibratedFastRouter(min_confidence=0.35, min_margin=0.05, min_raw_score=0.15)
        demo = fr.FastRouter()
        for name in SLICE_NAMES:
            with self.subTest(slice=name):
                for row in self._rows(name):
                    q = str(row["question"])
                    want, got = bench.decide(q), demo.decide(q)
                    self.assertEqual((got.bypass, got.pred_call), (want.bypass, want.pred_call), q[:80])

    def test_b_prompt_matches_the_certification(self):
        client = _NoTemplateClient()
        model = backend.LlamaAgentModel(client, chat_family="qwen3")
        for name in SLICE_NAMES:
            with self.subTest(slice=name):
                for row in self._rows(name):
                    q = str(row["question"])
                    msgs = fc.build_fast_messages(q)
                    want = q4.format_chat_prompt(msgs, family="qwen3")
                    self.assertEqual(model._prompt(msgs), want, q[:80])
                    if row.get("messages"):  # the certification sent these exact messages (verbatim, see _eval_l0)
                        # Parity on the certified prompt itself: the demo's locally built Qwen3 prompt
                        # must equal the bench's rendering of the certification's own messages.
                        # (A row's `messages` may be an ISO-date-normalised variant of its surface-form
                        # `question` - a dataset generator artifact in 77/256 audit rows, e.g.
                        # "11/10/26" in the question vs "2026-10-11" in the messages - so the two
                        # inputs are compared through the same builders, never to each other.)
                        self.assertEqual(
                            model._prompt(row["messages"]),
                            q4.format_chat_prompt(row["messages"], family="qwen3"),
                            q[:80],
                        )

    def test_c_l0_grammar_and_request_match_the_certification(self):
        want_grammar = fc.build_fast_gbnf(abstain=True)
        for name in SLICE_NAMES:
            with self.subTest(slice=name):
                sent = 0
                for row in self._rows(name):
                    q = str(row["question"])
                    model = _CaptureModel("list_dtcs")
                    loop = loop_mod.AgentLoop(
                        model=model, run_tool=_StoreWindowRunner(), reference_day=ORACLE_REF_DAY,
                        now_iso="2026-10-21T12:00", fast_call=True, abstain_lines=True)
                    loop.ask(q)
                    for call in model.calls:  # a row the loop refuses before the model has no call
                        sent += 1
                        self.assertEqual(call["grammar"], want_grammar)
                        self.assertIsNone(call["allowed"])
                        self.assertEqual(call["n_probs"], 2)
                        self.assertEqual(call["messages"], fc.build_fast_messages(q))
                self.assertGreater(sent, 0)

    def test_d_l2_outcome_matches_the_certification(self):
        coverage = ("Synthetic fleet", cert.RETENTION_SPAN)
        for name in SLICE_NAMES:
            with self.subTest(slice=name):
                checked = 0
                for row in self._rows(name):
                    q = str(row["question"])
                    for pred in L2_PREDS:
                        records = [cert._record(0, row, pred, None, 0.0)]
                        bench_pred = cert.apply_typed_preconditions(records)[0]["pred"]
                        want = bench_pred if bench_pred != pred else None
                        if not records[0]["is_pred_answer"]:
                            want = None  # the certification only checks emitted answers
                        got = fr.typed_precondition(q, pred, coverage=coverage) if records[0]["is_pred_answer"] else None
                        self.assertEqual(got, want, f"{q[:60]!r} pred={pred!r}")
                        checked += 1
                self.assertGreater(checked, 0)


if __name__ == "__main__":
    unittest.main()
