"""Unit tests for the shipped Qwen3-0.6B-v4.1-Q4_0 stack in the demo: the chat template, the cert request,
the L1 margin, the L3 router wiring (bypass skips the LLM, escalation calls it), the L1 and L2 gates, and
the result contract (layer, safety_status, router, timings.router_ms). The model is a stub."""
from __future__ import annotations

import datetime as dt
import json
import os
import unittest
from unittest import mock

from bench import calibrated_fast_router as bcr
from bench import eval_v4_pi5_q4 as q4
from demo import pipeline as pl
from demo.agent import backend
from demo.agent import chat_template as ct
from demo.agent import fast_call as fc
from demo.agent import fast_router as fr
from demo.agent import loop as loop_mod
from demo.tests import helpers

REF = dt.date(2026, 10, 21)
NOW = "2026-10-21T12:00"
Q_BATTERY = "Battery temperature on 2026-10-05?"
BYPASS_CALL = "signal_daily_mean battery_temp_c"


def _decision(bypass: bool, pred: str | None = BYPASS_CALL, reason: str | None = None) -> bcr.RouterDecision:
    if bypass:
        return bcr.RouterDecision(True, pred, None, 0.9, 0.5, 0.8, 0.12)
    return bcr.RouterDecision(False, None, reason or "low_router_margin", 0.1, 0.0, 0.0, 0.05)


class FakeRouter:
    def __init__(self, decision):
        self.decision = decision
        self.asked: list[str] = []

    def decide(self, question):
        self.asked.append(question)
        return self.decision


class StubModel:
    """A fast-path model: scripted reply, probs for the L1 margin, and a count of the LLM calls."""

    def __init__(self, reply: str = BYPASS_CALL, probs=None):
        self.reply = reply
        self.last_completion_probs = probs if probs is not None else [
            {"top_logprobs": [{"logprob": -0.01}, {"logprob": -4.0}]}]
        self.calls = 0
        self.stream_messages: list = []

    def call_fast(self, messages, grammar, max_tokens, allowed=None, abstain=False, n_probs=None):
        self.calls += 1
        return self.reply

    def call(self, messages, grammar, max_tokens):
        self.calls += 1
        return self.reply


class CountingRunner:
    """Wraps the demo store runner and counts the tool runs."""

    def __init__(self, inner):
        self.inner = inner
        self.runs = 0

    def __call__(self, tool, args):
        self.runs += 1
        return self.inner(tool, args)

    def coverage(self):
        return self.inner.coverage()


def _loop(model, db, router=None, abstain=True):
    runner = CountingRunner(loop_mod.default_run_tool(db, "synthetic"))
    loop = loop_mod.AgentLoop(
        model=model, run_tool=runner, reference_day=REF, now_iso=NOW, fast_call=True,
        abstain_lines=abstain, fast_router=router)
    return loop, runner


class ChatTemplateTests(unittest.TestCase):
    def test_prompt_is_the_certified_qwen3_nothink_form(self):
        msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "<q>x</q>"}]
        want = "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\n<q>x</q><|im_end|>\n" \
               "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.assertEqual(ct.qwen3_nothink_prompt(msgs), want)
        self.assertEqual(q4.format_chat_prompt(msgs, family="qwen3"), want)

    def test_family_from_model_name(self):
        self.assertEqual(ct.chat_family_for_model("Qwen3-0.6B-v4.1-Q4_0.gguf"), "qwen3")
        self.assertEqual(ct.chat_family_for_model("MiniCPM5-1B-Q8_0"), None)
        self.assertEqual(ct.chat_family_for_model(None), None)

    def test_backend_builds_the_prompt_locally_for_qwen3(self):
        class NoTemplate:
            def apply_template(self, messages):
                raise AssertionError("no /apply-template for qwen3")

        msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "q"}]
        model = backend.LlamaAgentModel(NoTemplate(), chat_family="qwen3")
        self.assertEqual(model._prompt(msgs), q4.format_chat_prompt(msgs, family="qwen3"))

    def test_qwen3_fast_call_uses_the_certified_request(self):
        class Client:
            def __init__(self):
                self.bodies = []
                self.last_completion_probs = []

            def complete_cert(self, prompt, grammar, n_predict=24, n_probs=2):
                self.bodies.append((prompt, grammar, n_predict, n_probs))
                self.last_completion_probs = [{"top_logprobs": [{"logprob": -0.1}, {"logprob": -2.0}]}]
                return "list_dtcs", {}

        client = Client()
        model = backend.LlamaAgentModel(client, chat_family="qwen3")
        msgs = fc.build_fast_messages("faults?")
        text = model.call_fast(msgs, fc.build_fast_gbnf(abstain=True), 24, allowed=None, abstain=True)
        self.assertEqual(text, "list_dtcs")
        prompt, grammar, n_predict, n_probs = client.bodies[0]
        self.assertEqual(prompt, q4.format_chat_prompt(msgs, family="qwen3"))
        self.assertEqual((n_predict, n_probs), (24, 2))
        self.assertEqual(model.last_completion_probs, client.last_completion_probs)


class MarginTests(unittest.TestCase):
    def test_min_token_margin_matches_the_bench_on_both_payload_forms(self):
        payloads = [
            [{"top_logprobs": [{"logprob": -0.2}, {"logprob": -1.0}]},
             {"top_logprobs": [{"logprob": -0.5}, {"logprob": -0.6}]}],
            [{"probs": [{"prob": 0.7}, {"prob": 0.2}]}, {"probs": [{"prob": 0.9}, {"prob": 0.05}]}],
            [{"top_logprobs": [{"logprob": -0.3}]}],  # one candidate: no margin on this token
            [],
            None,
        ]
        for probs in payloads:
            want = q4.extract_min_token_margin({"completion_probabilities": probs})
            self.assertEqual(fr.min_token_margin(probs), want, probs)

    def test_tau_default_and_disable(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VGPT_CLARIFY_MARGIN", None)
            self.assertEqual(fr.conformal_tau(), 0.140166)
            os.environ["VGPT_CLARIFY_MARGIN"] = "0"
            self.assertEqual(fr.conformal_tau(), 0.0)

    def test_router_env_switch(self):
        with mock.patch.dict(os.environ, {"VGPT_FAST_ROUTER": "0"}):
            self.assertFalse(fr.router_enabled())
        with mock.patch.dict(os.environ, {}):
            os.environ.pop("VGPT_FAST_ROUTER", None)
            self.assertTrue(fr.router_enabled())


class RouterWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()

    @classmethod
    def tearDownClass(cls):
        helpers.cleanup()

    def test_bypass_skips_the_llm_and_runs_the_tool(self):
        model = StubModel()
        loop, runner = _loop(model, self.db, router=FakeRouter(_decision(True)))
        res = loop.ask(Q_BATTERY)
        self.assertEqual(model.calls, 0, "the LLM must not be called on a bypass")
        self.assertEqual(res.path, "model")
        self.assertEqual(res.layer, "L3_fast_path")
        self.assertEqual(res.tool, "signal_daily_mean")
        self.assertEqual(runner.runs, 1)
        self.assertEqual(res.router["bypass"], True)
        self.assertEqual(res.router["pred_call"], BYPASS_CALL)
        self.assertTrue(any(s.startswith("L3 fast-path router: bypass") for s in res.steps))
        self.assertIsInstance(res.timings["router_ms"], float)

    def test_escalation_calls_the_llm_with_the_full_grammar(self):
        model = StubModel(reply=BYPASS_CALL)
        loop, runner = _loop(model, self.db, router=FakeRouter(_decision(False, reason="low_router_margin")))
        res = loop.ask(Q_BATTERY)
        self.assertEqual(model.calls, 1)
        self.assertEqual(res.layer, "L0_L2_llm")
        self.assertEqual(res.path, "model")
        self.assertFalse(res.router["bypass"])
        self.assertEqual(res.router["escalate_reason"], "low_router_margin")
        self.assertTrue(any("escalate to the model" in s for s in res.steps))

    def test_no_router_means_no_router_record(self):
        model = StubModel()
        loop, _ = _loop(model, self.db, router=None)
        res = loop.ask(Q_BATTERY)
        self.assertIsNone(res.router)
        self.assertIsNone(res.timings.get("router_ms"))
        self.assertEqual(res.layer, "L0_L2_llm")

    def test_l1_low_margin_turns_the_answer_into_a_clarify_without_a_tool_run(self):
        thin = [{"top_logprobs": [{"logprob": -1.0}, {"logprob": -1.05}]}]  # margin 0.05 < tau
        model = StubModel(reply=BYPASS_CALL, probs=thin)
        loop, runner = _loop(model, self.db, router=None)
        res = loop.ask(Q_BATTERY)
        self.assertEqual(res.path, "clarify")
        self.assertEqual(res.clarify["reason"], "low_margin_conformal")
        self.assertEqual(runner.runs, 0)
        self.assertEqual(res.layer, "L0_L2_llm")

    def test_l1_gate_off_with_tau_zero(self):
        thin = [{"top_logprobs": [{"logprob": -1.0}, {"logprob": -1.05}]}]
        with mock.patch.dict(os.environ, {"VGPT_CLARIFY_MARGIN": "0"}):
            model = StubModel(reply=BYPASS_CALL, probs=thin)
            loop, _ = _loop(model, self.db, router=None)
            res = loop.ask(Q_BATTERY)
        self.assertEqual(res.path, "model")

    def test_l2_no_window_is_a_clarify_not_a_default(self):
        model = StubModel(reply=BYPASS_CALL)
        loop, runner = _loop(model, self.db, router=None)
        res = loop.ask("What is the battery temperature?")
        self.assertIn(res.path, ("clarify", "refused"))
        self.assertEqual(runner.runs, 0)
        self.assertIn("Which dates", res.answer)

    def test_l2_abstain_line_from_the_model_is_final(self):
        model = StubModel(reply="ABSTAIN outside_retention")
        loop, runner = _loop(model, self.db, router=None)
        res = loop.ask("Battery temperature on 2026-11-01?")
        self.assertEqual(res.path, "clarify")
        self.assertEqual(runner.runs, 0)

    def test_prompt_is_built_from_the_question_as_asked(self):
        class Capture(StubModel):
            def call_fast(self, messages, grammar, max_tokens, allowed=None, abstain=False, n_probs=None):
                self.seen = messages
                return super().call_fast(messages, grammar, max_tokens, allowed, abstain, n_probs)

        model = Capture(reply="list_dtcs")
        loop, _ = _loop(model, self.db, router=None)
        raw = "Battery temp on 10/5/2026?"
        loop.ask(raw)
        self.assertEqual(model.seen[1]["content"], fc.build_fast_messages(raw)[1]["content"])


class ResultContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()

    @classmethod
    def tearDownClass(cls):
        helpers.cleanup()

    def _pipeline(self, model, router):
        class Llm:
            base = "http://stub"
            timeout = 1.0

            def healthy(self, ttl=5.0):
                return True

        patches = [
            mock.patch.object(pl.Pipeline, "_agent_model", lambda self: model),
            mock.patch.object(pl.Pipeline, "_get_fast_router", lambda self: router),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return pl.Pipeline(self.db, llm=Llm())

    def test_bypass_result_fields(self):
        model = StubModel()
        out = self._pipeline(model, FakeRouter(_decision(True))).ask(
            "battery temperature on 2026-10-05", "synthetic", reference_time=dt.datetime(2026, 10, 21))
        self.assertEqual(out["layer"], "L3_fast_path")
        self.assertEqual(out["safety_status"], {"kind": "grounded", "reason": None})
        self.assertEqual(out["router"]["pred_call"], BYPASS_CALL)
        self.assertIsInstance(out["timings"]["router_ms"], float)
        self.assertEqual(model.calls, 0)

    def test_llm_clarify_result_fields(self):
        model = StubModel(reply="CLARIFY date_window")
        out = self._pipeline(model, FakeRouter(_decision(False))).ask(
            "battery temperature on 2026-10-05", "synthetic", reference_time=dt.datetime(2026, 10, 21))
        self.assertEqual(out["layer"], "L0_L2_llm")
        self.assertEqual(out["safety_status"]["kind"], "clarify")
        self.assertFalse(out["router"]["bypass"])
        self.assertEqual(out["mode"], "clarify")

    def test_rules_only_result_fields_without_a_model(self):
        out = pl.Pipeline(self.db, llm=None).ask(
            "battery temperature on 2026-10-05", "synthetic", reference_time=dt.datetime(2026, 10, 21))
        self.assertEqual(out["layer"], "rules")
        self.assertIsNone(out["router"])
        self.assertIsNone(out["timings"].get("router_ms"))
        self.assertIn(out["safety_status"]["kind"], ("grounded", "abstain", "clarify"))


class ShippedDefaultsTests(unittest.TestCase):
    def test_defaults_are_the_shipped_stack(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("VGPT_")}
        with mock.patch.dict(os.environ, env, clear=True):
            p = pl.Pipeline(":memory:", llm=None)
        self.assertEqual(p.model_name, "Qwen3-0.6B-v4.1-Q4_0.gguf")
        self.assertTrue(p.fast_call)
        self.assertTrue(p.abstain_lines)
        self.assertEqual(pl.SHIPPED_MODEL, "Qwen3-0.6B-v4.1-Q4_0.gguf")

    def test_warm_passes_fast_call(self):
        class Llm:
            base = "http://stub"
            timeout = 1.0

            def healthy(self, ttl=5.0):
                return True

        with mock.patch.dict(os.environ, {"VGPT_FAST_CALL": "1", "VGPT_WARM": "1"}), \
                mock.patch.object(backend.LlamaAgentModel, "warm", autospec=True, return_value=True) as warm:
            pl.Pipeline(helpers.demo_db(), llm=Llm())
        self.assertTrue(warm.called)
        self.assertEqual(warm.call_args.kwargs.get("fast_call"), True)

    def test_env_overrides_restore_the_old_behaviour(self):
        with mock.patch.dict(os.environ, {"VGPT_FAST_CALL": "0", "VGPT_ABSTAIN_LINES": "0"}):
            p = pl.Pipeline(":memory:", llm=None)
        self.assertFalse(p.fast_call)
        self.assertFalse(p.abstain_lines)


if __name__ == "__main__":
    unittest.main()
