"""CALL candidate narrowing (VGPT_CALL_TOPK): the grammar's format is unchanged, the tool and signal
sets are narrowed, and the full catalogue is used when the router is not confident or TOPK is 0."""
from __future__ import annotations

import datetime as dt
import json
import os
import unittest
from unittest import mock

from demo import catalogue as cat
from demo.agent import candidates as C
from demo.agent import catalogue as acat
from demo.agent import grammar as G
from demo.agent import loop as L
from demo.tests import helpers
from demo.tests.test_agent_loop import NOW, REF

RANGE_Q = "Why has my driving range reduced over the last two weeks?"


class GrammarFormatTests(unittest.TestCase):
    def test_full_narrowing_is_byte_identical_to_the_frozen_grammar(self):
        self.assertEqual(C.narrowed_grammar(acat.tool_names()), G.build_gbnf())

    def test_one_tool_and_its_signal_only(self):
        text = C.narrowed_grammar(("signal_daily_mean",), signals=("soc_pct", "speed_kmh"))
        self.assertIn('call ::= call-signal-daily-mean\n', text)
        self.assertNotIn("call-largest-daily-drop", text)
        self.assertIn('"\\"" ("soc_pct" | "speed_kmh") "\\""', text)
        self.assertNotIn("battery_temp_c", text)

    def test_same_rule_names_and_literals_as_the_frozen_builder(self):
        full = G.build_gbnf()
        for rule in ("root ::=", "quoted-day ::=", "int-minutes ::=", "int-window ::=", "call-signal-daily-mean ::="):
            self.assertIn(rule, full)
            self.assertIn(rule, C.narrowed_grammar(("signal_daily_mean",)))


class SelectTests(unittest.TestCase):
    def test_top_k_zero_means_the_full_catalogue(self):
        self.assertIsNone(C.select(RANGE_Q, "explain_change", k=0))

    def test_topk_setting_reads_the_env(self):
        with mock.patch.dict(os.environ, {"VGPT_CALL_TOPK": "3"}):
            self.assertEqual(C.topk_setting(), 3)
        with mock.patch.dict(os.environ, {"VGPT_CALL_TOPK": "0"}):
            self.assertEqual(C.topk_setting(), 0)
        with mock.patch.dict(os.environ, {"VGPT_CALL_TOPK": "5"}):
            self.assertEqual(C.topk_setting(), 5)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VGPT_CALL_TOPK", None)
            self.assertEqual(C.topk_setting(), 0)

    def test_always_on_narrowing_has_no_confidence_gate(self):
        class Flat:
            def rank(self, q, k):
                return [("signal_daily_mean", 0.2), ("trip_summary", 0.19), ("list_dtcs", 0.18)]
        self.assertIsNotNone(C.select("hello", None, k=3, router=Flat()))

    def test_confident_router_gives_top_three_plus_the_rules_tool(self):
        class Sure:
            def rank(self, q, k):
                return [("signal_daily_mean", 0.9), ("trip_summary", 0.05), ("list_dtcs", 0.03)]

        class Sig:
            def top_k(self, q, allowed_signals=None, k=2):
                return ["soc_pct", "speed_kmh"]

        c = C.select("q", "explain_change", k=3, router=Sure(), retriever=Sig())
        self.assertEqual(c.tools, ("signal_daily_mean", "trip_summary", "list_dtcs", "explain_change"))
        self.assertEqual(c.signals, ("soc_pct", "speed_kmh"))
        self.assertIn("call-explain-change", c.grammar)
        self.assertNotIn("call-compare-modes", c.grammar)


class LoopCandidateTests(unittest.TestCase):
    """The CALL grammar the model receives is the candidate grammar; the prompt bytes do not change."""

    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        cls.runner = staticmethod(L.default_run_tool(cls.db, "synthetic"))

    @classmethod
    def tearDownClass(cls):
        helpers.cleanup()

    class Recording:
        def __init__(self, reply):
            self.reply = reply
            self.grammars = []
            self.prompts = []

        def call(self, messages, grammar, max_tokens):
            self.grammars.append(grammar)
            self.prompts.append(json.dumps(messages, sort_keys=True))
            return self.reply

        def stream(self, messages, max_tokens):
            yield "x"

    def test_candidate_grammar_is_passed_and_prompt_is_unchanged(self):
        from demo.agent import prompt as prompt_mod

        cand = C.Candidates(tools=("signal_daily_mean",), signals=("battery_temp_c",),
                            grammar=C.narrowed_grammar(("signal_daily_mean",), signals=("battery_temp_c",)),
                            top_confidence=0.9, rules_tool="signal_daily_mean")
        model = self.Recording('CALL {"tool":"signal_daily_mean","args":{"signal":"battery_temp_c",'
                               '"start_day":"2026-10-03","end_day":"2026-10-07"}}')
        loop = L.AgentLoop(model=model, run_tool=self.runner, reference_day=REF, now_iso=NOW,
                           candidates=lambda _t: cand)
        res = loop.ask("battery temperature between 2026-10-03 and 2026-10-07")
        self.assertEqual(model.grammars[0], cand.grammar)
        self.assertEqual(res.candidates, ["signal_daily_mean"])
        expected = json.dumps(prompt_mod.build_messages(res.normalised), sort_keys=True)
        self.assertEqual(model.prompts[0].replace(" ", ""), expected.replace(" ", ""))

    def test_no_candidates_keeps_the_full_grammar(self):
        model = self.Recording("not a call")
        loop = L.AgentLoop(model=model, run_tool=self.runner, reference_day=REF, now_iso=NOW,
                           candidates=lambda _t: None)
        loop.ask("battery temperature between 2026-10-03 and 2026-10-07")
        self.assertEqual(model.grammars[0], G.build_gbnf())


if __name__ == "__main__":
    unittest.main()
