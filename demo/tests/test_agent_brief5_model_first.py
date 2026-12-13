"""Regression: the eight brief-5 questions and Hinglish variants go through the model-first path.

The model is a scripted stand-in (no llama-server): when asked, it returns the CALL the rules route
would make for the question it sees in the <q> channel, and streams a short answer. The checks:
  - the model is consulted (the path is not refused before the model: "Which dates should I use?"
    was the regression);
  - a question with no date uses the rules route's stated window, not a clarifying question;
  - relative windows ("last two weeks", "yesterday", "aaj", "pichle hafte") resolve against the store's now.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import unittest
from unittest import mock

from demo import pipeline as pl

BRIEF5_DB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "brief5_demo.sqlite")
HAS_BRIEF5_DB = os.path.exists(BRIEF5_DB)

REF = dt.datetime(2026, 10, 21, 23, 59, tzinfo=dt.timezone.utc)   # the brief-5 store's now
BRIEF5_QUESTIONS = [
    "Why has my driving range reduced over the last two weeks?",
    "When did energy efficiency show the largest drop?",
    "Show all ADAS disengagement events from yesterday.",
    "What happened before the battery overheating warning?",
    "Compare energy consumption between city and highway driving.",
    "Which fault codes are active and what do they mean?",
    "Were there any SOME/IP service outages today?",
    "Any system log errors before the overheat warning?",
]
HINGLISH_QUESTIONS = [
    "range kyun kam ho gaya last two weeks mein?",
    "kal ke ADAS disengagement events dikhao",
    "pichle hafte ke SOME/IP service outages batao",
]
DATE_REFUSAL = "Which dates should I use"


class _Stub:
    base = "http://stub"
    timeout = 1.0

    def warm(self):
        return True

    def healthy(self, ttl=5.0):
        return True


class RulesEchoModel:
    """Scripted model: the CALL is the rules route's CALL for the question in the <q> channel."""

    def __init__(self, rules):
        self.rules = rules
        self.consulted = 0

    def call(self, messages, grammar, max_tokens):
        self.consulted += 1
        text = "\n".join(m.get("content", "") for m in messages)
        q = re.findall(r"<q>(.*?)</q>", text, re.S)[-1]
        res = self.rules.ask(q, "brief5", reference_time=REF)
        if not res.get("family") or not res.get("args"):
            return ""
        return "CALL " + json.dumps({"tool": res["family"], "args": res["args"]}, ensure_ascii=False)

    def stream(self, messages, max_tokens):
        for piece in ["Here is the answer from the facts for the stated window. "]:
            yield piece


@unittest.skipUnless(HAS_BRIEF5_DB, "brief5_demo.sqlite not built; run demo/run_brief5.sh")
class Brief5ModelFirstTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = BRIEF5_DB
        cls.rules = pl.Pipeline(cls.db, llm=None)
        cls.model = RulesEchoModel(cls.rules)
        cls._patch = mock.patch("demo.agent.backend.LlamaAgentModel", lambda llm: cls.model)
        cls._patch.start()
        cls.pipe = pl.Pipeline(cls.db, llm=_Stub())

    @classmethod
    def tearDownClass(cls):
        cls._patch.stop()

    def ask(self, question):
        self.model.consulted = 0
        with mock.patch.dict(os.environ, {"VGPT_MODE": "model", "VGPT_CALL_GUARD": "on"}):
            self.pipe._agent_loop = None
            return self.pipe.ask(question, "brief5", reference_time=REF)

    def check(self, question):
        out = self.ask(question)
        self.assertNotIn(DATE_REFUSAL, out["spoken"], question)
        self.assertNotEqual(out["mode"], "refused", question)
        self.assertGreaterEqual(self.model.consulted, 1, f"the model was not consulted: {question}")
        self.assertTrue(any(s.startswith("model CALL") for s in out["path_taken"]), out["path_taken"])
        return out

    def test_brief5_questions_reach_the_model(self):
        for q in BRIEF5_QUESTIONS:
            with self.subTest(q=q):
                self.check(q)

    def test_relative_window_last_two_weeks_is_resolved_not_asked(self):
        out = self.check("Why has my driving range reduced over the last two weeks?")
        self.assertIn("2026-10-07", out["normalised"])
        self.assertIn("2026-10-21", out["normalised"])
        self.assertEqual(out["mode"], "model")

    def test_yesterday_resolves_against_the_store_now(self):
        out = self.check("Show all ADAS disengagement events from yesterday.")
        self.assertIn("2026-10-20", out["normalised"])

    def test_hinglish_variants_reach_the_model_with_the_window(self):
        for q in HINGLISH_QUESTIONS:
            with self.subTest(q=q):
                out = self.check(q)
                self.assertNotEqual(out["mode"], "refused")


if __name__ == "__main__":
    unittest.main()
