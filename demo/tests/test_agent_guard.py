"""The CALL guard (LLM_CONTRACT.md s.1, hybrid safety net): VGPT_CALL_GUARD=on|off.

A scripted model stands in for the base model. The guard only fires when the rules route is
high-confidence; a disagreement is logged and the rule CALL is used. With the guard off the model's
own CALL is used, so the fine-tuned model can be measured alone.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import unittest
from unittest import mock

from demo import catalogue as cat
from demo.agent import loop as L
from demo.tests import helpers
from demo.tests.test_agent_loop import BATTERY_CALL, NOW, REF, ScriptedModel

Q = "battery temperature between 2026-10-03 and 2026-10-07"
RULE = ("signal_daily_mean", {"signal": "battery_temp_c", "start_day": "2026-10-03", "end_day": "2026-10-07"})
WRONG_SIGNAL_CALL = BATTERY_CALL.replace("battery_temp_c", "soc_pct")
WRONG_TOOL_CALL = ('CALL {"tool":"largest_daily_drop","args":{"signal":"battery_temp_c",'
                   '"start_day":"2026-10-03","end_day":"2026-10-07"}}')


class CallGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        cls.runner = staticmethod(L.default_run_tool(cls.db, "synthetic"))

    @classmethod
    def tearDownClass(cls):
        helpers.cleanup()

    def loop(self, calls, guard=lambda _t: RULE):
        model = ScriptedModel(list(calls))
        return L.AgentLoop(model=model, run_tool=self.runner, reference_day=REF, now_iso=NOW, guard=guard)

    def test_guard_on_replaces_a_disagreeing_model_call_and_records_both(self):
        with mock.patch.dict(os.environ, {"VGPT_CALL_GUARD": "on"}):
            res = self.loop([WRONG_SIGNAL_CALL]).ask(Q)
        self.assertEqual(res.path, "model")
        self.assertEqual(res.tool, "signal_daily_mean")
        self.assertEqual(res.args["signal"], "battery_temp_c")
        self.assertTrue(res.guard["applied"])
        self.assertFalse(res.guard["agree"])
        self.assertIn("soc_pct", res.guard["model_call"])
        self.assertIn("battery_temp_c", res.guard["rule_call"])
        self.assertIn("soc_pct", res.model_raw)  # the model's own reply is kept for measurement

    def test_guard_on_replaces_a_wrong_tool(self):
        with mock.patch.dict(os.environ, {"VGPT_CALL_GUARD": "on"}):
            res = self.loop([WRONG_TOOL_CALL]).ask(Q)
        self.assertEqual(res.tool, "signal_daily_mean")
        self.assertTrue(res.guard["applied"])

    def test_guard_on_agreeing_call_is_not_applied(self):
        with mock.patch.dict(os.environ, {"VGPT_CALL_GUARD": "on"}):
            res = self.loop([BATTERY_CALL]).ask(Q)
        self.assertEqual(res.path, "model")
        self.assertTrue(res.guard["agree"])
        self.assertFalse(res.guard["applied"])

    def test_guard_on_fills_an_invalid_model_reply_from_the_rule(self):
        with mock.patch.dict(os.environ, {"VGPT_CALL_GUARD": "on"}):
            res = self.loop(["not a call", "still not"]).ask(Q)
        self.assertEqual(res.path, "model")
        self.assertEqual(res.tool, "signal_daily_mean")
        self.assertTrue(res.guard["applied"])

    def test_guard_off_uses_the_model_call_even_when_it_disagrees(self):
        with mock.patch.dict(os.environ, {"VGPT_CALL_GUARD": "off"}):
            res = self.loop([WRONG_SIGNAL_CALL]).ask(Q)
        self.assertEqual(res.path, "model")
        self.assertEqual(res.args["signal"], "soc_pct")
        self.assertEqual(res.guard, {})

    def test_guard_off_invalid_reply_still_falls_back(self):
        with mock.patch.dict(os.environ, {"VGPT_CALL_GUARD": "off"}):
            res = self.loop(["not a call", "still not"]).ask(Q)
        self.assertNotEqual(res.path, "model")
        self.assertIn("invalid CALL", res.reason)

    def test_no_confident_rule_means_no_guard(self):
        with mock.patch.dict(os.environ, {"VGPT_CALL_GUARD": "on"}):
            res = self.loop([WRONG_SIGNAL_CALL], guard=lambda _t: None).ask(Q)
        self.assertEqual(res.args["signal"], "soc_pct")
        self.assertEqual(res.guard, {})

    def test_default_is_on(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VGPT_CALL_GUARD", None)
            self.assertTrue(L.call_guard_on())
        with mock.patch.dict(os.environ, {"VGPT_CALL_GUARD": "OFF"}):
            self.assertFalse(L.call_guard_on())

    def test_pipeline_guard_uses_rules_route_when_confident(self):
        """End to end through Pipeline: the rules fast path (one signal named) is the guard's rule."""
        from demo.pipeline import Pipeline
        from demo.tests.test_agent_pipeline import StubLlm
        model = ScriptedModel([WRONG_SIGNAL_CALL])
        with mock.patch("demo.agent.backend.LlamaAgentModel", lambda llm: model), \
                mock.patch.dict(os.environ, {"VGPT_MODE": "model", "VGPT_CALL_GUARD": "on", "VGPT_FAST_CALL": "0"}):
            out = Pipeline(self.db, llm=StubLlm()).ask(Q, "synthetic", reference_time=dt.datetime(2026, 10, 21))
        self.assertEqual(out["mode"], "model")
        self.assertEqual(out["family"], "signal_daily_mean")
        self.assertEqual(out["args"]["signal"], "battery_temp_c")
        self.assertTrue(out["guard"]["applied"])
        self.assertIn("soc_pct", out["model_raw"])
        json.dumps(out["guard"])  # serialisable for the SSE final event


if __name__ == "__main__":
    unittest.main()
