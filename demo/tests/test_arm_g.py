"""Unit tests for SignalRetriever, Arm G candidate-narrowed scaffold, and Pipeline integration."""
from __future__ import annotations

import json
import unittest
import os
from unittest import mock

import compact  # bench/compact.py
from demo import llm as llmlib
from demo import signal_retriever
from demo.pipeline import Pipeline
from demo.tests import helpers
from demo.tests.test_pipeline import FakeLLM


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QUERIES_PATH = os.path.join(ROOT, "data", "queries.jsonl")



_RULES_MODE = mock.patch.dict(os.environ, {"VGPT_MODE": "rules"})


def setUpModule():
    """These tests pin the rules-mode pipeline (LLM_CONTRACT.md: rules are the A/B path). Model-first tests: test_agent_pipeline."""
    _RULES_MODE.start()


def tearDownModule():
    _RULES_MODE.stop()


def _legacy_rules(fn):
    """Pins the pre-R2 behaviour: no single-mention fast path and no pre_event precheck. Defaults: test_rules_first_default."""
    return mock.patch.dict(os.environ, {"VGPT_RULES_FIRST": "0", "VGPT_PRE_EVENT_PRECHECK": "0"})(fn)


class SignalRetrieverTests(unittest.TestCase):
    def test_top2_recall_on_all_bench_signal_questions(self):
        ret = signal_retriever.get_retriever()
        checked = 0
        hits_top1 = 0
        hits_top2 = 0
        with open(QUERIES_PATH, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                gold_sig = row["gold"]["arguments"].get("signal")
                if not gold_sig:
                    continue
                checked += 1
                top2 = ret.top_k(row["question"], allowed_signals=llmlib.SIGNALS, k=2)
                if top2[0] == gold_sig:
                    hits_top1 += 1
                if gold_sig in top2:
                    hits_top2 += 1
        self.assertEqual(checked, 160)
        self.assertEqual(hits_top1, 160)
        self.assertEqual(hits_top2, 160)

    def test_battery_level_prefers_soc_pct_over_battery_temp(self):
        ret = signal_retriever.get_retriever()
        top2 = ret.top_k("What was the daily average battery level between 2026-10-03 and 2026-10-07?", k=2)
        self.assertEqual(top2[0], "soc_pct")


class ArmGScaffoldTests(unittest.TestCase):
    def test_arm_g_prompt_and_narrowed_grammar_preserve_colon_head(self):
        seen_prompts = []
        seen_grammars = []

        def reply(prompt, grammar):
            seen_prompts.append(prompt)
            seen_grammars.append(grammar)
            return ' "battery_charge_level"'

        fake = FakeLLM(reply)
        args = llmlib.arm_g_arguments(
            fake,
            "What was the daily average battery level between 2026-10-03 and 2026-10-07?",
            "signal_daily_mean",
            {"start_day": "2026-10-03", "end_day": "2026-10-07"},
            candidates=["soc_pct", "battery_temp_c"],
        )
        self.assertEqual(args, {"signal": "soc_pct", "start_day": "2026-10-03", "end_day": "2026-10-07"})
        self.assertTrue(seen_prompts[0].endswith('"signal":'))
        self.assertIn('"battery_charge_level"', seen_grammars[0])
        self.assertIn('"battery_temperature"', seen_grammars[0])
        self.assertNotIn('"compressor_power"', seen_grammars[0])
        # System prompt includes VSS path & semantic alias mapping for both candidates
        sys_prompt = fake.calls[0][0]["content"]
        self.assertIn("Vehicle.Powertrain.TractionBattery.StateOfCharge.Current", sys_prompt)
        self.assertIn("battery_charge_level", sys_prompt)

    def test_arm_g_pair_grammar_for_signal_before_event(self):
        seen_grammars = []

        def reply(prompt, grammar):
            seen_grammars.append(grammar)
            if prompt.endswith('"signal":'):
                return ' "battery_charge_level"'
            return ' "BATTERY_OVERHEAT_WARN", "signal": "battery_temperature"'

        fake = FakeLLM(reply)
        args = llmlib.arm_g_arguments(
            fake,
            "What was the battery temperature 15 minutes before the overheat warning on 2026-10-05?",
            "signal_before_event",
            {"day": "2026-10-05", "minutes_before": 15},
            candidates=["battery_temp_c", "soc_pct"],
            event_type=None,
        )
        self.assertEqual(args["event_type"], "BATTERY_OVERHEAT_WARN")
        self.assertEqual(args["signal"], "battery_temp_c")
        self.assertIn('"battery_temperature"', seen_grammars[0])
        self.assertNotIn('"vehicle_speed"', seen_grammars[0])


class ArmGPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()

    @classmethod
    def tearDownClass(cls):
        helpers.cleanup()

    @_legacy_rules
    def test_pipeline_arm_g_uses_narrowed_grammar_while_arm_f_uses_full_grammar(self):
        grammars_g = []

        def reply_g(prompt, grammar):
            grammars_g.append(grammar)
            return ' "battery_charge_level"'

        q = "What was the daily average battery level from 2026-10-03 to 2026-10-07?"
        # Without explicit "state of charge" keyword, Arm F / Arm G both invoke the model when healthy
        res_g = Pipeline(self.db, llm=FakeLLM(reply_g), use_trained_router=True, use_vss_retriever=True).ask(q, "synthetic")
        self.assertEqual(res_g["status"], "ok")
        self.assertEqual(res_g["args"]["signal"], "soc_pct")
        self.assertTrue(grammars_g)
        self.assertNotIn('"vehicle_speed"', grammars_g[0])

        grammars_f = []

        def reply_f(prompt, grammar):
            grammars_f.append(grammar)
            return ' "soc_pct"'

        res_f = Pipeline(self.db, llm=FakeLLM(reply_f), use_trained_router=False, use_vss_retriever=False).ask(q, "synthetic")
        self.assertEqual(res_f["status"], "ok")
        self.assertEqual(res_f["args"]["signal"], "soc_pct")
        self.assertEqual(grammars_f[0], compact.SIGNAL_Q_GRAMMAR)


if __name__ == "__main__":
    unittest.main()
