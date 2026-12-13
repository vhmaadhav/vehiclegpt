"""Pipeline end to end, with the model mocked: constrained slots, fallbacks, refusals."""
from __future__ import annotations

import os
import unittest
from unittest import mock

import compact  # bench/compact.py
import router  # bench/router.py

from demo import llm as llmlib
from demo import pipeline
from demo.pipeline import Pipeline
from demo.tests import helpers



_RULES_MODE = mock.patch.dict(os.environ, {"VGPT_MODE": "rules"})


def setUpModule():
    """These tests pin the rules-mode pipeline (LLM_CONTRACT.md: rules are the A/B path). Model-first tests: test_agent_pipeline."""
    _RULES_MODE.start()


def tearDownModule():
    _RULES_MODE.stop()


def _legacy_rules(fn):
    """Pins the pre-R2 behaviour: no single-mention fast path and no pre_event precheck. Defaults: test_rules_first_default."""
    return mock.patch.dict(os.environ, {"VGPT_RULES_FIRST": "0", "VGPT_PRE_EVENT_PRECHECK": "0"})(fn)


class FakeLLM:
    """Stands in for llama-server. ``reply(prompt, grammar)`` returns the model's text."""

    def __init__(self, reply, healthy=True, template_error=None):
        self._reply = reply
        self._healthy = healthy
        self._template_error = template_error
        self.calls = []

    def healthy(self, ttl=5.0):
        return self._healthy

    def apply_template(self, messages):
        if self._template_error:
            raise self._template_error
        self.calls.append(messages)
        return "<PROMPT>"

    def complete(self, prompt, grammar, n_predict):
        self.calls.append((prompt, grammar))
        return self._reply(prompt, grammar), {}


def reply_by_head(prompt, grammar):
    if prompt.endswith('"event_type":') and "signal" in grammar:
        return ' "BATTERY_OVERHEAT_WARN", "signal": "battery_temp_c"'
    if prompt.endswith('"event_type":'):
        return ' "ADAS_DISENGAGE"'
    if prompt.endswith('"signal":'):
        return ' "soc_pct"'
    raise AssertionError("unexpected prompt tail: " + prompt[-40:])


SLOTS = {"start_day": "2026-10-03", "end_day": "2026-10-05"}


class ArmFReplyTests(unittest.TestCase):
    def test_single_field_reply_is_checked_against_the_catalogue(self):
        fake = FakeLLM(lambda p, g: ' "not_a_signal"')
        with self.assertRaises(llmlib.ModelError):
            llmlib.arm_f_arguments(fake, [], "signal_daily_mean", SLOTS)
        fake = FakeLLM(lambda p, g: ' "range_km"')
        self.assertEqual(llmlib.arm_f_arguments(fake, [], "signal_daily_mean", SLOTS),
                         {"signal": "range_km", **SLOTS})

    def test_pair_reply_is_checked_against_the_catalogue(self):
        slots = {"day": "2026-10-04", "minutes_before": 20}
        fake = FakeLLM(lambda p, g: ' "ADAS_DISENGAGE", "signal": "nope"')
        with self.assertRaises(llmlib.ModelError):
            llmlib.arm_f_arguments(fake, [], "signal_before_event", slots)
        fake = FakeLLM(lambda p, g: ' "ADAS_DISENGAGE", "signal": "speed_kmh"')
        self.assertEqual(llmlib.arm_f_arguments(fake, [], "signal_before_event", slots),
                         {"event_type": "ADAS_DISENGAGE", "signal": "speed_kmh", **slots})

    def test_questions_naming_signals_outside_the_bench_prompt_skip_the_model(self):
        fake = FakeLLM(reply_by_head)
        r = Pipeline(helpers.demo_db(), llm=fake).ask(
            "What was the average compressor power from 2026-10-03 to 2026-10-05?", "mach_e")
        self.assertEqual(r["path"]["kind"], "rules")
        self.assertIn("compressor_power_w", r["path"]["fallback"])
        self.assertEqual(fake.calls, [])
        self.assertEqual(pipeline.beyond_bench_prompt("Show the cruise state changes"), "CRUISE_STATE_CHANGE")
        self.assertIsNone(pipeline.beyond_bench_prompt("What was the daily average speed?"))


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()

    @classmethod
    def tearDownClass(cls):
        helpers.cleanup()

    def pipe(self, llm=None):
        return Pipeline(self.db, llm=llm)

    @_legacy_rules
    def test_model_fills_signal_slot_and_path_is_model(self):
        fake = FakeLLM(reply_by_head)
        r = self.pipe(fake).ask("What was the state of charge trend from 2026-10-03 to 2026-10-05?")
        self.assertEqual(r["path"]["kind"], "model")
        self.assertEqual(r["args"], {"signal": "soc_pct", "start_day": "2026-10-03", "end_day": "2026-10-05"})
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["envelope"]["tool"], "signal_daily_mean")

    @_legacy_rules
    def test_model_fills_event_pair_for_before_event(self):
        # No keyword rule matches "takeovers", so the model still fills the event and signal pair.
        fake = FakeLLM(reply_by_head)
        r = self.pipe(fake).ask("What was the average speed in the 20 minutes before the first "
                                "driver takeovers on 2026-10-04?")
        self.assertEqual(r["family"], "signal_before_event")
        self.assertEqual(r["args"], {"event_type": "BATTERY_OVERHEAT_WARN", "signal": "battery_temp_c",
                                     "day": "2026-10-04", "minutes_before": 20})
        self.assertEqual(r["path"]["kind"], "model")
        self.assertNotIn("event_type_source", r["path"])

    @_legacy_rules
    def test_rejected_model_reply_falls_back_to_rules(self):
        fake = FakeLLM(lambda p, g: ' "not_a_signal"')
        r = self.pipe(fake).ask("What was the daily average battery temperature between 2026-10-03 and 2026-10-07?")
        self.assertEqual(r["path"]["kind"], "rules")
        self.assertIn("model reply rejected", r["path"]["fallback"])
        self.assertEqual(r["args"]["signal"], "battery_temp_c")
        self.assertEqual(r["status"], "ok")

    def test_model_transport_error_falls_back_to_rules(self):
        fake = FakeLLM(reply_by_head, template_error=OSError("connection reset"))
        r = self.pipe(fake).ask("What was the daily average speed from 2026-10-03 to 2026-10-05?")
        self.assertEqual(r["path"]["kind"], "rules")
        self.assertEqual(r["args"]["signal"], "speed_kmh")

    @_legacy_rules
    def test_server_down_means_rules_only(self):
        fake = FakeLLM(reply_by_head, healthy=False)
        r = self.pipe(fake).ask("What was the daily average speed from 2026-10-03 to 2026-10-05?")
        self.assertEqual(r["path"], {"kind": "rules"})
        self.assertEqual(fake.calls, [])  # the model was never called

    def test_no_llm_object_means_rules_only(self):
        r = self.pipe(None).ask("What was the daily average speed from 2026-10-03 to 2026-10-05?")
        self.assertEqual(r["path"]["kind"], "rules")
        self.assertEqual(r["status"], "ok")

    def test_router_family_is_kept_when_an_event_is_named_without_a_signal(self):
        # The event-mention override is gone: the family is the router's, and no route note is set.
        r = self.pipe(None).ask("Show the cruise state changes from 2026-10-01 to 2026-10-02.", "mach_e")
        self.assertEqual(r["family"], "signal_daily_mean")
        self.assertNotIn("route_note", r["path"])
        self.assertEqual(r["status"], "unsupported")
        self.assertIn("Name a signal", r["spoken"])

    def test_ambiguous_signals_refused_before_any_query(self):
        fake = FakeLLM(reply_by_head)
        r = self.pipe(fake).ask("Compare battery temperature and state of charge from 2026-10-03 to 2026-10-07.")
        self.assertEqual(r["status"], "ambiguous")
        self.assertIn("more than one signal", r["spoken"])
        self.assertEqual(fake.calls, [])

    def test_unsupported_questions(self):
        for q in ("Why is the sky blue?", "What is the weather today?", "Predict the range next week"):
            with self.subTest(q=q):
                r = self.pipe(None).ask(q)
                self.assertEqual(r["status"], "unsupported")
                self.assertIsNone(r["envelope"]["sql_template"])

    def test_why_range_drop_routes_to_explain_change(self):
        r = self.pipe(None).ask("Why did my range drop?", "ev_diag")
        self.assertEqual(r["family"], "explain_change")
        self.assertEqual(r["status"], "ok")
        self.assertIsNotNone(r["chart"])
        self.assertEqual(r["chart"]["type"], "attribution_bars")

    def test_missing_dates_are_explained(self):
        r = self.pipe(None).ask("What was the daily average speed?")
        self.assertEqual(r["status"], "unsupported")
        self.assertIn("Give the dates", r["spoken"])

    def test_missing_signal_in_rules_path_is_explained(self):
        r = self.pipe(None).ask("Show me the trend from 2026-10-03 to 2026-10-05.")
        self.assertEqual(r["status"], "unsupported")
        self.assertIn("Name a signal", r["spoken"])

    def test_empty_question_and_unknown_vehicle(self):
        self.assertEqual(self.pipe(None).ask("   ")["status"], "unsupported")
        self.assertEqual(self.pipe(None).ask("daily average speed 2026-10-01 to 2026-10-02", "tesla")["status"],
                         "unsupported")

    def test_mach_e_selector_reads_recorded_sources(self):
        r = self.pipe(None).ask("What was the daily average battery temperature from 2026-10-01 to 2026-10-02?",
                                "mach_e")
        self.assertEqual(r["vehicle"], "MACH-E-REC")
        self.assertEqual({s["kind"] for s in r["envelope"]["sources"]}, {"recorded"})

    def test_latency_split_present(self):
        r = self.pipe(FakeLLM(reply_by_head)).ask("What was the daily average speed from 2026-10-03 to 2026-10-05?")
        self.assertEqual(set(r["timings"]), {"model_ms", "query_ms", "total_ms"})
        self.assertGreaterEqual(r["timings"]["total_ms"], r["timings"]["query_ms"])


class EventTypeRuleTests(unittest.TestCase):
    """The keyword rule sets the event type on the event families; the model keeps the tool and
    the signal, and falls back to the model (or phrase match) when no rule matches."""

    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()

    @classmethod
    def tearDownClass(cls):
        helpers.cleanup()

    def test_each_keyword_fires_its_event_type(self):
        cases = {
            "BATTERY_OVERHEAT_WARN": ["Show the overheat warnings from 2026-10-01 to 2026-10-03.",
                                      "Show the overheating warnings from 2026-10-01 to 2026-10-03.",
                                      "Count the temperature warning events from 2026-10-01 to 2026-10-03.",
                                      "Show the over-temperature events from 2026-10-01 to 2026-10-03."],
            "ADAS_DISENGAGE": ["Show the ADAS events from 2026-10-01 to 2026-10-03.",
                               "Show the disengage events from 2026-10-01 to 2026-10-03.",
                               "Show the disengagement events from 2026-10-01 to 2026-10-03.",
                               "Show the takeover events from 2026-10-01 to 2026-10-03."],
        }
        for event, questions in cases.items():
            for q in questions:
                with self.subTest(q=q):
                    self.assertEqual(pipeline.event_type_from_rule(q), event)

    def test_keywords_are_case_insensitive(self):
        self.assertEqual(pipeline.event_type_from_rule("OVERHEATING alerts on 2026-10-02"),
                         "BATTERY_OVERHEAT_WARN")
        self.assertEqual(pipeline.event_type_from_rule("adas takeovers on 2026-10-02"), "ADAS_DISENGAGE")

    def test_no_keyword_gives_no_rule_value(self):
        for q in ("Show the cruise state changes from 2026-10-01 to 2026-10-02.",
                  "Show the takeovers events from 2026-10-01 to 2026-10-02.",
                  "What was the daily average battery temperature from 2026-10-01 to 2026-10-02?"):
            with self.subTest(q=q):
                self.assertIsNone(pipeline.event_type_from_rule(q))

    def test_two_event_types_in_one_question_give_no_rule_value(self):
        self.assertIsNone(pipeline.event_type_from_rule(
            "Show the ADAS takeovers and the overheat warnings on 2026-10-02."))

    @_legacy_rules
    def test_no_keyword_falls_back_to_the_model(self):
        # "takeovers" is a phrase, not a rule keyword, and the word "events" routes to find_events.
        fake = FakeLLM(lambda p, g: ' "BATTERY_OVERHEAT_WARN"')
        r = Pipeline(self.db, llm=fake).ask("Show the driver takeovers events from 2026-10-01 to 2026-10-03.")
        self.assertEqual(r["family"], "find_events")
        self.assertEqual(r["path"]["kind"], "model")
        self.assertNotIn("event_type_source", r["path"])
        self.assertEqual(r["args"]["event_type"], "BATTERY_OVERHEAT_WARN")  # the model's choice
        self.assertTrue(fake.calls)

    def test_find_events_rule_fills_the_only_enum_slot_with_no_model_call(self):
        fake = FakeLLM(lambda p, g: ' "BATTERY_OVERHEAT_WARN"')
        r = Pipeline(self.db, llm=fake).ask("Show the overheat warnings from 2026-10-01 to 2026-10-03.")
        self.assertEqual(fake.calls, [])
        self.assertEqual(r["family"], "find_events")
        self.assertEqual(r["args"], {"event_type": "BATTERY_OVERHEAT_WARN",
                                     "start_day": "2026-10-01", "end_day": "2026-10-03"})
        self.assertEqual(r["path"]["event_type_source"], "rule")
        self.assertEqual(r["status"], "ok")

    @_legacy_rules
    def test_signal_before_event_rule_asks_the_model_for_the_signal_only(self):
        fake = FakeLLM(lambda p, g: ' "speed_kmh"')
        r = Pipeline(self.db, llm=fake).ask("What was the average speed in the 20 minutes before the "
                                            "first overheating alert on 2026-10-04?")
        self.assertEqual(r["family"], "signal_before_event")
        self.assertEqual(r["args"], {"event_type": "BATTERY_OVERHEAT_WARN", "signal": "speed_kmh",
                                     "day": "2026-10-04", "minutes_before": 20})
        self.assertEqual(r["path"], {"kind": "model", "model": "Qwen3-0.6B-v4.1-Q4_0.gguf",
                                     "event_type_source": "rule"})
        completions = [c for c in fake.calls if isinstance(c, tuple)]  # (prompt, grammar) pairs
        self.assertEqual(len(completions), 1)  # one model call, for the signal
        prompt, grammar = completions[0]
        self.assertTrue(prompt.endswith('"event_type": "BATTERY_OVERHEAT_WARN", "signal":'))
        self.assertEqual(grammar, compact.SIGNAL_Q_GRAMMAR)

    def test_rule_does_not_change_the_tool(self):
        questions = ("Show the overheat warnings from 2026-10-01 to 2026-10-03.",
                     "Show the ADAS events from 2026-10-01 to 2026-10-03.",
                     "What was the average speed in the 20 minutes before the first ADAS takeover "
                     "on 2026-10-04?")
        for q in questions:
            with self.subTest(q=q):
                family = router.route(q)
                self.assertIsNotNone(pipeline.event_type_from_rule(q))
                for llm in (None, FakeLLM(reply_by_head)):
                    r = Pipeline(self.db, llm=llm).ask(q)
                    self.assertEqual(r["family"], family)
                    self.assertEqual(r["envelope"]["tool"], family)

    def test_rule_value_is_used_when_the_model_is_down(self):
        r = Pipeline(self.db, llm=None).ask("Show the overheat warnings from 2026-10-01 to 2026-10-03.")
        self.assertEqual(r["args"]["event_type"], "BATTERY_OVERHEAT_WARN")
        self.assertEqual(r["path"], {"kind": "rules", "event_type_source": "rule"})


if __name__ == "__main__":
    unittest.main()
