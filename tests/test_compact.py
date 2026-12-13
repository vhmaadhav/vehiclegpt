"""Unit tests for arm D (compact output): deterministic extraction, assembly and fallback.

Run: python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import os
import random
import sqlite3
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))

import compact  # noqa: E402
import make_dataset  # noqa: E402
import router  # noqa: E402
import run_eval  # noqa: E402
import vehicle_tools as vt  # noqa: E402


class FakeLLM:
    """Stands in for run_eval.LLM. Returns canned replies and records the request kwargs."""

    def __init__(self, reply: str):
        self.reply = reply
        self.calls = []
        self.last_timings = {}

    def chat(self, messages, schema=None, max_tokens=160, timeout=300, grammar=None):
        self.calls.append({"messages": messages, "schema": schema, "grammar": grammar,
                           "max_tokens": max_tokens})
        self.last_timings = {"prompt_n": 7, "prompt_ms": 1.5, "predicted_n": 3,
                             "predicted_ms": 4.5, "predicted_per_second": 10.0}
        return self.reply, 0.01, self.last_timings


class TestExtraction(unittest.TestCase):
    def test_two_dates_earlier_is_start(self):
        q = "What was the daily average speed between 2026-10-12 and 2026-10-03?"
        slots, reason = compact.extract_slots(q, "signal_daily_mean")
        self.assertIsNone(reason)
        self.assertEqual(slots, {"start_day": "2026-10-03", "end_day": "2026-10-12"})

    def test_two_dates_in_order(self):
        q = "Show all ADAS_DISENGAGE events from 2026-10-02 to 2026-10-09."
        slots, _ = compact.extract_slots(q, "find_events")
        self.assertEqual(slots, {"start_day": "2026-10-02", "end_day": "2026-10-09"})

    def test_before_event_uses_single_date_and_minutes(self):
        q = "What was the average soc_pct in the 15 minutes before the first ADAS_DISENGAGE on 2026-10-05?"
        slots, reason = compact.extract_slots(q, "signal_before_event")
        self.assertIsNone(reason)
        self.assertEqual(slots, {"day": "2026-10-05", "minutes_before": 15})

    def test_minutes_without_space_and_short_form(self):
        q = "Give the mean range_km for the 30min leading up to the first overheating alert on 2026-10-04."
        slots, _ = compact.extract_slots(q, "signal_before_event")
        self.assertEqual(slots["minutes_before"], 30)

    def test_no_date_falls_back(self):
        slots, reason = compact.extract_slots("Show the speed trend over the last week.", "signal_daily_mean")
        self.assertIsNone(slots)
        self.assertEqual(reason, "no_date")

    def test_one_date_for_range_falls_back(self):
        slots, reason = compact.extract_slots("Speed on 2026-10-03 only?", "signal_daily_mean")
        self.assertIsNone(slots)
        self.assertEqual(reason, "dates=1")

    def test_three_dates_fall_back(self):
        q = "Compare 2026-10-01, 2026-10-02 and 2026-10-03 for range_km."
        slots, reason = compact.extract_slots(q, "compare_modes")
        self.assertIsNone(slots)
        self.assertEqual(reason, "dates=3")

    def test_before_event_no_minutes_falls_back(self):
        q = "What was the average soc_pct before the first ADAS_DISENGAGE on 2026-10-05?"
        slots, reason = compact.extract_slots(q, "signal_before_event")
        self.assertIsNone(slots)
        self.assertEqual(reason, "no_minutes")

    def test_before_event_minutes_out_of_range_falls_back(self):
        q = "Mean soc_pct for the 300 min before the first ADAS_DISENGAGE on 2026-10-05?"
        slots, reason = compact.extract_slots(q, "signal_before_event")
        self.assertIsNone(slots)
        self.assertEqual(reason, "minutes_out_of_range")

    def test_before_event_two_dates_falls_back(self):
        q = "Mean soc_pct for the 10 min before ADAS_DISENGAGE on 2026-10-05 and 2026-10-06?"
        slots, reason = compact.extract_slots(q, "signal_before_event")
        self.assertIsNone(slots)
        self.assertEqual(reason, "dates=2")


class TestModelFields(unittest.TestCase):
    def test_single_field(self):
        self.assertEqual(compact.parse_model_fields("range_km", "compare_modes"),
                         {"signal": "range_km"})
        self.assertEqual(compact.parse_model_fields("BATTERY_OVERHEAT_WARN", "find_events"),
                         {"event_type": "BATTERY_OVERHEAT_WARN"})

    def test_two_fields_in_order(self):
        self.assertEqual(
            compact.parse_model_fields("ADAS_DISENGAGE battery_temp_c", "signal_before_event"),
            {"event_type": "ADAS_DISENGAGE", "signal": "battery_temp_c"})

    def test_rejects_wrong_count_and_unknown_values(self):
        self.assertIsNone(compact.parse_model_fields("speed_kmh", "signal_before_event"))
        self.assertIsNone(compact.parse_model_fields("ADAS_DISENGAGE", "signal_before_event"))
        self.assertIsNone(compact.parse_model_fields("speed", "signal_daily_mean"))
        self.assertIsNone(compact.parse_model_fields("ADAS_DISENGAGE", "signal_daily_mean"))

    def test_assemble_keeps_only_required_keys_in_order(self):
        obj = compact.assemble("signal_daily_mean",
                               {"start_day": "2026-10-03", "end_day": "2026-10-12"},
                               {"signal": "soc_pct"})
        self.assertEqual(obj, {"tool": "signal_daily_mean",
                               "arguments": {"signal": "soc_pct", "start_day": "2026-10-03",
                                             "end_day": "2026-10-12"}})
        ok, reason = run_eval.validate(obj, tool_hint="signal_daily_mean")
        self.assertTrue(ok, reason)

    def test_grammar_lists_every_enum_value(self):
        for family in compact.GRAMMARS:
            g = compact.grammar_for(family)
            self.assertTrue(g.startswith("root ::= "))
        self.assertIn('"range_km"', compact.grammar_for("compare_modes"))
        self.assertIn('"BATTERY_OVERHEAT_WARN"', compact.grammar_for("find_events"))
        g = compact.grammar_for("signal_before_event")
        self.assertIn('"ADAS_DISENGAGE"', g)
        self.assertIn('"speed_kmh"', g)


class TestArmCompact(unittest.TestCase):
    Q_RANGE = "What was the daily average soc_pct between 2026-10-03 and 2026-10-12?"
    Q_BEFORE = "What was the average battery_temp_c in the 20 minutes before the first overheating alert on 2026-10-04?"

    def test_model_path_uses_grammar_and_no_schema(self):
        llm = FakeLLM("soc_pct")
        pred, latency, retries, tps, error, fallback = run_eval.arm_compact(llm, self.Q_RANGE)
        self.assertIsNone(error)
        self.assertIsNone(fallback)
        self.assertEqual(pred, {"tool": "signal_daily_mean",
                                "arguments": {"signal": "soc_pct", "start_day": "2026-10-03",
                                              "end_day": "2026-10-12"}})
        self.assertEqual(len(llm.calls), 1)
        call = llm.calls[0]
        self.assertEqual(call["grammar"], compact.grammar_for("signal_daily_mean"))
        self.assertIsNone(call["schema"])
        self.assertEqual(call["messages"][0]["content"], compact.COMPACT_SYSTEM_PROMPT)
        self.assertEqual(call["messages"][1]["content"],
                         compact.user_message(self.Q_RANGE, "signal_daily_mean"))

    def test_before_event_model_path(self):
        llm = FakeLLM("BATTERY_OVERHEAT_WARN battery_temp_c")
        pred, _, _, _, error, fallback = run_eval.arm_compact(llm, self.Q_BEFORE)
        self.assertIsNone(error)
        self.assertIsNone(fallback)
        self.assertEqual(pred["arguments"], {"event_type": "BATTERY_OVERHEAT_WARN",
                                             "signal": "battery_temp_c",
                                             "day": "2026-10-04", "minutes_before": 20})

    def test_fallback_goes_to_routed_arm_and_is_logged(self):
        llm = FakeLLM('{"tool": "signal_daily_mean", "arguments": {}}')
        q = "Show the speed trend with no dates at all."
        pred, _, _, _, error, fallback = run_eval.arm_compact(llm, q)
        self.assertEqual(fallback, "no_date")
        self.assertEqual(len(llm.calls), 1)
        self.assertIsNone(llm.calls[0]["grammar"])          # arm C: full JSON schema path
        self.assertIsNotNone(llm.calls[0]["schema"])

    def test_malformed_reply_is_invalid_not_fallback(self):
        llm = FakeLLM("speed")
        pred, _, _, _, error, fallback = run_eval.arm_compact(llm, self.Q_RANGE)
        self.assertIsNone(pred)
        self.assertIsNotNone(error)
        self.assertIsNone(fallback)


class TestRegexRecoversGold(unittest.TestCase):
    """Checks the claim that the regexes recover gold dates and minutes on the seed-42 set."""

    def test_seed42_200_questions(self):
        tmp = tempfile.mkdtemp()
        rng = random.Random(42)
        db = os.path.join(tmp, "vehicle.sqlite")
        make_dataset.build_database(db, rng)
        conn = sqlite3.connect(db)
        queries = make_dataset.build_queries(conn, 200, rng)
        conn.close()
        bad = []
        for q in queries:
            fam = q["family"]
            gold = q["gold"]["arguments"]
            slots, reason = compact.extract_slots(q["question"], fam)
            if slots is None:
                bad.append((q["id"], reason))
                continue
            for key in ("start_day", "end_day", "day", "minutes_before"):
                if key in gold and slots.get(key) != gold[key]:
                    bad.append((q["id"], key))
        self.assertEqual(bad, [])
        self.assertEqual(len(queries), 200)



class FakeScaffoldLLM:
    """Fake for arm E: apply_template returns a fixed prefix, complete returns scripted values
    and records each prompt so the cache-reuse chain can be checked."""

    def __init__(self, values, fallback_reply='{"tool": "x", "arguments": {}}'):
        self.values = list(values)
        self.prompts = []
        self.grammars = []
        self.fallback_reply = fallback_reply
        self.last_timings = {}
        self.bos_text = None

    def apply_template(self, messages, timeout=60):
        return "TEMPLATE|", 0.001

    def complete(self, prompt, grammar, n_predict=24, timeout=300):
        self.prompts.append(prompt)
        self.grammars.append(grammar)
        out = self.values.pop(0)
        t = {"prompt_n": 5, "prompt_ms": 1.0, "predicted_n": 2, "predicted_ms": 3.0}
        self.last_timings = t
        return out, 0.01, t

    def chat(self, messages, schema=None, max_tokens=160, timeout=300, grammar=None):
        self.last_timings = {"prompt_n": 9, "prompt_ms": 2.0, "predicted_n": 1,
                             "predicted_ms": 1.0}
        return self.fallback_reply, 0.02, self.last_timings


class TestArmScaffold(unittest.TestCase):
    def test_single_field_family(self):
        llm = FakeScaffoldLLM([' "soc_pct"'])
        q = "Compare soc_pct between city and highway driving from 2026-10-14 to 2026-10-19."
        pred, latency, error, fb = run_eval.arm_scaffold(llm, q)
        self.assertIsNone(error)
        self.assertIsNone(fb)
        self.assertEqual(pred, {"tool": "compare_modes",
                                "arguments": {"signal": "soc_pct", "start_day": "2026-10-14",
                                              "end_day": "2026-10-19"}})
        self.assertEqual(llm.prompts[0], 'TEMPLATE|{"tool": "compare_modes", "arguments": {"signal":')
        self.assertEqual(llm.grammars[0], compact.SIGNAL_Q_GRAMMAR)
        self.assertEqual(llm.last_timings["calls"], 1)
        self.assertEqual(llm.last_timings["predicted_n"], 2)

    def test_two_field_family_reuses_prefix_and_keeps_order(self):
        llm = FakeScaffoldLLM([' "ADAS_DISENGAGE"', ' "battery_temp_c"'])
        q = "What was the average battery_temp_c in the 20 minutes before the first overheating alert on 2026-10-04?"
        pred, _, error, fb = run_eval.arm_scaffold(llm, q)
        self.assertIsNone(error)
        self.assertEqual(pred["arguments"], {"event_type": "ADAS_DISENGAGE", "day": "2026-10-04",
                                             "minutes_before": 20, "signal": "battery_temp_c"})
        self.assertEqual(len(llm.prompts), 2)
        # second prompt = first prompt + first generated value, so the server cache prefix matches
        self.assertTrue(llm.prompts[1].startswith(llm.prompts[0] + ' "ADAS_DISENGAGE"'))
        self.assertEqual(llm.grammars, [compact.EVENT_Q_GRAMMAR, compact.SIGNAL_Q_GRAMMAR])
        self.assertEqual(llm.last_timings["calls"], 2)
        self.assertEqual(llm.last_timings["prompt_n"], 10)

    def test_bad_scaffold_value_is_invalid(self):
        llm = FakeScaffoldLLM([" soc_pct"])  # missing quotes
        pred, _, error, fb = run_eval.arm_scaffold(llm, "Compare soc_pct from 2026-10-14 to 2026-10-19.")
        self.assertIsNone(pred)
        self.assertIn("bad scaffold", error)

    def test_no_date_falls_back_to_arm_c(self):
        llm = FakeScaffoldLLM([], fallback_reply='{"tool": "signal_daily_mean", "arguments": {"signal": "range_km", "start_day": "2026-10-01", "end_day": "2026-10-02"}}')
        pred, _, error, fb = run_eval.arm_scaffold(llm, "Show the range trend with no dates.")
        self.assertEqual(fb, "no_date")
        self.assertIsNone(error)
        self.assertEqual(pred["tool"], "signal_daily_mean")
        self.assertEqual(llm.prompts, [])


class TestArmScaffoldF(unittest.TestCase):
    Q_BEFORE = ("What was the average range_km in the 20 minutes before the first overheating "
                "alert on 2026-10-04?")

    def test_before_event_is_one_call_with_pair_grammar(self):
        llm = FakeScaffoldLLM([' "BATTERY_OVERHEAT_WARN", "signal": "range_km"'])
        pred, latency, error, fb = run_eval.arm_scaffold_f(llm, self.Q_BEFORE)
        self.assertIsNone(error)
        self.assertIsNone(fb)
        self.assertEqual(pred["tool"], "signal_before_event")
        self.assertEqual(pred["arguments"], {"event_type": "BATTERY_OVERHEAT_WARN",
                                             "day": "2026-10-04", "minutes_before": 20,
                                             "signal": "range_km"})
        self.assertEqual(llm.prompts, ['TEMPLATE|{"tool": "signal_before_event", "arguments": {"event_type":'])
        self.assertEqual(llm.grammars, [compact.EVENT_SIGNAL_PAIR_GRAMMAR])
        self.assertEqual(llm.last_timings["calls"], 1)
        self.assertEqual(llm.last_timings["prompt_n"], 5)
        self.assertEqual(llm.last_timings["predicted_n"], 2)

    def test_pair_grammar_lists_every_enum_value_and_literal(self):
        g = compact.EVENT_SIGNAL_PAIR_GRAMMAR
        for v in vt.EVENT_TYPES + vt.SIGNALS:
            self.assertIn('"' + v + '"', g)
        self.assertIn('\\", \\"signal\\": \\"', g)

    def test_scaffold_f_tail_is_valid_json_with_pair(self):
        slots = {"day": "2026-10-04", "minutes_before": 20}
        heads, grammars, tail = compact.scaffold_f("signal_before_event", slots)
        body = heads[0] + ' "ADAS_DISENGAGE", "signal": "soc_pct"' + tail
        obj = json.loads(body)
        self.assertEqual(obj["arguments"], {"event_type": "ADAS_DISENGAGE", "signal": "soc_pct",
                                            "day": "2026-10-04", "minutes_before": 20})

    def test_order_does_not_change_score_comparison(self):
        a = {"event_type": "ADAS_DISENGAGE", "signal": "soc_pct", "day": "2026-10-04",
             "minutes_before": 20}
        b = {"minutes_before": 20, "day": "2026-10-04", "signal": "soc_pct",
             "event_type": "ADAS_DISENGAGE"}
        self.assertEqual(run_eval.canon(a), run_eval.canon(b))

    def test_pair_value_with_bad_signal_is_invalid(self):
        llm = FakeScaffoldLLM([' "ADAS_DISENGAGE", "signal": "fuel_level"'])
        pred, _, error, fb = run_eval.arm_scaffold_f(llm, self.Q_BEFORE)
        self.assertIsNone(pred)
        self.assertIsNotNone(error)

    def test_pair_value_missing_signal_is_bad_scaffold(self):
        llm = FakeScaffoldLLM([' "ADAS_DISENGAGE"'])
        pred, _, error, fb = run_eval.arm_scaffold_f(llm, self.Q_BEFORE)
        self.assertIsNone(pred)
        self.assertIn("bad scaffold", error)

    def test_other_families_match_arm_e(self):
        q = "Compare soc_pct between city and highway driving from 2026-10-14 to 2026-10-19."
        e_llm = FakeScaffoldLLM([' "soc_pct"'])
        f_llm = FakeScaffoldLLM([' "soc_pct"'])
        e = run_eval.arm_scaffold(e_llm, q)
        f = run_eval.arm_scaffold_f(f_llm, q)
        self.assertEqual(e[0], f[0])
        self.assertEqual(e_llm.prompts, f_llm.prompts)
        self.assertEqual(e_llm.grammars, f_llm.grammars)

    def test_no_date_falls_back_to_arm_c(self):
        llm = FakeScaffoldLLM([], fallback_reply='{"tool": "signal_daily_mean", "arguments": {"signal": "range_km", "start_day": "2026-10-01", "end_day": "2026-10-02"}}')
        pred, _, error, fb = run_eval.arm_scaffold_f(llm, "Show the range trend with no dates.")
        self.assertEqual(fb, "no_date")
        self.assertIsNone(error)
        self.assertEqual(pred["tool"], "signal_daily_mean")
        self.assertEqual(llm.prompts, [])


if __name__ == "__main__":
    unittest.main()
