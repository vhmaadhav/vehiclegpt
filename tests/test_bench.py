"""Unit tests for the benchmark harness (stdlib unittest; no third-party deps).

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

import make_dataset  # noqa: E402
import router  # noqa: E402
import run_eval  # noqa: E402
import vehicle_tools as vt  # noqa: E402


class DatasetFixture(unittest.TestCase):
    """Builds one small database and query set shared by the tests in this class."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.db_path = os.path.join(cls.tmp, "vehicle.sqlite")
        rng = random.Random(7)
        make_dataset.build_database(cls.db_path, rng)
        cls.conn = sqlite3.connect(cls.db_path)
        cls.queries = make_dataset.build_queries(cls.conn, 50, random.Random(9))

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()


class TestDatabase(DatasetFixture):
    def test_every_day_has_samples(self):
        days = [r[0] for r in self.conn.execute("SELECT DISTINCT day FROM samples ORDER BY day")]
        self.assertEqual(days, list(range(vt.NUM_DAYS)))

    def test_overheat_events_injected_on_expected_days(self):
        days = sorted(r[0] for r in self.conn.execute(
            "SELECT DISTINCT day FROM events WHERE type='BATTERY_OVERHEAT_WARN'"))
        self.assertEqual(days, make_dataset.OVERHEAT_DAYS)

    def test_range_declines_after_degradation_start(self):
        early = self.conn.execute("SELECT AVG(range_km) FROM samples WHERE day < 4").fetchone()[0]
        late = self.conn.execute("SELECT AVG(range_km) FROM samples WHERE day >= 16").fetchone()[0]
        self.assertLess(late, early)

    def test_modes_present(self):
        modes = {r[0] for r in self.conn.execute("SELECT DISTINCT mode FROM samples")}
        self.assertEqual(modes, {"city", "highway"})


class TestTools(DatasetFixture):
    def test_daily_mean_returns_one_row_per_day_in_range(self):
        out = vt.signal_daily_mean(self.conn, "range_km", "2026-10-03", "2026-10-06")
        self.assertEqual([d for d, _ in out], ["2026-10-03", "2026-10-04", "2026-10-05", "2026-10-06"])

    def test_bad_date_rejected(self):
        with self.assertRaises(vt.ToolError):
            vt.signal_daily_mean(self.conn, "range_km", "2026-13-01", "2026-10-02")

    def test_date_outside_dataset_rejected(self):
        with self.assertRaises(vt.ToolError):
            vt.signal_daily_mean(self.conn, "range_km", "2026-09-30", "2026-10-02")

    def test_reversed_range_rejected(self):
        with self.assertRaises(vt.ToolError):
            vt.signal_daily_mean(self.conn, "range_km", "2026-10-05", "2026-10-02")

    def test_unknown_signal_rejected(self):
        with self.assertRaises(vt.ToolError):
            vt.signal_daily_mean(self.conn, "tire_pressure", "2026-10-02", "2026-10-03")

    def test_largest_drop_none_for_single_day(self):
        self.assertIsNone(vt.largest_daily_drop(self.conn, "range_km", "2026-10-02", "2026-10-02"))

    def test_largest_drop_matches_manual_computation(self):
        series = vt.signal_daily_mean(self.conn, "range_km", "2026-10-01", "2026-10-21")
        drops = [(round(a[1] - b[1], 2), b[0]) for a, b in zip(series, series[1:])]
        best = max(drops)
        out = vt.largest_daily_drop(self.conn, "range_km", "2026-10-01", "2026-10-21")
        self.assertEqual(out["drop"], best[0])
        self.assertEqual(out["day"], best[1])

    def test_find_events_sorted_and_typed(self):
        out = vt.find_events(self.conn, "BATTERY_OVERHEAT_WARN", "2026-10-01", "2026-10-21")
        self.assertEqual(out, sorted(out))
        self.assertEqual(len(out), len(make_dataset.OVERHEAT_DAYS))

    def test_before_event_returns_window_mean(self):
        out = vt.signal_before_event(self.conn, "BATTERY_OVERHEAT_WARN", "2026-10-05", 15, "battery_temp_c")
        self.assertIsNotNone(out)
        self.assertIsInstance(out["mean"], float)
        # Window is the 15 minutes before the warning, i.e. before the injected heat ramp.
        self.assertGreater(out["mean"], 20.0)
        self.assertLess(out["mean"], 55.0)

    def test_before_event_none_when_no_event(self):
        out = vt.signal_before_event(self.conn, "BATTERY_OVERHEAT_WARN", "2026-10-02", 15, "soc_pct")
        self.assertIsNone(out)

    def test_before_event_rejects_bad_minutes(self):
        with self.assertRaises(vt.ToolError):
            vt.signal_before_event(self.conn, "BATTERY_OVERHEAT_WARN", "2026-10-05", 0, "soc_pct")

    def test_compare_modes_has_both_keys(self):
        out = vt.compare_modes(self.conn, "energy_kwh_100km", "2026-10-01", "2026-10-21")
        self.assertEqual(set(out), {"city", "highway"})
        self.assertGreater(out["highway"], out["city"])

    def test_run_tool_rejects_missing_and_extra_args(self):
        with self.assertRaises(vt.ToolError):
            vt.run_tool(self.conn, "signal_daily_mean", {"signal": "range_km"})
        with self.assertRaises(vt.ToolError):
            vt.run_tool(self.conn, "signal_daily_mean",
                        {"signal": "range_km", "start_day": "2026-10-01", "end_day": "2026-10-02", "x": 1})


class TestQueries(DatasetFixture):
    def test_query_count_and_family_balance(self):
        self.assertEqual(len(self.queries), 50)
        fams = {}
        for q in self.queries:
            fams[q["family"]] = fams.get(q["family"], 0) + 1
        self.assertEqual(set(fams), set(vt.TOOLS))
        self.assertTrue(all(v == 10 for v in fams.values()))

    def test_gold_result_reproducible_from_gold_call(self):
        for q in self.queries:
            result = vt.run_tool(self.conn, q["gold"]["tool"], q["gold"]["arguments"])
            self.assertEqual(json.loads(json.dumps(result)), q["gold_result"], q["id"])

    def test_gold_arguments_validate(self):
        for q in self.queries:
            ok, reason = run_eval.validate(q["gold"], tool_hint=q["family"])
            self.assertTrue(ok, f'{q["id"]}: {reason}')

    def test_question_text_has_no_unfilled_placeholders(self):
        for q in self.queries:
            self.assertNotIn("{", q["question"])
            self.assertNotIn("}", q["question"])


class TestRouter(unittest.TestCase):
    def test_routes_by_intent_keywords(self):
        cases = {
            "What was the daily average estimated range between 2026-10-02 and 2026-10-05?": "signal_daily_mean",
            "When did battery temperature show the largest drop between 2026-10-02 and 2026-10-05?": "largest_daily_drop",
            "Show all ADAS disengagement events between 2026-10-02 and 2026-10-05.": "find_events",
            "What was the average soc_pct in the 15 minutes before the first BATTERY_OVERHEAT_WARN on 2026-10-05?": "signal_before_event",
            "Compare energy consumption between city and highway driving from 2026-10-02 to 2026-10-05.": "compare_modes",
        }
        for question, family in cases.items():
            self.assertEqual(router.route(question), family, question)

    def test_extract_fills_required_slots_from_canonical_names(self):
        q = "Show the mean battery_temp_c for the 15 minutes before the first BATTERY_OVERHEAT_WARN on 2026-10-05"
        args = router.extract(q, "signal_before_event")
        self.assertEqual(args, {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-05",
                                "minutes_before": 15, "signal": "battery_temp_c"})

    def test_extract_returns_none_when_slot_missing(self):
        self.assertIsNone(router.extract("When did something happen?", "largest_daily_drop"))

    def test_held_out_phrasings_are_not_in_rules_dictionary(self):
        # The test set uses these phrasings; the rules must not know them (keeps baseline honest).
        held_out = ["estimated range", "pack temperature", "energy usage per 100 km",
                    "driver takeovers from ADAS", "overheating alert"]
        dictionary = " ".join(list(router.DEV_SIGNAL_PHRASES) + list(router.DEV_EVENT_PHRASES)).lower()
        for phrase in held_out:
            self.assertNotIn(phrase, dictionary)


class TestValidation(unittest.TestCase):
    def test_accepts_well_formed_call(self):
        ok, _ = run_eval.validate({"tool": "find_events", "arguments": {
            "event_type": "ADAS_DISENGAGE", "start_day": "2026-10-01", "end_day": "2026-10-03"}})
        self.assertTrue(ok)

    def test_rejects_wrong_routed_tool(self):
        ok, reason = run_eval.validate({"tool": "find_events", "arguments": {
            "event_type": "ADAS_DISENGAGE", "start_day": "2026-10-01", "end_day": "2026-10-03"}},
            tool_hint="compare_modes")
        self.assertFalse(ok)
        self.assertIn("routed", reason)

    def test_rejects_bad_date_format(self):
        ok, _ = run_eval.validate({"tool": "signal_daily_mean", "arguments": {
            "signal": "range_km", "start_day": "1 Oct", "end_day": "2026-10-03"}})
        self.assertFalse(ok)

    def test_rejects_unknown_signal_and_extra_key(self):
        ok, _ = run_eval.validate({"tool": "signal_daily_mean", "arguments": {
            "signal": "tyre", "start_day": "2026-10-01", "end_day": "2026-10-03"}})
        self.assertFalse(ok)
        ok, _ = run_eval.validate({"tool": "signal_daily_mean", "arguments": {
            "signal": "range_km", "start_day": "2026-10-01", "end_day": "2026-10-03", "extra": 1}})
        self.assertFalse(ok)

    def test_minutes_must_be_int_in_range(self):
        base = {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-05", "signal": "soc_pct"}
        ok, _ = run_eval.validate({"tool": "signal_before_event", "arguments": dict(base, minutes_before=15)})
        self.assertTrue(ok)
        ok, _ = run_eval.validate({"tool": "signal_before_event", "arguments": dict(base, minutes_before="15")})
        self.assertFalse(ok)
        ok, _ = run_eval.validate({"tool": "signal_before_event", "arguments": dict(base, minutes_before=True)})
        self.assertFalse(ok)

    def test_schemas_are_flat_and_no_oneof(self):
        def walk(node):
            self.assertNotIn("oneOf", node)
            self.assertNotIn("anyOf", node)
            for v in node.values():
                if isinstance(v, dict):
                    walk(v)
                elif isinstance(v, list):
                    for item in v:
                        if isinstance(item, dict):
                            walk(item)
        walk(run_eval.union_schema())
        for tool in vt.TOOLS:
            walk(run_eval.family_schema(tool))

    def test_parse_json_takes_first_object_after_prose(self):
        obj, err = run_eval.parse_json('I will call the tool.\n{"tool": "x", "arguments": {}}\nNote: done')
        self.assertIsNone(err)
        self.assertEqual(obj, {"tool": "x", "arguments": {}})

    def test_parse_json_reports_missing_object(self):
        obj, err = run_eval.parse_json("no json here")
        self.assertIsNone(obj)
        self.assertIsNotNone(err)

    def test_parse_json_strips_code_fence(self):
        obj, err = run_eval.parse_json('```json\n{"tool": "x"}\n```')
        self.assertIsNone(err)
        self.assertEqual(obj, {"tool": "x"})


class TestScoring(DatasetFixture):
    def test_perfect_prediction_scores_all_true(self):
        q = self.queries[0]
        rec = run_eval.score(self.conn, q, q["gold"])
        self.assertTrue(all(rec[k] for k in ("valid", "tool_ok", "args_ok", "answer_ok")))

    def test_wrong_args_but_valid_scores_partial(self):
        q = next(x for x in self.queries if x["family"] == "signal_daily_mean")
        wrong_end = "2026-10-21" if q["gold"]["arguments"]["end_day"] != "2026-10-21" else "2026-10-20"
        pred = {"tool": q["family"], "arguments": dict(q["gold"]["arguments"], end_day=wrong_end)}
        rec = run_eval.score(self.conn, q, pred)
        self.assertTrue(rec["valid"])
        self.assertTrue(rec["tool_ok"])
        self.assertFalse(rec["args_ok"])

    def test_none_prediction_scores_invalid(self):
        rec = run_eval.score(self.conn, self.queries[0], None)
        self.assertEqual(rec, {"valid": False, "tool_ok": False, "args_ok": False, "answer_ok": False})


if __name__ == "__main__":
    unittest.main()
