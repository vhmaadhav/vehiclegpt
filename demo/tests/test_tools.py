"""Tools: bench gold reproduction, the envelope shape, every refusal status on real data, and
argument validation (parameterised SQL, enum checks)."""
from __future__ import annotations

import csv
import json
import os
import unittest

from demo import catalogue as cat
from demo import store, tools
from demo.store import Reader
from demo.tests import helpers

ROOT = helpers.ROOT
QUERIES = os.path.join(ROOT, "data", "queries.jsonl")


class ToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        cls.reader = Reader(cls.db)

    @classmethod
    def tearDownClass(cls):
        cls.reader.close()
        helpers.cleanup()

    def run_tool(self, tool, args, veh="synthetic"):
        return tools.run(self.reader, tool, args, veh)

    # --- gold reproduction ----------------------------------------------------------
    def test_all_bench_gold_results_reproduced(self):
        if not os.path.exists(QUERIES):
            self.skipTest("bench queries not present")
        with open(QUERIES, encoding="utf-8") as fh:
            queries = [json.loads(line) for line in fh]
        self.assertEqual(len(queries), 200)
        mismatches = []
        for q in queries:
            env = self.run_tool(q["gold"]["tool"], q["gold"]["arguments"])
            if env["value"] != q["gold_result"] or env["status"] not in ("ok",):
                mismatches.append((q["id"], env["status"], env["value"], q["gold_result"]))
        self.assertEqual(mismatches, [])

    # --- envelope shape ----------------------------------------------------------------
    ENVELOPE_KEYS = {"tool", "status", "message", "args", "vehicle_id", "signal_id", "unit",
                     "aggregation", "sql_template", "requested", "covered", "coverage", "count",
                     "count_kind", "value", "sources", "notes", "query_ms"}

    def test_envelope_keys_for_each_tool(self):
        cases = [
            ("signal_daily_mean", {"signal": "soc_pct", "start_day": "2026-10-03", "end_day": "2026-10-05"}),
            ("largest_daily_drop", {"signal": "range_km", "start_day": "2026-10-10", "end_day": "2026-10-14"}),
            ("find_events", {"event_type": "ADAS_DISENGAGE", "start_day": "2026-10-01", "end_day": "2026-10-21"}),
            ("signal_before_event", {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-05",
                                     "minutes_before": 15, "signal": "battery_temp_c"}),
            ("compare_modes", {"signal": "energy_kwh_100km", "start_day": "2026-10-03", "end_day": "2026-10-07"}),
        ]
        for tool, args in cases:
            env = self.run_tool(tool, args)
            self.assertTrue(self.ENVELOPE_KEYS <= set(env), (tool, self.ENVELOPE_KEYS - set(env)))
            self.assertIn(env["status"], cat.STATUSES)
            self.assertEqual(env["sql_template"], tools.TEMPLATES[tool])
            self.assertTrue(env["sources"], tool)
            self.assertIn(env["sources"][0]["kind"], ("synthetic", "recorded"))
            self.assertIn("licence", env["sources"][0])
            self.assertIn("logged_first_day", env["sources"][0])

    def test_coverage_and_counts_for_full_day(self):
        env = self.run_tool("signal_daily_mean", {"signal": "soc_pct", "start_day": "2026-10-03",
                                                  "end_day": "2026-10-03"})
        self.assertEqual(env["status"], "ok")
        self.assertEqual(env["coverage"], 1.0)
        self.assertEqual(env["covered"]["start"], "2026-10-03 00:00")
        self.assertEqual(env["count_kind"], "samples")
        self.assertGreater(env["count"], 0)

    # --- refusal statuses on real data ----------------------------------------------
    def test_outside_retention_before_recordings_start(self):
        env = self.run_tool("signal_daily_mean", {"signal": "battery_temp_c", "start_day": "2026-09-20",
                                                  "end_day": "2026-09-25"}, "mach_e")
        self.assertEqual(env["status"], "outside_retention")
        self.assertEqual(env["value"], None)
        self.assertEqual(env["coverage"], 0.0)
        self.assertIn("cover 2026-10-01 to 2026-10-02", env["message"])

    def test_outside_retention_for_synthetic_before_day_one(self):
        env = self.run_tool("signal_daily_mean", {"signal": "soc_pct", "start_day": "2026-09-01",
                                                  "end_day": "2026-09-03"})
        self.assertEqual(env["status"], "outside_retention")

    def test_partial_coverage_on_mach_e_window(self):
        env = self.run_tool("signal_daily_mean", {"signal": "soc_pct", "start_day": "2026-10-01",
                                                  "end_day": "2026-10-07"}, "mach_e")
        self.assertEqual(env["status"], "partial_coverage")
        self.assertLess(env["coverage"], 0.01)
        self.assertGreater(env["covered_seconds"], 0)
        self.assertEqual([d for d, _ in env["value"]], ["2026-10-01", "2026-10-02"])
        self.assertEqual(env["count"], 122)  # 61 + 61 one-second rows, both drives

    def test_signal_unavailable_for_mach_e_energy(self):
        env = self.run_tool("signal_daily_mean", {"signal": "energy_kwh_100km", "start_day": "2026-10-01",
                                                  "end_day": "2026-10-02"}, "mach_e")
        self.assertEqual(env["status"], "signal_unavailable")
        self.assertIn("-750 A", " ".join(env["notes"]))

    def test_unsupported_compare_modes_for_mach_e(self):
        env = self.run_tool("compare_modes", {"signal": "speed_kmh", "start_day": "2026-10-01",
                                              "end_day": "2026-10-02"}, "mach_e")
        self.assertEqual(env["status"], "unsupported")
        self.assertIn("city and highway", env["message"].lower())

    def test_no_data_in_window_for_single_day_drop(self):
        env = self.run_tool("largest_daily_drop", {"signal": "soc_pct", "start_day": "2026-10-03",
                                                   "end_day": "2026-10-03"})
        self.assertEqual(env["status"], "no_data_in_window")
        self.assertIsNone(env["value"])

    def test_signal_unavailable_for_synthetic_compressor(self):
        env = self.run_tool("signal_daily_mean", {"signal": "compressor_power_w",
                                                  "start_day": "2026-10-03", "end_day": "2026-10-05"})
        self.assertEqual(env["status"], "signal_unavailable")

    def test_signal_unavailable_for_synthetic_cruise_events(self):
        env = self.run_tool("find_events", {"event_type": "CRUISE_STATE_CHANGE",
                                            "start_day": "2026-10-01", "end_day": "2026-10-02"})
        self.assertEqual(env["status"], "signal_unavailable")

    def test_partial_coverage_for_pre_event_window_before_recording(self):
        # Cruise change in drive B is 47 s in; a 1-minute pre-window starts 13 s before the logged start.
        env = self.run_tool("signal_before_event", {"event_type": "CRUISE_STATE_CHANGE",
                                                    "day": "2026-10-02", "minutes_before": 1,
                                                    "signal": "speed_kmh"}, "mach_e")
        self.assertEqual(env["status"], "partial_coverage")
        self.assertIsNotNone(env["value"]["mean"])

    # --- real values -------------------------------------------------------------------
    def test_mach_e_cruise_event_found(self):
        env = self.run_tool("find_events", {"event_type": "CRUISE_STATE_CHANGE",
                                            "start_day": "2026-10-01", "end_day": "2026-10-02"}, "mach_e")
        self.assertEqual(env["status"], "partial_coverage")
        self.assertEqual(env["count_kind"], "events")
        self.assertEqual(env["count"], 2)

    def test_mach_e_soc_mean_matches_csv(self):
        path = os.path.join(store.DEFAULT_MACH_E, "A_1s.csv")
        if not os.path.exists(path):
            self.skipTest("Mach-E CSV not present")
        with open(path, newline="") as fh:
            vals = [float(r["Battery_Traction_4_FD1.BattTracSoc2_Pc_Actl"])
                    for r in csv.DictReader(fh) if r["Battery_Traction_4_FD1.BattTracSoc2_Pc_Actl"].strip()]
        env = self.run_tool("signal_daily_mean", {"signal": "soc_pct", "start_day": "2026-10-01",
                                                  "end_day": "2026-10-01"}, "mach_e")
        self.assertEqual(env["value"][0][1], round(sum(vals) / len(vals), 2))

    def test_sources_carry_kind_and_provenance_for_mach_e(self):
        env = self.run_tool("signal_daily_mean", {"signal": "range_km", "start_day": "2026-10-01",
                                                  "end_day": "2026-10-02"}, "mach_e")
        kinds = {s["kind"] for s in env["sources"]}
        self.assertEqual(kinds, {"recorded"})
        shas = {s["sha256"] for s in env["sources"]}
        self.assertIn("7c67e94a0cd06e7efe0b3921dc23fde5ea26944531ffa10c35d60a2286502623", shas)

    # --- validation ----------------------------------------------------------------------
    def test_unknown_signal_is_rejected(self):
        with self.assertRaises(tools.ToolArgError):
            self.run_tool("signal_daily_mean", {"signal": "soc_pct; DROP TABLE samples",
                                                "start_day": "2026-10-01", "end_day": "2026-10-02"})

    def test_bad_arguments_rejected(self):
        bad = [
            ("signal_daily_mean", {"signal": "soc_pct", "start_day": "2026-10-03"}),
            ("signal_daily_mean", {"signal": "soc_pct", "start_day": "2026-10-03", "end_day": "2026-10-02"}),
            ("signal_daily_mean", {"signal": "soc_pct", "start_day": "03/10/2026", "end_day": "2026-10-04"}),
            ("find_events", {"event_type": "NOPE", "start_day": "2026-10-01", "end_day": "2026-10-02"}),
            ("signal_before_event", {"event_type": "ADAS_DISENGAGE", "day": "2026-10-03",
                                     "minutes_before": 0, "signal": "soc_pct"}),
            ("signal_before_event", {"event_type": "ADAS_DISENGAGE", "day": "2026-10-03",
                                     "minutes_before": True, "signal": "soc_pct"}),
            ("drop_table", {}),
        ]
        for tool, args in bad:
            with self.subTest(tool=tool, args=args):
                with self.assertRaises(tools.ToolArgError):
                    self.run_tool(tool, args)

    def test_budget_errors_surface_through_run(self):
        small = Reader(self.db, max_rows=3)
        with self.assertRaises(store.BudgetError):
            tools.run(small, "signal_daily_mean", {"signal": "soc_pct", "start_day": "2026-10-01",
                                                   "end_day": "2026-10-21"}, "synthetic")
        small.close()


if __name__ == "__main__":
    unittest.main()
