"""Oracle consistency: the oracle files agree with the engine's truth and with each other."""
from __future__ import annotations

import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scenarios import engine as E  # noqa: E402
from scenarios import make_oracles as M  # noqa: E402

ORACLE_DIR = os.path.join(ROOT, "scenarios", "oracles")
NAMES = ["range_drop_2wk", "efficiency_drop", "adas_disengagements_yesterday", "battery_overheat",
         "city_vs_highway", "dtc_storm_someip_outage", "eight_weeks"]


def _load_oracle(name: str) -> dict:
    with open(os.path.join(ORACLE_DIR, f"{name}.json"), encoding="utf-8") as fh:
        return json.load(fh)


class TestOracleFiles(unittest.TestCase):
    def test_every_scenario_has_an_oracle(self):
        for name in NAMES:
            o = _load_oracle(name)
            self.assertEqual(o["scenario"], name)
            self.assertIn("answers", o)
            self.assertGreater(o["generator"]["records"], 0)

    def test_range_drop_legacy_shapley_sums_to_counterfactual(self):
        a = _load_oracle("range_drop_2wk")["answers"]
        legacy = a["legacy_shapley_counterfactual"]
        total = sum(legacy["decomposition_km"].values())
        self.assertAlmostEqual(total, legacy["counterfactual_total_km"], delta=0.01)
        self.assertAlmostEqual(a["range_drop_km"], legacy["counterfactual_total_km"] + legacy["residual_km"], delta=0.01)
        self.assertGreater(a["range_drop_pct"], 0.0)
        self.assertEqual(a["week1"]["days"], [0, 6])
        self.assertEqual(a["week2"]["days"], [7, 13])

    def test_range_drop_component_shares_sum_to_the_change(self):
        ed = _load_oracle("range_drop_2wk")["answers"]["energy_decomposition"]
        self.assertAlmostEqual(sum(ed["share_of_change"].values()), 1.0, delta=1e-3)
        self.assertGreater(ed["delta_total_kwh_per_100km"], 0.0)
        top = max(ed["share_of_change"], key=lambda k: abs(ed["share_of_change"][k]))
        self.assertEqual(top, "motion")

    def test_efficiency_drop_day_is_largest_day_over_day_increase(self):
        a = _load_oracle("efficiency_drop")["answers"]
        daily = a["daily_kwh_per_100km"]
        dates = sorted(daily)
        incs = [(daily[d1] - daily[d0], d1) for d0, d1 in zip(dates, dates[1:])]
        self.assertEqual(max(incs)[1], a["largest_efficiency_drop"]["date"])
        self.assertEqual(a["largest_efficiency_drop"]["date"], "2026-10-07")

    def test_adas_yesterday_matches_reasons_and_count(self):
        a = _load_oracle("adas_disengagements_yesterday")["answers"]
        self.assertEqual(a["yesterday_count"], len(a["yesterday_events"]))
        self.assertEqual(sum(a["yesterday_by_reason"].values()), a["yesterday_count"])
        self.assertEqual(set(a["yesterday_by_reason"]),
                         {"driver_override", "sensor_blocked", "lane_lines_lost"})
        self.assertTrue(all(e["ts"].startswith("2026-10-03") for e in a["yesterday_events"]))

    def test_overheat_chain_monotonic_in_oracle(self):
        a = _load_oracle("battery_overheat")["answers"]
        self.assertTrue(a["chain_is_monotonic"])
        steps = [s["step"] for s in a["ordered_chain"]]
        self.assertEqual(steps[0], "climb_start")
        self.assertEqual(steps[-1], "battery_overheat_warn_55c")

    def test_city_highway_counts_and_order(self):
        a = _load_oracle("city_vs_highway")["answers"]
        self.assertEqual(a["city"]["trips"], 20)
        self.assertEqual(a["highway"]["trips"], 20)
        self.assertLess(a["city"]["kwh_per_100km"], a["highway"]["kwh_per_100km"])

    def test_eight_weeks_trip_count(self):
        a = _load_oracle("eight_weeks")["answers"]
        self.assertEqual(a["trip_count"], 56 * 3)
        self.assertEqual(sum(b["trips"] for b in a["blocks_14_days"]), a["trip_count"])


class TestOracleRecomputed(unittest.TestCase):
    """Recompute cheap oracles from a fresh simulation and compare with the file."""

    def test_adas_recomputed(self):
        from scenarios import engine as E2
        scn = E2.load_scenario(os.path.join(ROOT, "scenarios", "yaml", "adas_disengagements_yesterday.yaml"))
        truth = E2.simulate(scn, noise=False)["truth"]
        fresh = M.oracle_adas(truth)
        self.assertEqual(fresh["yesterday_count"], _load_oracle("adas_disengagements_yesterday")["answers"]["yesterday_count"])
        self.assertEqual(fresh["yesterday_events"], _load_oracle("adas_disengagements_yesterday")["answers"]["yesterday_events"])

    def test_overheat_recomputed(self):
        scn = E.load_scenario(os.path.join(ROOT, "scenarios", "yaml", "battery_overheat.yaml"))
        truth = E.simulate(scn, noise=False)["truth"]
        fresh = M.oracle_overheat(truth, scn)
        self.assertEqual(fresh["ordered_chain"], _load_oracle("battery_overheat")["answers"]["ordered_chain"])


if __name__ == "__main__":
    unittest.main()
