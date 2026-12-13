"""Scenario engine: determinism by seed, schema validity, timing monotonicity."""
from __future__ import annotations

import glob
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scenarios import engine as E  # noqa: E402

YAML_DIR = os.path.join(ROOT, "scenarios", "yaml")
ALLOWED_PROTOCOLS = {"canfd", "uds", "someip", "vhal", "qnx", "adas", "camera", "can"}
SIGNAL_UNITS = {p[1] for p in E.SIG.values()}
SIGNAL_PATHS = {p[0] for p in E.SIG.values()}


def _scn(name: str) -> dict:
    return E.load_scenario(os.path.join(YAML_DIR, f"{name}.yaml"))


class TestDeterminism(unittest.TestCase):
    def test_same_seed_gives_identical_timeline(self):
        a = E.simulate(_scn("battery_overheat"))["records"]
        b = E.simulate(_scn("battery_overheat"))["records"]
        self.assertEqual(a, b)

    def test_different_seed_changes_values(self):
        scn = _scn("battery_overheat")
        a = E.simulate(scn)["records"]
        scn2 = dict(scn, seed=scn["seed"] + 1)
        b = E.simulate(scn2)["records"]
        self.assertNotEqual(a, b)

    def test_serialised_bytes_are_stable(self):
        import tempfile
        scn = _scn("dtc_storm_someip_outage")
        paths = []
        for _ in range(2):
            fd, p = tempfile.mkstemp(suffix=".jsonl")
            os.close(fd)
            E.write_jsonl(E.simulate(scn)["records"], p)
            paths.append(p)
        with open(paths[0], "rb") as f1, open(paths[1], "rb") as f2:
            self.assertEqual(f1.read(), f2.read())
        for p in paths:
            os.remove(p)


class TestSchema(unittest.TestCase):
    def test_every_record_matches_schema(self):
        for path in sorted(glob.glob(os.path.join(YAML_DIR, "*.yaml"))):
            scn = E.load_scenario(path)
            recs = E.simulate(scn)["records"]
            self.assertGreater(len(recs), 0, scn["name"])
            for r in recs:
                self.assertEqual(set(r), {"ts", "protocol", "payload"})
                self.assertIsInstance(r["ts"], float)
                self.assertIn(r["protocol"], ALLOWED_PROTOCOLS)
                p = r["payload"]
                if "vss" in p:
                    self.assertIn(p["vss"], SIGNAL_PATHS)
                    self.assertIn("value", p)
                    self.assertIn(p["unit"], SIGNAL_UNITS)
                    self.assertIsInstance(p["value"], (int, float))
                elif "dtc" in p:
                    self.assertEqual(r["protocol"], "uds")
                    self.assertEqual(set(p["status"]) & {"testFailed", "confirmedDTC"},
                                     {"testFailed", "confirmedDTC"})
                    self.assertIn("freeze_frame", p)
                elif "service" in p:
                    self.assertEqual(r["protocol"], "someip")
                    self.assertIn(p["state"], ("up", "down"))
                elif "event" in p:
                    self.assertIsInstance(p["event"], str)
                else:
                    self.fail(f"unknown payload shape: {p}")

    def test_fault_and_event_vocabulary(self):
        recs = E.simulate(_scn("adas_disengagements_yesterday"))["records"]
        reasons = {r["payload"]["reason"] for r in recs if r["payload"].get("event") == "ADAS_DISENGAGE"}
        self.assertEqual(reasons, {"driver_override", "sensor_blocked", "lane_lines_lost"})


class TestTiming(unittest.TestCase):
    def test_timestamps_are_monotonic_non_decreasing(self):
        for name in ("range_drop_2wk", "battery_overheat", "dtc_storm_someip_outage"):
            recs = E.simulate(_scn(name))["records"]
            ts = [r["ts"] for r in recs]
            self.assertTrue(all(a <= b for a, b in zip(ts, ts[1:])), name)

    def test_timestamps_inside_scenario_window(self):
        scn = _scn("battery_overheat")
        recs = E.simulate(scn)["records"]
        lo, hi = E.BASE_TS, E.BASE_TS + scn["days"] * E.DAY_S
        self.assertTrue(all(lo <= r["ts"] <= hi for r in recs))

    def test_overheat_chain_is_ordered(self):
        truth = E.simulate(_scn("battery_overheat"))["truth"]
        c = truth["chain"]
        seq = [c["pump_service_down"], c["pack_45c"], c["bms_dtc_p0a80"], c["overheat_warn_55c"]]
        self.assertEqual(seq, sorted(seq))
        self.assertGreaterEqual(truth["final"]["pack_temp_c"], 0.0)


if __name__ == "__main__":
    unittest.main()
