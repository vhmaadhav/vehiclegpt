"""CARLA bridge mapping (no CARLA needed) and the explicit failure when CARLA is absent."""
from __future__ import annotations

import importlib.util
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scenarios import carla_bridge as C  # noqa: E402


class TestMapping(unittest.TestCase):
    def test_self_test_produces_expected_events(self):
        recs = C.self_test()["records"]
        events = [r["payload"]["event"] for r in recs if "event" in r["payload"]]
        self.assertEqual(events, ["COLLISION", "LANE_DEPARTURE", "HARD_BRAKE"])

    def test_speed_is_converted_to_km_per_h(self):
        recs = C.frame_to_records(0.0, {"speed_mps": 10.0})
        speed = [r for r in recs if r["payload"].get("vss") == "Vehicle.Speed"][0]
        self.assertAlmostEqual(speed["payload"]["value"], 36.0, places=3)
        self.assertEqual(speed["payload"]["unit"], "km/h")

    def test_steering_uses_max_angle(self):
        recs = C.frame_to_records(0.0, {"speed_mps": 0.0, "steer": 0.5, "max_steer_deg": 70.0})
        steer = [r for r in recs if r["payload"].get("vss") == "Vehicle.Chassis.SteeringWheel.Angle"][0]
        self.assertAlmostEqual(steer["payload"]["value"], 35.0, places=3)

    def test_no_hard_brake_without_previous_frame(self):
        recs = C.frame_to_records(0.0, {"speed_mps": 0.0, "dt_s": 1.0})
        self.assertFalse(any(r["payload"].get("event") == "HARD_BRAKE" for r in recs))


@unittest.skipIf(importlib.util.find_spec("carla") is not None, "CARLA installed; live path differs")
class TestLiveAbsent(unittest.TestCase):
    def test_record_scenario_refuses_without_carla(self):
        with self.assertRaises(RuntimeError):
            C.record_scenario("127.0.0.1", 2000, "hard_brake", "/tmp/unused.jsonl")


if __name__ == "__main__":
    unittest.main()
