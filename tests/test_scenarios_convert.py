"""Scenario-to-ingest conversion: every neutral key maps to an adapter field, partial frame
ticks are counted instead of padded, and the CARLA events stay in their own mapping."""
from __future__ import annotations

import json
import os
import unittest

from ingest import replay
from ingest.base import PROTOCOLS
from scenarios import engine as E
from scenarios import to_ingest as TI

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = E.BASE_TS


def _sig(t, key, value):
    name, unit, proto = E.SIG[key]
    return {"ts": BASE + t, "protocol": proto, "payload": {"vss": name, "value": value, "unit": unit}}


class ConvertCoverageTests(unittest.TestCase):
    def _all_keys_tick(self, t):
        return [
            _sig(t, "speed", 50.0), _sig(t, "accel", -0.5), _sig(t, "steer", 3.0),
            _sig(t, "throttle", 22.0), _sig(t, "brake", 0.0),
            _sig(t, "soc", 71.2), _sig(t, "pack_temp", 31.4),
            _sig(t, "range", 240.5), _sig(t, "energy", 19.8), _sig(t, "ambient", 12.0),
            _sig(t, "hvac", 1500.0), _sig(t, "tyre", 231.0),
        ]

    def test_every_scenario_key_is_carried(self):
        recs = self._all_keys_tick(0.0) + self._all_keys_tick(1.0)
        out, report = TI.convert(recs)
        self.assertEqual(report["unmapped"], {})
        by_msg = {}
        for r in out:
            if r["protocol"] == "can_fd":
                by_msg.setdefault(r["payload"]["message"], []).append(r)
        self.assertEqual(len(by_msg["VCU_Dynamics"]), 2)
        self.assertEqual(len(by_msg["BMS_Energy"]), 2)
        self.assertEqual(len(by_msg["BMS_Status"]), 2)
        props = [r["payload"]["prop"] for r in out if r["protocol"] == "vhal"]
        self.assertIn("RANGE_REMAINING", props)
        self.assertIn("ENV_OUTSIDE_TEMPERATURE", props)
        self.assertIn("TIRE_PRESSURE", props)
        rng = next(r for r in out if r["protocol"] == "vhal" and r["payload"]["prop"] == "RANGE_REMAINING")
        self.assertAlmostEqual(rng["payload"]["value"], 240500.0)

    def test_partial_frame_tick_is_counted_not_padded(self):
        recs = [_sig(0.0, "accel", 0.5), _sig(0.0, "steer", 1.0)]   # missing throttle and brake
        out, report = TI.convert(recs)
        self.assertFalse([r for r in out if r["protocol"] == "can_fd" and
                          r["payload"]["message"] == "VCU_Dynamics"])
        self.assertTrue(any("incomplete tick" in k for k in report["unmapped"]))

    def test_out_of_dbc_range_is_clamped_and_counted(self):
        recs = self._all_keys_tick(0.0)
        recs[1] = _sig(0.0, "accel", 25.0)   # DBC maximum is 20 m/s^2
        out, report = TI.convert(recs)
        self.assertEqual(report["clamped"].get("VCU_Dynamics"), 1)
        frame = next(r for r in out if r["payload"].get("message") == "VCU_Dynamics")
        self.assertEqual(frame["payload"]["signals"]["accel_long"], 20.0)

    def test_trip_markers_carry_class_and_number(self):
        recs = [{"ts": BASE + 5, "protocol": "vhal",
                 "payload": {"event": "TRIP_START", "trip_id": "d02-t3", "class": "highway"}},
                {"ts": BASE + 900, "protocol": "vhal", "payload": {"event": "TRIP_END", "trip_id": "d02-t3"}}]
        out, report = TI.convert(recs)
        self.assertEqual(report["unmapped"], {})
        start = next(r["payload"] for r in out if r["protocol"] == "vhal" and r["payload"].get("value") == 2)
        end = next(r["payload"] for r in out if r["protocol"] == "vhal" and r["payload"].get("value") == 0)
        self.assertEqual(start["prop"], "VENDOR_TRIP_STATE")
        self.assertEqual(start["area"], 203)
        self.assertEqual(start["value"], 2)
        self.assertEqual(end["value"], 0)

    def test_service_and_adas_fields(self):
        recs = [
            {"ts": BASE + 1, "protocol": "someip",
             "payload": {"service": "ChassisControl", "state": "down", "cause": "StopOffer"}},
            {"ts": BASE + 2, "protocol": "adas",
             "payload": {"event": "ADAS_DISENGAGE", "feature": "NOA", "reason": "sensor_blocked",
                         "speed_kmh": 101.0}},
            {"ts": BASE + 3, "protocol": "adas", "payload": {"event": "SENSOR_BLOCKED", "sensor": "front_radar"}},
        ]
        out, report = TI.convert(recs)
        self.assertEqual(report["unmapped"], {})
        down = [r for r in out if r["protocol"] == "someip" and r["payload"].get("kind") == "stop_offer"]
        self.assertEqual(down[0]["payload"]["service"], 0x4020)
        adas_out = [r["payload"] for r in out if r["protocol"] == "adas"]
        self.assertEqual(adas_out[0]["reason"], "sensor_blocked")
        self.assertEqual(adas_out[0]["feature"], "NOA")
        self.assertEqual(adas_out[1]["event"], "SENSOR_BLOCKED")

    def test_carla_events_use_their_own_mapping(self):
        rec = {"ts": BASE + 1, "protocol": "adas",
               "payload": {"event": "LANE_DEPARTURE", "speed_kmh": 60.0}}
        out, report = TI.convert([rec])
        ev = [r["payload"] for r in out if r["protocol"] == "adas"]
        self.assertEqual(ev[0]["event"], "LANE_DEPARTURE_WARNING")
        self.assertEqual(report["unmapped"], {})

    def test_unknown_keys_are_reported_not_dropped_silently(self):
        recs = [{"ts": BASE + 1, "protocol": "uds", "payload": {"dtc": "P0A80", "status": {}, "freeze_frame": {
            "gear": 4}}}]
        _, report = TI.convert(recs)
        self.assertIn("uds freeze: gear", report["unmapped"])


class RealTimelineTests(unittest.TestCase):
    """Runs on a generated timeline (scenarios/out, created by the engine) when present."""

    def test_generated_timelines_convert_with_no_unmapped_keys(self):
        names = ["battery_overheat", "dtc_storm_someip_outage"]
        present = [n for n in names if os.path.exists(os.path.join(ROOT, "scenarios", "out", f"{n}.jsonl"))]
        if not present:
            self.skipTest("no generated scenario timelines in scenarios/out")
        for name in present:
            with open(os.path.join(ROOT, "scenarios", "out", f"{name}.jsonl"), encoding="utf-8") as fh:
                recs = [json.loads(line) for line in fh]
            _, report = TI.convert(recs)
            self.assertEqual(report["unmapped"], {}, name)

    def test_ingest_protocol_names_are_known(self):
        self.assertTrue({"can_fd", "uds", "someip", "vhal", "qnx", "adas", "camera"} <= set(PROTOCOLS))
        self.assertIn(0x320, replay.CAN_ROUTE)
        self.assertIn(0x330, replay.CAN_ROUTE)


if __name__ == "__main__":
    unittest.main()
