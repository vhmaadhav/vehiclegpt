"""Adapter coverage added for the scenario fields: new VHAL properties, CAN-FD dynamics and energy
frames, ADAS event types, the ChassisControl service, UDS freeze-frame speed and ambient, and the
camera confidence. Pure Python; no vcan, no network.
"""
from __future__ import annotations

import unittest

from ingest import adas, camera, can_fd, someip, uds, vhal
from ingest.base import IngestError
from ingest.socketcan import pack_frame

VSS_KM = "Vehicle.Powertrain.Range"


def _rec(ts, proto, payload):
    return {"ts": ts, "protocol": proto, "payload": payload}


class VhalCoverageTests(unittest.TestCase):
    def setUp(self):
        self.a = vhal.VhalAdapter()

    def _decode(self, prop_id, value, area=0):
        import json
        raw = json.dumps({"propId": prop_id, "areaId": area, "timestamp": 10.0, "value": value}).encode()
        return self.a.decode(raw)

    def test_new_property_ids_are_distinct(self):
        ids = [vhal.RANGE_REMAINING, vhal.ENV_OUTSIDE_TEMPERATURE, vhal.TIRE_PRESSURE,
               vhal.EV_BATTERY_INSTANTANEOUS_CHARGE_RATE, vhal.VENDOR_TRIP_STATE,
               vhal.VENDOR_BATTERY_OVERHEAT_WARN, vhal.VENDOR_CHARGE_COMPLETE]
        self.assertEqual(len(set(ids)), len(ids))

    def test_range_remaining_metres_to_km(self):
        out = self._decode(vhal.RANGE_REMAINING, 312500.0)
        self.assertEqual(out[0].name, VSS_KM)
        self.assertAlmostEqual(out[0].value, 312.5)
        self.assertEqual(out[0].unit, "km")

    def test_ambient_temperature(self):
        out = self._decode(vhal.ENV_OUTSIDE_TEMPERATURE, 10.5)
        self.assertEqual(out[0].name, "Vehicle.Exterior.AirTemperature")
        self.assertAlmostEqual(out[0].value, 10.5)

    def test_tyre_pressure_only_for_left_front_wheel(self):
        out = self._decode(vhal.TIRE_PRESSURE, 231.0, area=vhal.WHEEL_LEFT_FRONT)
        self.assertEqual(out[0].name, "Vehicle.Chassis.Axle.Row1.Wheel.Left.Tire.Pressure")
        self.assertEqual(out[0].unit, "kPa")
        self.assertEqual(self._decode(vhal.TIRE_PRESSURE, 231.0, area=2), [])
        self.assertEqual(self.a.unmapped, 1)

    def test_charge_rate_watts_to_kw(self):
        out = self._decode(vhal.EV_BATTERY_INSTANTANEOUS_CHARGE_RATE, 7400.0)
        self.assertAlmostEqual(out[0].value, 7.4)
        self.assertEqual(out[0].unit, "kW")

    def test_trip_markers_are_events_with_trip_number(self):
        start = self._decode(vhal.VENDOR_TRIP_STATE, 2, area=105)   # d01-t5, highway
        self.assertEqual(start[0].name, "TRIP_START")
        self.assertEqual(start[0].value, "highway")
        self.assertIn("trip=d01-t5", start[0].raw_ref)
        end = self._decode(vhal.VENDOR_TRIP_STATE, 0, area=105)
        self.assertEqual(end[0].name, "TRIP_END")

    def test_overheat_and_charge_complete_events(self):
        self.assertEqual(self._decode(vhal.VENDOR_BATTERY_OVERHEAT_WARN, 55.2)[0].name, "BATTERY_OVERHEAT_WARN")
        self.assertEqual(self._decode(vhal.VENDOR_CHARGE_COMPLETE, 90.0)[0].name, "CHARGE_COMPLETE")

    def test_unknown_trip_state_rejected(self):
        with self.assertRaises(IngestError):
            self._decode(vhal.VENDOR_TRIP_STATE, 9)

    def test_encode_roundtrip_of_new_properties(self):
        import json
        wire = self.a.encode(_rec(3.0, "vhal", {"prop": "RANGE_REMAINING", "area": 0, "value": 300000.0}))[0]
        obj = json.loads(wire)
        self.assertEqual(obj["propId"], vhal.RANGE_REMAINING)
        self.assertEqual(self.a.decode(wire)[0].name, VSS_KM)


class CanFdCoverageTests(unittest.TestCase):
    def setUp(self):
        self.adapter = can_fd.CanFdAdapter()

    def test_vcu_dynamics_roundtrip_to_vss(self):
        msg = self.adapter.by_name["VCU_Dynamics"]
        data = can_fd.encode_message(msg, {"accel_long": -1.25, "steer_angle": -12.5,
                                           "accel_pedal": 40.0, "brake_pedal": 0.0})
        wire = pack_frame(0x320, data, fd=True, brs=True)
        got = {n.name: n.value for n in self.adapter.decode(wire, 7.0)}
        self.assertAlmostEqual(got["Vehicle.Acceleration.Longitudinal"], -1.25, places=3)
        self.assertAlmostEqual(got["Vehicle.Chassis.SteeringWheel.Angle"], -12.5, places=2)
        self.assertAlmostEqual(got["Vehicle.Driver.AcceleratorPedalPosition"], 40.0, places=1)
        self.assertAlmostEqual(got["Vehicle.Demo.Brake.PedalPosition"], 0.0, places=1)

    def test_bms_energy_roundtrip_to_vss(self):
        msg = self.adapter.by_name["BMS_Energy"]
        data = can_fd.encode_message(msg, {"hvac_power": 2275.0, "energy_consumption": 28.4})
        wire = pack_frame(0x330, data, fd=True, brs=True)
        got = {n.name: n.value for n in self.adapter.decode(wire, 9.0)}
        self.assertAlmostEqual(got["Vehicle.Demo.Hvac.Power"], 2275.0)
        self.assertAlmostEqual(got["Vehicle.Demo.Energy.ConsumptionPer100km"], 28.4, places=2)

    def test_pedal_above_range_rejected(self):
        msg = self.adapter.by_name["VCU_Dynamics"]
        with self.assertRaises(IngestError):
            can_fd.encode_message(msg, {"accel_pedal": 150.0})

    def test_dynamics_and_energy_are_brs_frames(self):
        self.assertTrue(self.adapter.messages[0x320].brs)
        self.assertTrue(self.adapter.messages[0x330].brs)


class AdasCoverageTests(unittest.TestCase):
    def setUp(self):
        self.a = adas.AdasAdapter()

    def test_sensor_blocked_needs_no_speed(self):
        wire = self.a.encode(_rec(5.0, "adas", {"event": "SENSOR_BLOCKED", "sensor": "front_radar"}))[0]
        out = self.a.decode(wire, 5.0)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].name, "SENSOR_BLOCKED")
        self.assertIn("sensor=front_radar", out[0].raw_ref)

    def test_lane_departure_warning_and_collision_are_allowed(self):
        for event, reason in (("LANE_DEPARTURE_WARNING", "lane_departure"), ("COLLISION", "collision")):
            wire = self.a.encode(_rec(1.0, "adas", {"event": event, "reason": reason, "speed_kmh": 40.0}))[0]
            out = self.a.decode(wire, 1.0)
            self.assertEqual(out[0].name, event)
            self.assertEqual(out[0].value, reason)

    def test_disengagement_keeps_feature_and_lane_reason(self):
        wire = self.a.encode(_rec(2.0, "adas", {"event": "ADAS_DISENGAGE", "feature": "LKA",
                                                "reason": "lane_lines_lost", "speed_kmh": 96.0}))[0]
        out = self.a.decode(wire, 2.0)
        self.assertEqual(out[0].value, "lane_lines_lost")
        self.assertIn("feature=LKA", out[0].raw_ref)
        self.assertEqual(out[1].name, "Vehicle.Speed")

    def test_unknown_event_still_rejected(self):
        with self.assertRaises(IngestError):
            self.a.encode(_rec(0.0, "adas", {"event": "PARTY", "speed_kmh": 1.0}))

    def test_disengage_without_speed_rejected(self):
        with self.assertRaises(IngestError):
            self.a.encode(_rec(0.0, "adas", {"event": "ADAS_DISENGAGE", "reason": "driver_override"}))


class SomeIpCoverageTests(unittest.TestCase):
    def test_chassis_control_service_id_and_name(self):
        self.assertEqual(someip.SERVICE_CHASSIS, 0x4020)
        self.assertEqual(someip.SERVICE_NAMES[0x4020], "ChassisControl")

    def test_chassis_control_stop_offer_goes_down(self):
        a = someip.SomeIpAdapter()
        up = someip.build_offer(0x4020, 1, 1, 0, 0xFFFFFF, session=1)
        self.assertEqual(a.decode(up, 1.0)[0].name, "SOMEIP_SERVICE_UP")
        down = someip.build_offer(0x4020, 1, 1, 0, 0, session=2)
        out = a.decode(down, 3.0)
        self.assertEqual(out[0].name, "SOMEIP_SERVICE_DOWN")
        self.assertEqual(out[0].value, "ChassisControl")
        self.assertFalse(a.is_up(0x4020))


class UdsFreezeCoverageTests(unittest.TestCase):
    def test_speed_and_ambient_round_trip(self):
        dtcs = [{"code": "U0100", "status": 0x08,
                 "freeze": {"speed_kmh": 96.0, "ambient_c": -3.0, "temp_c": 22.0, "soc_pct": 64.0}}]
        msgs = uds.build_dtc_report(dtcs)
        snapshot = msgs[1]
        a = uds.UdsAdapter()
        out = a._parse(snapshot, 4.0)
        by_name = {n.name: n for n in out}
        self.assertAlmostEqual(by_name["Vehicle.Speed"].value, 96.0)
        self.assertEqual(by_name["Vehicle.Speed"].unit, "km/h")
        self.assertAlmostEqual(by_name["Vehicle.Exterior.AirTemperature"].value, -3.0)
        self.assertEqual(len(out), 5)   # DTC_SNAPSHOT plus four freeze values

    def test_ambient_below_minus_forty_does_not_fit(self):
        with self.assertRaises(IngestError):
            uds.build_dtc_report([{"code": "U0100", "status": 0x08, "freeze": {"ambient_c": -50.0}}])


class CameraConfidenceTests(unittest.TestCase):
    def test_confidence_travels_and_is_bounded(self):
        a = camera.CameraAdapter()
        digest = "ab" * 32
        wire = a.encode(_rec(1.0, "camera", {"camera_id": "front_wide", "trigger": "ADAS_DISENGAGE",
                                             "frame_sha256": digest, "confidence": 0.3456}))[0]
        out = a.decode(wire, 1.0)
        self.assertIn("confidence=0.346", out[0].raw_ref)


if __name__ == "__main__":
    unittest.main()
