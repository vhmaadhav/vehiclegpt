"""Round-trip tests for the seven ingestion adapters, ISO-TP, DTC vectors and SOME/IP-SD state.

Pure Python: no vcan, no network. The transport-level tests live in test_ingest_replay.py.
"""
from __future__ import annotations

import hashlib
import random
import struct
import unittest

from ingest import adas, camera, can_fd, qnx, someip, uds, vhal
from ingest.base import IngestError, Normalised
from ingest.isotp import IsoTpError, IsoTpReassembler, flow_control, segment
from ingest.socketcan import pack_frame, unpack_frame


def _rec(ts: float, proto: str, payload: dict) -> dict:
    return {"ts": ts, "protocol": proto, "payload": payload}


class IsoTpTests(unittest.TestCase):
    def _roundtrip(self, data: bytes, dl: int) -> bytes | None:
        rx = IsoTpReassembler(dl=dl)
        out = None
        for frame in segment(data, dl=dl):
            done = rx.feed(frame)
            if done is not None:
                out = done
        return out

    def test_single_frame_classic(self):
        frames = segment(b"\x01\x02\x03", dl=8)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0][:4], bytes([0x03, 1, 2, 3]))
        self.assertEqual(len(frames[0]), 8)
        self.assertEqual(self._roundtrip(b"\x01\x02\x03", 8), b"\x01\x02\x03")

    def test_multi_frame_classic_layout(self):
        data = bytes(range(20))
        frames = segment(data, dl=8)
        self.assertEqual(frames[0][:2], bytes([0x10, 20]))       # FF with 12-bit length 20
        self.assertEqual(frames[1][0], 0x21)                      # CF sn 1
        self.assertEqual(frames[2][0], 0x22)                      # CF sn 2
        self.assertEqual(len(frames), 3)                          # FF(6) + CF(7) + CF(7)
        self.assertEqual(self._roundtrip(data, 8), data)

    def test_sequence_number_wraps(self):
        data = bytes(random.Random(1).randrange(256) for _ in range(7 * 20 + 6))
        self.assertEqual(self._roundtrip(data, 8), data)

    def test_random_lengths_roundtrip(self):
        rng = random.Random(7)
        for n in list(range(1, 60)) + [rng.randrange(60, 900) for _ in range(40)]:
            data = bytes(rng.randrange(256) for _ in range(n))
            self.assertEqual(self._roundtrip(data, 8), data, n)
            self.assertEqual(self._roundtrip(data, 64), data, n)

    def test_fd_single_frame_uses_escape_length(self):
        data = bytes(range(62))
        frames = segment(data, dl=64)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0][:2], bytes([0x00, 62]))
        self.assertEqual(len(frames[0]), 64)

    def test_first_frame_produces_flow_control(self):
        rx = IsoTpReassembler(dl=8)
        rx.feed(segment(bytes(20), dl=8)[0])
        self.assertEqual(rx.flow_control_out, bytes([0x30, 0x00, 0x00]))
        self.assertEqual(flow_control(block_size=4, st_min=10), bytes([0x30, 4, 10]))

    def test_sequence_error_is_reported_and_resets(self):
        frames = segment(bytes(range(20)), dl=8)
        rx = IsoTpReassembler(dl=8)
        rx.feed(frames[0])
        with self.assertRaises(IsoTpError):
            rx.feed(frames[2])  # skipped sn 1
        self.assertIsNone(rx._buf)

    def test_consecutive_frame_without_first_frame(self):
        with self.assertRaises(IsoTpError):
            IsoTpReassembler(dl=8).feed(bytes([0x21, 1, 2, 3, 4, 5, 6, 7]))

    def test_oversize_classic_rejected(self):
        with self.assertRaises(IsoTpError):
            segment(bytes(5000), dl=8)


class DtcTests(unittest.TestCase):
    def test_known_vectors(self):
        self.assertEqual(uds.decode_dtc(bytes([0x01, 0x13, 0x00])), "P0113")
        self.assertEqual(uds.decode_dtc(bytes([0x41, 0x23, 0x00])), "C0123")
        self.assertEqual(uds.decode_dtc(bytes([0x80, 0x00, 0x00])), "B0000")
        self.assertEqual(uds.decode_dtc(bytes([0xC1, 0x00, 0x00])), "U0100")
        self.assertEqual(uds.decode_dtc(bytes([0xF3, 0xFF, 0x00])), "U33FF")

    def test_encode_decode_roundtrip(self):
        for code in ("P0113", "C0123", "B1A2B", "U3FFF", "P0A7F"):
            self.assertEqual(uds.decode_dtc(uds.encode_dtc(code)), code)

    def test_bad_code_rejected(self):
        with self.assertRaises(IngestError):
            uds.encode_dtc("X0113")

    def test_status_bits(self):
        self.assertEqual(uds.decode_status(0x09), ["testFailed", "confirmedDTC"])
        self.assertEqual(uds.decode_status(0x08), ["confirmedDTC"])
        self.assertEqual(uds.decode_status(0x00), [])


class UdsAdapterTests(unittest.TestCase):
    def _run(self, record):
        enc = uds.UdsAdapter()
        dec = uds.UdsAdapter()
        out = []
        for wire in enc.encode(record):
            out += dec.decode(wire, 100.0)
        return out

    def test_dtc_report_with_freeze_frame(self):
        out = self._run(_rec(0, "uds", {"dtcs": [
            {"code": "P0113", "status": 0x01, "freeze": {"temp_c": 31.0, "soc_pct": 79}}]}))
        by_name = {n.name: n for n in out}
        self.assertEqual(by_name["DTC_REPORTED"].value, "P0113")
        self.assertIn("testFailed", by_name["DTC_REPORTED"].raw_ref)
        self.assertNotIn("confirmedDTC", by_name["DTC_REPORTED"].raw_ref)
        self.assertEqual(by_name["DTC_SNAPSHOT"].value, "P0113")
        temp = by_name["Vehicle.Powertrain.TractionBattery.Temperature"]
        self.assertAlmostEqual(temp.value, 31.0)
        self.assertEqual(temp.unit, "degC")
        soc = by_name["Vehicle.Powertrain.TractionBattery.StateOfCharge.Current"]
        self.assertEqual(soc.value, 79)

    def test_confirmed_dtc_is_named_confirmed(self):
        out = self._run(_rec(0, "uds", {"dtcs": [{"code": "U0100", "status": 0x08}]}))
        self.assertEqual([n.name for n in out], ["DTC_CONFIRMED"])

    def test_multi_dtc_list_splits_into_one_report(self):
        out = self._run(_rec(0, "uds", {"dtcs": [{"code": "P0113", "status": 0x09},
                                                 {"code": "C0123", "status": 0x01}]}))
        self.assertEqual([n.value for n in out], ["P0113", "C0123"])

    def test_negative_response(self):
        dec = uds.UdsAdapter()
        wire = pack_frame(0x7E8, bytes([0x03, 0x7F, 0x19, 0x12, 0, 0, 0, 0]))
        out = dec.decode(wire, 5.0)
        self.assertEqual(out[0].name, "UDS_NEGATIVE_RESPONSE")
        self.assertEqual(out[0].raw_ref, "NRC=0x12")

    def test_other_ids_ignored(self):
        self.assertEqual(uds.UdsAdapter().decode(pack_frame(0x123, bytes(8)), 1.0), [])

    def test_freeze_value_out_of_byte_range_rejected(self):
        with self.assertRaises(IngestError):
            uds.build_dtc_report([{"code": "P0113", "status": 1, "freeze": {"temp_c": 300}}])


class CanFdTests(unittest.TestCase):
    def setUp(self):
        self.adapter = can_fd.CanFdAdapter()

    def test_dbc_parses_two_messages(self):
        msgs = self.adapter.messages
        self.assertEqual(set(msgs), {768, 784, 800, 816})
        self.assertEqual(msgs[768].length, 64)
        self.assertTrue(msgs[768].brs)
        self.assertEqual(len(msgs[768].signals), 4 + 16)
        self.assertEqual(msgs[784].length, 16)

    def test_roundtrip_signals_in_store_units(self):
        values = {"pack_soc": 78.25, "pack_temp": 31.5, "pack_voltage": 390.2, "pack_current": -12.5}
        for i in range(1, 17):
            values[f"cell_temp_{i:02d}"] = 20.0 + i
        wire = self.adapter.encode(_rec(0, "can_fd", {"message": "BMS_Status", "signals": values}))[0]
        self.assertEqual(len(wire), 72)
        frame = unpack_frame(wire)
        self.assertTrue(frame.fd and frame.brs and len(frame.data) == 64)
        out = self.adapter.decode(wire, 42.0)
        by_name = {n.name: n for n in out}
        self.assertAlmostEqual(by_name["Vehicle.Powertrain.TractionBattery.StateOfCharge.Current"].value, 78.25)
        self.assertAlmostEqual(by_name["Vehicle.Powertrain.TractionBattery.Temperature"].value, 31.5, places=2)
        self.assertEqual(by_name["Vehicle.Powertrain.TractionBattery.Temperature"].ts, 42.0)

    def test_full_message_decode_including_negative_signal(self):
        msg = self.adapter.by_name["BMS_Status"]
        data = can_fd.encode_message(msg, {"pack_current": -12.5, "cell_temp_16": 85})
        got = can_fd.decode_message(msg, data)
        self.assertAlmostEqual(got["pack_current"], -12.5)
        self.assertAlmostEqual(got["cell_temp_16"], 85)

    def test_out_of_range_value_rejected(self):
        with self.assertRaises(IngestError):
            self.adapter.encode(_rec(0, "can_fd", {"message": "BMS_Status", "signals": {"pack_soc": 500}}))

    def test_classic_frame_on_fd_id_is_ignored(self):
        self.assertEqual(self.adapter.decode(pack_frame(768, bytes(8)), 1.0), [])

    def test_motorola_signal_is_refused(self):
        bad = 'BO_ 5 X: 8 N\n SG_ s : 7|8@0+ (1,0) [0|255] "" N\n'
        with self.assertRaises(IngestError):
            can_fd.parse_dbc(bad)

    def test_vehicle_speed_maps_to_vss(self):
        data = can_fd.encode_message(self.adapter.by_name["PT_Vehicle"],
                                     {"vehicle_speed": 88.5, "motor_torque": 45.0})
        wire = pack_frame(784, data, fd=True, brs=True)
        out = self.adapter.decode(wire, 3.0)
        self.assertEqual(out[0].name, "Vehicle.Speed")
        self.assertAlmostEqual(out[0].value, 88.5)


class SomeIpTests(unittest.TestCase):
    def test_header_layout(self):
        raw = someip.build_event(0x4010, 0x8001, 12.5, session=3)
        self.assertEqual(len(raw), 16 + 4)
        svc, method, length, client, session, proto, iface, mtype, rc = someip.HDR.unpack_from(raw)
        self.assertEqual((svc, method, length, session, mtype), (0x4010, 0x8001, 12, 3, 0x02))
        self.assertEqual((proto, iface, rc), (1, 1, 0))

    def test_event_roundtrip(self):
        ad = someip.SomeIpAdapter()
        wire = ad.encode(_rec(0, "someip", {"kind": "event", "service": 0x4010,
                                            "signal": "soc_pct", "value": 77.5}))[0]
        out = ad.decode(wire, 9.0)
        self.assertEqual(out[0].name, "Vehicle.Powertrain.TractionBattery.StateOfCharge.Current")
        self.assertAlmostEqual(out[0].value, 77.5)

    def test_length_mismatch_rejected(self):
        raw = someip.build_event(0x4010, 0x8002, 30.0, 1) + b"\x00"
        with self.assertRaises(IngestError):
            someip.SomeIpAdapter().decode(raw, 1.0)

    def test_sd_offer_up_then_stop_offer_down(self):
        ad = someip.SomeIpAdapter()
        up = ad.decode(ad.encode(_rec(0, "someip", {"kind": "offer", "ttl": 3}))[0], 1.0)
        self.assertEqual([n.name for n in up], ["SOMEIP_SERVICE_UP"])
        self.assertEqual(up[0].value, "BatteryManagement")
        self.assertTrue(ad.is_up())
        down = ad.decode(ad.encode(_rec(0, "someip", {"kind": "stop_offer"}))[0], 2.0)
        self.assertEqual([n.name for n in down], ["SOMEIP_SERVICE_DOWN"])
        self.assertFalse(ad.is_up())

    def test_notifications_dropped_while_down(self):
        ad = someip.SomeIpAdapter()
        ad.decode(ad.encode(_rec(0, "someip", {"kind": "stop_offer"}))[0], 1.0)
        note = ad.encode(_rec(0, "someip", {"kind": "event", "signal": "battery_temp_c", "value": 30}))[0]
        self.assertEqual(ad.decode(note, 2.0), [])

    def test_ttl_expiry_marks_service_down(self):
        ad = someip.SomeIpAdapter()
        ad.decode(ad.encode(_rec(0, "someip", {"kind": "offer", "ttl": 3}))[0], 10.0)
        self.assertEqual(ad.expire(12.0), [])
        gone = ad.expire(14.5)
        self.assertEqual([n.name for n in gone], ["SOMEIP_SERVICE_DOWN"])
        self.assertEqual(ad.expire(20.0), [])  # reported once

    def test_sd_bad_entries_length_rejected(self):
        # entries length 5 is not a multiple of 16
        body = bytes([0x80, 0, 0, 0]) + struct.pack(">I", 5) + b"\x01" * 5 + struct.pack(">I", 0)
        raw = someip.build_header(someip.SD_SERVICE, someip.SD_METHOD, len(body), 1,
                                  someip.MSG_NOTIFICATION) + body
        with self.assertRaises(IngestError):
            someip.SomeIpAdapter().decode(raw, 1.0)


class VhalTests(unittest.TestCase):
    def setUp(self):
        self.ad = vhal.VhalAdapter(battery_capacity_wh=75000.0)

    def test_property_ids(self):
        self.assertEqual(vhal.PERF_VEHICLE_SPEED, 0x11600207)
        self.assertEqual(vhal.EV_BATTERY_LEVEL, 0x11600309)

    def test_speed_is_converted_to_kmh(self):
        wire = self.ad.encode(_rec(5.0, "vhal", {"prop": "PERF_VEHICLE_SPEED", "value": 27.7}))[0]
        out = self.ad.decode(wire, None)
        self.assertEqual(out[0].name, "Vehicle.Speed")
        self.assertAlmostEqual(out[0].value, 99.72, places=2)
        self.assertEqual(out[0].ts, 5.0)

    def test_battery_level_wh_to_soc(self):
        wire = self.ad.encode(_rec(1.0, "vhal", {"prop": "EV_BATTERY_LEVEL", "value": 37500}))[0]
        out = self.ad.decode(wire, None)
        self.assertAlmostEqual(out[0].value, 50.0)

    def test_gear_is_event(self):
        wire = self.ad.encode(_rec(1.0, "vhal", {"prop": "GEAR_SELECTION", "value": 8}))[0]
        self.assertEqual(self.ad.decode(wire, None)[0].value, "DRIVE")

    def test_unmapped_property_is_counted_not_fatal(self):
        raw = b'{"propId": 287310850, "areaId": 0, "timestamp": 1.0, "value": 3}\n'
        self.assertEqual(self.ad.decode(raw, None), [])
        self.assertEqual(self.ad.unmapped, 1)

    def test_bad_line_rejected(self):
        with self.assertRaises(IngestError):
            self.ad.decode(b"not json", None)


class QnxTests(unittest.TestCase):
    def test_roundtrip_warning(self):
        ad = qnx.QnxAdapter()
        wire = ad.encode(_rec(1790812800.25, "qnx", {"bufset": "io-pkt", "sev": "WARN",
                                                    "pid": 1234, "tid": 3, "message": "link flap"}))[0]
        out = ad.decode(wire)
        self.assertEqual(out[0].name, "QNX_WARNING")
        self.assertEqual(out[0].value, "link flap")
        self.assertAlmostEqual(out[0].ts, 1790812800.25, places=3)
        self.assertIn("io-pkt", out[0].raw_ref)

    def test_error_and_info_mapping(self):
        ad = qnx.QnxAdapter()
        line = qnx.format_line(1790812800.0, "dev-hid", "CRITICAL", 5, 1, "x").encode()
        self.assertEqual(ad.decode(line)[0].name, "QNX_ERROR")
        info = qnx.format_line(1790812800.0, "dev-hid", "INFO", 5, 1, "ok").encode()
        self.assertEqual(ad.decode(info), [])
        self.assertEqual(ad.dropped_severity, 1)

    def test_unparseable_line_rejected(self):
        with self.assertRaises(IngestError):
            qnx.QnxAdapter().decode(b"garbage line")


class AdasTests(unittest.TestCase):
    def test_event_and_speed(self):
        ad = adas.AdasAdapter()
        wire = ad.encode(_rec(11.5, "adas", {"event": "ADAS_DISENGAGE", "reason": "driver_brake",
                                             "speed_kmh": 62.5}))[0]
        out = ad.decode(wire, None)
        self.assertEqual(out[0].name, "ADAS_DISENGAGE")
        self.assertEqual(out[0].value, "driver_brake")
        self.assertEqual(out[1].name, "Vehicle.Speed")
        self.assertEqual(out[1].ts, 11.5)

    def test_location_fields_are_dropped(self):
        ad = adas.AdasAdapter()
        raw = (b'{"ts": 1.0, "event": "AEB_ACTIVATION", "reason": "emergency_brake", '
               b'"speed_kmh": 40, "lat": 12.9, "lon": 77.6}')
        out = ad.decode(raw, None)
        self.assertEqual(ad.dropped_fields, 2)
        self.assertEqual(out[0].name, "AEB_ACTIVATION")

    def test_unknown_event_rejected(self):
        with self.assertRaises(IngestError):
            adas.AdasAdapter().decode(b'{"ts":1,"event":"CAR_EXPLODES","speed_kmh":1}', None)


class CameraTests(unittest.TestCase):
    DIGEST = hashlib.sha256(b"frame").hexdigest()

    def test_metadata_roundtrip_without_thumbnail_path(self):
        ad = camera.CameraAdapter()
        wire = ad.encode(_rec(20.0, "camera", {"camera_id": "front_wide", "trigger": "AEB_ACTIVATION",
                                               "frame_sha256": self.DIGEST,
                                               "thumb_path": "/var/tmp/x.jpg"}))[0]
        self.assertNotIn(b"thumb_path", wire)
        out = ad.decode(wire, None)
        self.assertEqual(out[0].name, "CAMERA_TRIGGER")
        self.assertEqual(out[0].value, "AEB_ACTIVATION")
        self.assertIn(self.DIGEST[:16], out[0].raw_ref)

    def test_image_bytes_are_refused_on_encode_and_decode(self):
        ad = camera.CameraAdapter()
        with self.assertRaises(IngestError):
            ad.encode(_rec(1.0, "camera", {"camera_id": "f", "trigger": "ADAS_DISENGAGE",
                                           "frame_sha256": self.DIGEST, "image": "AAAA"}))
        with self.assertRaises(IngestError):
            ad.decode(b'{"ts":1,"camera_id":"f","trigger":"ADAS_DISENGAGE",'
                      b'"frame_sha256":"%s","video":"x"}' % self.DIGEST.encode(), None)
        self.assertEqual(ad.rejected, 2)

    def test_bad_digest_rejected(self):
        with self.assertRaises(IngestError):
            camera.CameraAdapter().encode(_rec(1.0, "camera", {"camera_id": "f",
                                                              "trigger": "ADAS_DISENGAGE",
                                                              "frame_sha256": "xyz"}))


class SocketCanFrameTests(unittest.TestCase):
    def test_classic_and_fd_roundtrip(self):
        c = unpack_frame(pack_frame(0x7E8, b"\x03\x7f\x19\x12"))
        self.assertEqual((c.can_id, c.data, c.fd), (0x7E8, b"\x03\x7f\x19\x12", False))
        f = unpack_frame(pack_frame(0x300, bytes(64), fd=True, brs=True))
        self.assertEqual((len(f.data), f.fd, f.brs), (64, True, True))

    def test_invalid_fd_length_rejected(self):
        with self.assertRaises(ValueError):
            pack_frame(0x300, bytes(9), fd=True)


if __name__ == "__main__":
    unittest.main()
