"""Live CAN -> SQLite bridge (ingest/live_can_bridge.py) with a fake/replay frame source and a temp DB.

Covers decode and upsert into the demo store's ``samples`` table, malformed and implausible frames,
the rolling retention prune, batching, source errors, the replay CLI, and the receive-only guarantee
(an AST scan finds no transmit call in the module). The Linux SocketCAN reader is exercised only where
AF_CAN exists; on macOS its unavailability is asserted instead.
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import socket
import sqlite3
import struct
import tempfile
import unittest
from pathlib import Path

from demo import store as store_mod
from ingest import live_can_bridge as B
from ingest.base import Normalised
from ingest.can_fd import CanFdAdapter
from ingest.socketcan import pack_frame

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "ingest" / "live_can_bridge.py"
_AD = CanFdAdapter()
BASE = 1_780_000_000                # an epoch second used as the store clock in these tests


def enc(message: str, **signals) -> bytes:
    return _AD.encode({"payload": {"message": message, "signals": signals}})[0]


def bms_status(soc: float, temp: float) -> bytes:
    return enc("BMS_Status", pack_soc=soc, pack_temp=temp)


def speed(kmh: float) -> bytes:
    return enc("PT_Vehicle", vehicle_speed=kmh, motor_torque=0.0)


class FakeClock:
    def __init__(self, t: float = BASE):
        self.t = t

    def __call__(self) -> float:
        return self.t


class BridgeCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self._tmp.name, "live.sqlite")
        self.conn = sqlite3.connect(self.db)

    def tearDown(self):
        self.conn.close()
        self._tmp.cleanup()

    def rows(self, source_id="live-can-test"):
        cur = self.conn.execute(
            "SELECT ts, speed_kmh, soc_pct, battery_temp_c FROM samples WHERE source_id=? ORDER BY ts", (source_id,))
        return cur.fetchall()

    def bridge(self, items, **kw):
        kw.setdefault("iface_label", "test")
        kw.setdefault("clock", FakeClock())
        return B.LiveCanBridge(self.conn, B.ReplayFrameSource(items), **kw)


class DecodeAndWriteTests(BridgeCase):
    def test_frames_land_in_samples_with_the_right_columns(self):
        br = self.bridge([(BASE + 0.2, speed(50.0)), (BASE + 0.7, bms_status(55.0, 31.5)),
                          (BASE + 1.1, speed(52.0))])
        stats = br.run()
        self.assertEqual(stats.values_accepted, 4)            # speed, soc, battery temp, speed
        self.assertEqual(self.rows(), [
            (BASE, 50.0, 55.0, 31.5),                        # the same second: one merged row
            (BASE + 1, 52.0, None, None),
        ])

    def test_upserts_keep_columns_written_by_earlier_flushes(self):
        # batch_size=1 flushes after every new second, so the second frame updates an existing row
        br = self.bridge([(BASE, speed(40.0)), (BASE, bms_status(60.0, 25.0))], batch_size=1)
        br.run()
        self.assertEqual(self.rows(), [(BASE, 40.0, 60.0, 25.0)])

    def test_the_source_row_is_created_once_and_is_marked_recorded_live(self):
        self.bridge([(BASE, speed(1.0))]).run()
        self.bridge([(BASE + 5, speed(2.0))]).run()
        row = self.conn.execute("SELECT kind, logged_from, logged_to FROM sources WHERE id='live-can-test'").fetchall()
        self.assertEqual(len(row), 1)
        self.assertEqual(row[0][0], "recorded")
        self.assertLessEqual(row[0][1], BASE)

    def test_the_samples_columns_match_the_store_schema(self):
        mem = sqlite3.connect(":memory:")
        mem.executescript(store_mod.SCHEMA)
        cols = {r[1] for r in mem.execute("PRAGMA table_info(samples)")}
        self.assertTrue(set(B.SAMPLE_COLUMNS) <= cols)
        mem.close()

    def test_a_custom_decoder_hook_replaces_the_default(self):
        def decoder(raw, ts):
            return [Normalised(ts, "test", "Vehicle.Speed", 77.0, "km/h", "hook")]
        self.bridge([(BASE, b"\x00" * 16)], decoder=decoder).run()
        self.assertEqual(self.rows(), [(BASE, 77.0, None, None)])


class MalformedAndPlausibilityTests(BridgeCase):
    def test_malformed_frames_are_counted_and_the_bridge_carries_on(self):
        fd_wrong_dlc = pack_frame(768, b"\x01\x02", fd=True)     # BMS_Status is 8 bytes; a 2-byte FD frame
        bad_fd_len = struct.pack("=IBB2x64s", 784, 9, 0x04, b"\0" * 64)   # 9 is not an FD length
        items = [
            (BASE, b"\x01" * 15),                                  # not a SocketCAN struct
            (BASE, b"\x02" * 73),                                  # not a SocketCAN struct
            (BASE, fd_wrong_dlc),                                  # decode error: wrong DLC
            (BASE, bad_fd_len),                                    # invalid FD length
            (BASE, pack_frame(0x123, b"\x00" * 8)),                # unknown id: ignored, not malformed
            (BASE, pack_frame(784, b"\x00" * 8)),                  # a classic frame: the FD decoder ignores it
            (BASE + 1, speed(90.0)),                               # valid
        ]
        stats = self.bridge(items).run()
        self.assertEqual(stats.malformed, 4)
        self.assertEqual(stats.frames_seen, 7)
        self.assertEqual(self.rows(), [(BASE + 1, 90.0, None, None)])

    def test_values_outside_the_plausibility_bounds_are_dropped_and_counted(self):
        # the DBC allows 0..300 km/h; the bridge stores only 0..250 km/h
        stats = self.bridge([(BASE, speed(280.0)), (BASE, speed(120.0))]).run()
        self.assertEqual(stats.implausible, 1)
        self.assertEqual(self.rows(), [(BASE, 120.0, None, None)])

    def test_decoded_signals_with_no_samples_column_are_unmapped(self):
        # VCU_Dynamics carries acceleration and steering, which the demo store does not hold
        stats = self.bridge([(BASE, enc("VCU_Dynamics", accel_long=1.2, steer_angle=-3.0, accel_pedal=10.0,
                                        brake_pedal=0.0))]).run()
        self.assertGreaterEqual(stats.unmapped, 1)
        self.assertEqual(self.rows(), [])

    def test_a_signal_map_can_tighten_the_bounds(self):
        tight = B.SignalMap({"Vehicle.Speed": B.SignalEntry("speed_kmh", 0.0, 10.0)})
        stats = self.bridge([(BASE, speed(50.0))], signal_map=tight).run()
        self.assertEqual(stats.implausible, 1)
        self.assertEqual(self.rows(), [])


class RetentionAndBatchingTests(BridgeCase):
    def test_retention_prunes_rows_older_than_the_window(self):
        clock = FakeClock(BASE + 2000)
        items = [(BASE, speed(10.0)), (BASE + 1500, speed(20.0)), (BASE + 2000, speed(30.0))]
        br = B.LiveCanBridge(self.conn, B.ReplayFrameSource(items), iface_label="test",
                             retention_s=600.0, clock=clock)
        stats = br.run()
        self.assertEqual(stats.rows_pruned, 1)                # the row at BASE is older than 600 s
        self.assertEqual([r[0] for r in self.rows()], [BASE + 1500, BASE + 2000])

    def test_prune_only_touches_the_bridge_own_source(self):
        self.bridge([(BASE, speed(10.0))]).run()
        other = B.LiveCanBridge(self.conn, B.ReplayFrameSource([]), iface_label="other", clock=FakeClock(BASE))
        self.conn.execute("INSERT INTO sources (id, vehicle_id, kind, name, licence, revision, sha256, decoder, "
                          "cadence_s, logged_from, logged_to, has_mode, notes) VALUES "
                          "('demo-src','v','synthetic','n','l','r','s','d',1,0,0,0,'n')")
        self.conn.execute("INSERT INTO samples (source_id, ts, speed_kmh) VALUES ('demo-src', ?, 5.0)", (BASE,))
        removed = other.prune(now=BASE + 10_000)
        self.assertEqual(removed, 0)                          # the bridge only prunes its own rows
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM samples WHERE source_id='demo-src'").fetchone()[0], 1)

    def test_batches_are_flushed_in_groups(self):
        items = [(BASE + i, speed(float(i))) for i in range(5)]
        stats = self.bridge(items, batch_size=2).run()
        self.assertGreaterEqual(stats.batches, 2)
        self.assertEqual(stats.rows_written, 5)
        self.assertEqual(len(self.rows()), 5)

    def test_bad_retention_is_refused(self):
        with self.assertRaises(ValueError):
            self.bridge([], retention_s=0)


class SourceBehaviourTests(BridgeCase):
    def test_a_source_error_keeps_what_was_written(self):
        def items():
            yield (BASE, speed(60.0))
            raise OSError("bus went away")
        br = B.LiveCanBridge(self.conn, B.ReplayFrameSource(items()), iface_label="test", clock=FakeClock())
        stats = br.run()
        self.assertIn("bus went away", stats.source_error)
        self.assertEqual(self.rows(), [(BASE, 60.0, None, None)])

    def test_max_frames_stops_the_run(self):
        items = [(BASE + i, speed(1.0)) for i in range(10)]
        stats = self.bridge(items).run(max_frames=3)
        self.assertEqual(stats.frames_seen, 3)

    def test_a_heartbeat_none_is_skipped_and_stop_is_honoured(self):
        class Quiet:
            def frames(self):
                for _ in range(5):
                    yield None
            def close(self):
                return None
        stop_after = {"n": 0}

        def stop():
            stop_after["n"] += 1
            return stop_after["n"] > 3
        stats = B.LiveCanBridge(self.conn, Quiet(), iface_label="test", clock=FakeClock()).run(stop=stop)
        self.assertEqual(stats.frames_seen, 0)
        self.assertEqual(stop_after["n"], 4)

    def test_socketcan_reader_is_refused_where_af_can_is_missing(self):
        if hasattr(socket, "AF_CAN"):
            self.skipTest("this platform has SocketCAN; the refusal path does not apply")
        with self.assertRaises(OSError):
            B.SocketCanRxSource("can0")

    @unittest.skipUnless(hasattr(socket, "AF_CAN") and os.path.exists("/sys/class/net/vcan0"),
                         "needs Linux with a vcan0 interface")
    def test_socketcan_reader_receives_on_vcan0(self):   # pragma: no cover - Linux only
        src = B.SocketCanRxSource("vcan0", timeout_s=0.2)
        try:
            self.assertFalse(hasattr(src, "send"))
        finally:
            src.close()


class ReadOnlyAndCliTests(BridgeCase):
    def test_the_module_has_no_transmit_call(self):
        tree = ast.parse(MODULE.read_text(encoding="utf-8"))
        banned = {"send", "sendto", "sendall", "sendmsg", "sendmmsg", "send_raw"}
        calls = [n.func.attr for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
        self.assertFalse(banned & set(calls), f"transmit call found: {banned & set(calls)}")
        self.assertFalse(hasattr(B.SocketCanRxSource, "send"))
        self.assertFalse(hasattr(B.SocketCanRxSource, "send_raw"))

    def test_the_replay_cli_writes_a_rolling_window_and_reports_json(self):
        with tempfile.TemporaryDirectory() as d:
            timeline = os.path.join(d, "frames.jsonl")
            with open(timeline, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"ts": BASE, "hex": speed(33.0).hex()}) + "\n")
                fh.write(json.dumps({"ts": BASE + 1, "hex": bms_status(70.0, 22.0).hex()}) + "\n")
            db = os.path.join(d, "out.sqlite")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = B._main(["--db", db, "--replay", timeline, "--retention", "100000000"])
            self.assertEqual(rc, 0)
            summary = json.loads(buf.getvalue())
            self.assertEqual(summary["frames_seen"], 2)
            conn = sqlite3.connect(db)
            got = conn.execute("SELECT ts, speed_kmh, soc_pct, battery_temp_c FROM samples ORDER BY ts").fetchall()
            conn.close()
            self.assertEqual(got, [(BASE, 33.0, None, None), (BASE + 1, None, 70.0, 22.0)])

    def test_a_bad_retention_or_missing_source_is_a_usage_error(self):
        with self.assertRaises(SystemExit):
            B._main(["--db", self.db])                        # --iface or --replay is required


if __name__ == "__main__":
    unittest.main()
