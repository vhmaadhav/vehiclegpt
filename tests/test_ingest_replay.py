"""Replay pipeline: all seven protocols through encode -> transport -> decode -> store.

Transports tested: in-process (always), loopback UDP (always; uses 127.0.0.1 only), and vcan
(skipped unless vcan0 already exists; this test never runs sudo or modprobe).
"""
from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import unittest

from demo.catalogue import BASE_TS
from ingest import replay, router
from ingest.base import PROTOCOLS
from ingest.socketcan import vcan_available


def _store(tmpdir: str) -> sqlite3.Connection:
    path = os.path.join(tmpdir, "replay.sqlite")
    replay.create_empty_store(path)
    conn = sqlite3.connect(path)
    router.ensure_schema(conn)
    router.register_sources(conn, PROTOCOLS)
    return conn


class SampleTimelineTests(unittest.TestCase):
    def test_sample_covers_all_seven_protocols_and_schema(self):
        recs = replay.build_sample_timeline(30.0)
        self.assertEqual({r["protocol"] for r in recs}, set(PROTOCOLS))
        for r in recs:
            self.assertEqual(set(r), {"ts", "protocol", "payload"})
        self.assertEqual([r["ts"] for r in recs], sorted(r["ts"] for r in recs))

    def test_timeline_file_roundtrip_and_validation(self):
        recs = replay.build_sample_timeline(5.0)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.jsonl")
            with open(path, "w", encoding="utf-8") as fh:
                for r in recs:
                    fh.write(json.dumps(r) + "\n")
            self.assertEqual(len(replay.read_timeline(path)), len(recs))
            bad = os.path.join(d, "bad.jsonl")
            with open(bad, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"ts": 1.0, "protocol": "uds"}) + "\n")
            with self.assertRaises(ValueError):
                replay.read_timeline(bad)
            with open(bad, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"ts": 1.0, "protocol": "bluetooth", "payload": {}}) + "\n")
            with self.assertRaises(ValueError):
                replay.read_timeline(bad)


class InProcessReplayTests(unittest.TestCase):
    def test_full_sample_through_store(self):
        recs = replay.build_sample_timeline(30.0)
        with tempfile.TemporaryDirectory() as d:
            conn = _store(d)
            pipe = replay.Pipeline(replay.InProcessLink(), replay.make_adapters(), conn=conn)
            report = replay.run_replay(recs, pipe, speed=None)
            conn.close()
            self.assertEqual(report["dropped_total"], 0)
            self.assertEqual(report["unrouted"], 0)
            for proto in PROTOCOLS:
                self.assertEqual(report["per_protocol"][proto]["decode_errors"], 0, proto)
            self.assertEqual(report["per_protocol"]["can_fd"]["sent"], 900)
            self.assertEqual(report["per_protocol"]["someip"]["normalised"], 57)
            self.assertEqual(report["per_protocol"]["vhal"]["normalised"], 183)
            conn = sqlite3.connect(os.path.join(d, "replay.sqlite"))
            sig = conn.execute("SELECT COUNT(DISTINCT vss_path) FROM ingest_signals").fetchone()[0]
            srcs = conn.execute("SELECT DISTINCT source_protocol FROM events").fetchall()
            conn.close()
            self.assertGreaterEqual(sig, 4)
            self.assertIn(("uds",), srcs)
            self.assertIn(("camera",), srcs)

    def test_someip_service_down_is_stored_as_event(self):
        recs = replay.build_sample_timeline(30.0)
        with tempfile.TemporaryDirectory() as d:
            conn = _store(d)
            pipe = replay.Pipeline(replay.InProcessLink(), replay.make_adapters(), conn=conn)
            replay.run_replay(recs, pipe, speed=None)
            conn.close()
            conn = sqlite3.connect(os.path.join(d, "replay.sqlite"))
            types = [r[0] for r in conn.execute("SELECT type FROM events WHERE source_protocol='someip' ORDER BY ts")]
            conn.close()
            self.assertEqual(types.count("SOMEIP_SERVICE_DOWN"), 1)
            self.assertEqual(types.count("SOMEIP_SERVICE_UP"), 2)

    def test_loop_repeats_timeline_with_increasing_time(self):
        recs = replay.build_sample_timeline(3.0)
        # loop=True needs a duration (or a temperature stop) to end; without one it runs forever
        pipe = replay.Pipeline(replay.InProcessLink(), replay.make_adapters())
        report = replay.run_replay(recs, pipe, speed=None, loop=True, duration_s=0.3)
        self.assertGreaterEqual(report["loops"], 2)
        self.assertEqual(report["stop"], "duration reached")
        self.assertGreater(report["per_protocol"]["can_fd"]["sent"], 0)


class UdpReplayTests(unittest.TestCase):
    def test_loopback_udp_delivers_every_unit(self):
        recs = replay.build_sample_timeline(10.0)
        with tempfile.TemporaryDirectory() as d:
            conn = _store(d)
            link = replay.CombinedLink("udp")
            self.assertEqual(link.transport, "udp-loopback")
            pipe = replay.Pipeline(link, replay.make_adapters(), conn=conn, batch_size=200)
            report = replay.run_replay(recs, pipe, speed=None)
            link.close()
            conn.close()
            self.assertEqual(report["dropped_total"], 0, report["per_protocol"])
            self.assertEqual(report["unrouted"], 0)
            self.assertGreater(report["per_protocol"]["someip"]["received"], 0)

    def test_udp_matches_in_process_counts(self):
        recs = replay.build_sample_timeline(8.0)
        a = replay.Pipeline(replay.InProcessLink(), replay.make_adapters())
        ra = replay.run_replay(recs, a, speed=None)
        link = replay.CombinedLink("udp")
        b = replay.Pipeline(link, replay.make_adapters())
        rb = replay.run_replay(recs, b, speed=None)
        link.close()
        for proto in ra["per_protocol"]:
            self.assertEqual(ra["per_protocol"][proto]["normalised"], rb["per_protocol"][proto]["normalised"], proto)


@unittest.skipUnless(vcan_available("vcan0"), "vcan0 is not present; not created here (no sudo)")
class VcanReplayTests(unittest.TestCase):
    def test_vcan_roundtrip_can_frames(self):
        recs = [r for r in replay.build_sample_timeline(3.0) if r["protocol"] in ("can_fd", "uds")]
        link = replay.CombinedLink("vcan")
        pipe = replay.Pipeline(link, replay.make_adapters())
        report = replay.run_replay(recs, pipe, speed=None)
        link.close()
        self.assertEqual(report["dropped_total"], 0)


if __name__ == "__main__":
    unittest.main()
