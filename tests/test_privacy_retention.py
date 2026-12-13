"""Retention (raw driver data purged after N days, aggregates kept), forget CLI, and the policy table."""
from __future__ import annotations

import contextlib
import io
import os
import sqlite3
import tempfile
import unittest

from demo import catalogue as cat
from demo import store as demo_store
from ingest import camera, router
from privacy import forget, policy, retention

DAY = 86400


class RetentionAndForgetTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, "store.sqlite")
        conn = sqlite3.connect(self.path)
        conn.executescript(demo_store.SCHEMA)
        router.ensure_schema(conn)
        router.register_sources(conn, ["can_fd"])
        sid = "ingest-can_fd"
        for d in range(10):                                  # one sample per day for 10 days
            ts = cat.BASE_TS + d * DAY
            conn.execute("INSERT INTO samples (source_id, ts, speed_kmh) VALUES (?,?,?)", (sid, ts, 40.0))
            conn.execute("INSERT INTO ingest_signals (source_id, ts, vss_path, value, unit, source_protocol, raw_ref) "
                         "VALUES (?,?,?,?,?,?,?)", (sid, ts + 0.5, "Vehicle.Speed", 40.0, "km/h", "can_fd", "x"))
            conn.execute("INSERT INTO rollups_1min (source_id, minute_ts, signal_id, mean, n, min, max) "
                         "VALUES (?,?,?,?,?,?,?)", (sid, ts, "speed_kmh", 40.0, 60, 39.0, 41.0))
        conn.execute("INSERT INTO events (ts, type, source_id, detail, source_protocol) VALUES (?,?,?,?,?)",
                     (cat.BASE_TS, "AEB_ACTIVATION", sid, "{}", "adas"))
        conn.commit()
        conn.close()

    def tearDown(self):
        self._tmp.cleanup()

    def _count(self, table):
        c = sqlite3.connect(self.path)
        try:
            return c.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        finally:
            c.close()

    def test_purge_removes_raw_older_than_n_days_and_keeps_aggregates(self):
        conn = sqlite3.connect(self.path)
        now = cat.BASE_TS + 10 * DAY
        removed = retention.purge_expired(conn, now, raw_days=7)
        conn.close()
        # samples at day 0..2 are older than 7 days before day 10 (cutoff = day 3)
        self.assertEqual(removed["samples"], 3)
        self.assertEqual(removed["ingest_signals"], 3)
        self.assertEqual(self._count("samples"), 7)
        self.assertEqual(self._count("rollups_1min"), 10)
        self.assertEqual(self._count("events"), 1)

    def test_forget_trips_dry_run_changes_nothing(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(forget.main(["--db", self.path, "--trips"]), 0)
        self.assertIn("would delete", buf.getvalue())
        self.assertEqual(self._count("samples"), 10)

    def test_forget_trips_keeps_events_and_aggregates(self):
        with contextlib.redirect_stdout(io.StringIO()):
            forget.main(["--db", self.path, "--trips", "--yes"])
        self.assertEqual(self._count("samples"), 0)
        self.assertEqual(self._count("ingest_signals"), 0)
        self.assertEqual(self._count("events"), 1)
        self.assertEqual(self._count("rollups_1min"), 10)
        self.assertGreater(self._count("sources"), 0)            # catalogue/metadata stay

    def test_forget_all_clears_events_and_rollups_but_keeps_schema(self):
        with contextlib.redirect_stdout(io.StringIO()):
            forget.main(["--db", self.path, "--all", "--yes"])
        for t in ("samples", "events", "rollups_1min", "trips"):
            self.assertEqual(self._count(t), 0)
        self.assertEqual(self._count("sources") > 0 and self._count("signals") >= 0, True)  # schema tables stay

    def test_scope_flag_is_required(self):
        with self.assertRaises(SystemExit):
            with contextlib.redirect_stderr(io.StringIO()):
                forget.main(["--db", self.path])


class PolicyTests(unittest.TestCase):
    def test_policy_table_covers_the_four_driver_data_classes(self):
        classes = " ".join(row[0] for row in policy.POLICY)
        for name in ("location", "voice", "camera", "driver behaviour"):
            self.assertIn(name, classes)

    def test_no_location_signal_in_catalogue_or_adapters(self):
        names = [s.vss_path for s in cat.SIGNALS]
        bad = [n for n in names if any(w in n.lower() for w in ("latitude", "longitude", "location", "gps"))]
        self.assertEqual(bad, [])

    def test_camera_rejects_image_payloads(self):
        from ingest.base import IngestError
        adapter = camera.CameraAdapter()
        with self.assertRaises(IngestError):
            adapter.encode({"ts": 1.0, "protocol": "camera",
                            "payload": {"camera_id": "f", "trigger": "AEB_ACTIVATION",
                                        "frame_sha256": "0" * 64, "image": "AAAA"}})


if __name__ == "__main__":
    unittest.main()
