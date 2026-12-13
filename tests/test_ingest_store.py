"""Store write path: migration of an existing store, routing of signals and events, source tags."""
from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest

from demo import store as demo_store
from demo.catalogue import BASE_TS
from ingest import router
from ingest.base import PROTOCOLS, Normalised


class StoreWritePathTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, "store.sqlite")
        conn = sqlite3.connect(self.path)
        conn.executescript(demo_store.SCHEMA)
        # a legacy event row written before the migration
        conn.execute("INSERT INTO sources (id, vehicle_id, kind, name, licence, revision, sha256, decoder, "
                     "cadence_s, logged_from, logged_to, has_mode, notes) VALUES "
                     "('legacy-src','V','synthetic','n','l','r','h','d',60,0,1,1,'x')")
        conn.execute("INSERT INTO events (ts, type, source_id, detail) VALUES (?,?,?,?)",
                     (BASE_TS, "ADAS_DISENGAGE", "legacy-src", "old row"))
        conn.commit()
        conn.close()
        self.conn = sqlite3.connect(self.path)
        self.conn.execute("PRAGMA foreign_keys=ON")

    def tearDown(self):
        self.conn.close()
        self._tmp.cleanup()

    def test_migration_adds_column_with_legacy_default_and_is_idempotent(self):
        router.ensure_schema(self.conn)
        router.ensure_schema(self.conn)
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(events)")}
        self.assertIn("source_protocol", cols)
        tag = self.conn.execute("SELECT source_protocol FROM events WHERE detail='old row'").fetchone()[0]
        self.assertEqual(tag, "legacy")

    def test_signals_and_events_are_routed(self):
        router.ensure_schema(self.conn)
        router.register_sources(self.conn, ["can_fd", "uds"])
        recs = [
            Normalised(BASE_TS + 1.5, "can_fd", "Vehicle.Speed", 88.5, "km/h", "0x310/vehicle_speed"),
            Normalised(BASE_TS + 2.0, "uds", "DTC_CONFIRMED", "P0113", "", "status=0x08 confirmedDTC"),
            Normalised(BASE_TS + 2.0, "uds", "Vehicle.Powertrain.TractionBattery.Temperature", 31.0, "degC", "P0113"),
        ]
        stats = router.write(self.conn, recs)
        self.assertEqual((stats.signals, stats.events, stats.skipped_non_numeric), (2, 1, 0))
        row = self.conn.execute("SELECT source_id, ts, vss_path, value, source_protocol FROM ingest_signals "
                                "WHERE vss_path='Vehicle.Speed'").fetchone()
        self.assertEqual(row, ("ingest-can_fd", BASE_TS + 1.5, "Vehicle.Speed", 88.5, "can_fd"))
        ev = self.conn.execute("SELECT ts, type, source_id, detail, source_protocol FROM events "
                               "WHERE type='DTC_CONFIRMED'").fetchone()
        self.assertEqual(ev[0], BASE_TS + 2)
        self.assertEqual(ev[2], "ingest-uds")
        self.assertEqual(ev[4], "uds")
        self.assertIn('"value": "P0113"', ev[3])

    def test_non_numeric_signal_is_skipped_and_counted(self):
        router.ensure_schema(self.conn)
        router.register_sources(self.conn, ["vhal"])
        stats = router.write(self.conn, [Normalised(BASE_TS, "vhal", "Vehicle.Speed", "fast", "km/h")])
        self.assertEqual(stats.skipped_non_numeric, 1)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM ingest_signals").fetchone()[0], 0)

    def test_ingest_source_rows_and_event_types_registered(self):
        router.ensure_schema(self.conn)
        router.register_sources(self.conn, PROTOCOLS)
        n = self.conn.execute("SELECT COUNT(*) FROM sources WHERE id LIKE 'ingest-%'").fetchone()[0]
        self.assertEqual(n, 7)
        types = {r[0] for r in self.conn.execute("SELECT event_id FROM event_types")}
        self.assertTrue({"DTC_CONFIRMED", "SOMEIP_SERVICE_DOWN", "CAMERA_TRIGGER"} <= types)

    def test_existing_reader_still_reads_events(self):
        router.ensure_schema(self.conn)
        router.register_sources(self.conn, ["adas"])
        router.write(self.conn, [Normalised(BASE_TS + 3, "adas", "ADAS_DISENGAGE", "driver_brake", "",
                                            "speed_kmh=62.5")])
        self.conn.commit()
        self.conn.close()
        reader = demo_store.Reader(self.path)
        rows = reader.fetchall("SELECT type, source_protocol FROM events ORDER BY ts")
        reader.close()
        self.assertIn(("ADAS_DISENGAGE", "adas"), rows)
        self.conn = sqlite3.connect(self.path)

    def test_missing_base_schema_is_refused(self):
        empty = sqlite3.connect(os.path.join(self._tmp.name, "empty.sqlite"))
        with self.assertRaises(RuntimeError):
            router.ensure_schema(empty)
        empty.close()


if __name__ == "__main__":
    unittest.main()
