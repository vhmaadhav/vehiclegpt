"""Store: schema, provenance, read-only access, budgets, and the synthetic fleet itself."""
from __future__ import annotations

import csv
import os
import sqlite3
import unittest

from demo import catalogue as cat
from demo import store
from demo.tests import helpers

ROOT = helpers.ROOT


class StoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()

    @classmethod
    def tearDownClass(cls):
        helpers.cleanup()

    def conn(self):
        return sqlite3.connect(self.db)

    def test_writer_pragmas_and_wal(self):
        c = self.conn()
        self.assertEqual(c.execute("PRAGMA journal_mode").fetchone()[0], "wal")
        c.execute("PRAGMA synchronous=FULL")
        self.assertEqual(c.execute("PRAGMA synchronous").fetchone()[0], 2)  # 2 == FULL
        c.close()

    def test_tables_exist(self):
        c = self.conn()
        names = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for t in ("samples", "rollups_1min", "events", "sources", "signals",
                  "signal_availability", "event_types", "event_availability"):
            self.assertIn(t, names)
        c.close()

    def test_synthetic_rows_match_bench_store_when_present(self):
        bench_db = os.path.join(ROOT, "data", "vehicle.sqlite")
        if not os.path.exists(bench_db):
            self.skipTest("bench store not present")
        b = sqlite3.connect(bench_db)
        bench = b.execute("SELECT ts, mode, speed_kmh, soc_pct, battery_temp_c, energy_kwh_100km, "
                          "range_km FROM samples ORDER BY ts").fetchall()
        b.close()
        c = self.conn()
        ours = c.execute("SELECT ts, mode, speed_kmh, soc_pct, battery_temp_c, energy_kwh_100km, "
                         "range_km FROM samples WHERE source_id='synthetic-v1' ORDER BY ts").fetchall()
        c.close()
        self.assertEqual(len(bench), len(ours))
        for (bt, *bv), (ot, *ov) in zip(bench, ours):
            self.assertEqual(ot, cat.BASE_TS + bt * 60)
            self.assertEqual(bv, ov)

    def test_mach_e_provenance_is_recorded(self):
        c = self.conn()
        rows = c.execute("SELECT id, kind, licence, revision, sha256, decoder, has_mode "
                         "FROM sources WHERE id LIKE 'mache-%' ORDER BY id").fetchall()
        self.assertEqual([r[0] for r in rows], ["mache-A", "mache-B"])
        for r in rows:
            self.assertEqual(r[1], "recorded")
            self.assertIn("MIT", r[2])
            self.assertIn("edb6480d0e0b5775fde7150c01bcdd5b78d0ad32", r[3])
            self.assertEqual(len(r[4]), 64)
            self.assertIn("opendbc 79ddcc7", r[5])
            self.assertEqual(r[6], 0)
        self.assertEqual(rows[0][4], "7c67e94a0cd06e7efe0b3921dc23fde5ea26944531ffa10c35d60a2286502623")
        self.assertEqual(rows[1][4], "3a87b17dd0c8947fa29f737fc023bce0ee4adda35c520a5999771ff9d06f8d9f")
        c.close()

    def test_mach_e_samples_match_csv_directly(self):
        """Independent check: SOC mean from the raw 1 s CSV equals the stored samples."""
        path = os.path.join(store.DEFAULT_MACH_E, "A_1s.csv")
        if not os.path.exists(path):
            self.skipTest("Mach-E CSV not present")
        with open(path, newline="") as fh:
            vals = [float(r["Battery_Traction_4_FD1.BattTracSoc2_Pc_Actl"])
                    for r in csv.DictReader(fh)
                    if r["Battery_Traction_4_FD1.BattTracSoc2_Pc_Actl"].strip()]
        c = self.conn()
        (mean, n) = c.execute("SELECT AVG(soc_pct), COUNT(soc_pct) FROM samples "
                              "WHERE source_id='mache-A'").fetchone()
        c.close()
        self.assertEqual(n, len(vals))
        self.assertAlmostEqual(mean, sum(vals) / len(vals), places=9)

    def test_cruise_transitions_written_as_events(self):
        c = self.conn()
        rows = c.execute("SELECT source_id, detail FROM events WHERE type='CRUISE_STATE_CHANGE' "
                         "ORDER BY ts").fetchall()
        c.close()
        self.assertEqual(rows, [("mache-A", "Active -> Active_Que_Assist"),
                                ("mache-B", "Off -> Active")])

    def test_reader_is_read_only(self):
        r = store.Reader(self.db)
        with self.assertRaises(sqlite3.OperationalError):
            r.conn.execute("DELETE FROM samples")
        with self.assertRaises(sqlite3.OperationalError):
            r.conn.execute("CREATE TABLE evil(x)")
        r.close()

    def test_row_budget_is_enforced(self):
        r = store.Reader(self.db, max_rows=5)
        with self.assertRaises(store.BudgetError):
            r.fetchall("SELECT * FROM rollups_1min")
        r.close()

    def test_time_budget_is_enforced(self):
        r = store.Reader(self.db, max_ms=20)
        slow = ("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) "
                "SELECT COUNT(*) FROM c")
        with self.assertRaises(store.BudgetError):
            r.fetchall(slow)
        r.close()

    def test_every_signal_has_availability_for_every_source(self):
        c = self.conn()
        n_src = c.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
        n_sig = c.execute("SELECT COUNT(*) FROM signals").fetchone()[0]
        n_av = c.execute("SELECT COUNT(*) FROM signal_availability").fetchone()[0]
        c.close()
        self.assertEqual(n_av, n_src * n_sig)


if __name__ == "__main__":
    unittest.main()
