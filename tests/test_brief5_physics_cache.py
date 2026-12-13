"""The precomputed physics totals equal the sample scan (explain_change), on the brief5 store and the
synthetic demo fleet, for day-aligned windows."""
from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import brief5_fixture as FX  # noqa: E402
from demo import analytics as A  # noqa: E402
from demo import physics_cache as PC  # noqa: E402
from demo import tools as T  # noqa: E402
from demo.store import Reader  # noqa: E402

DAY = 86400


def _compare(testcase, db, source, windows, base):
    conn = sqlite3.connect(db)
    reader = Reader(db, max_rows=10**7, max_ms=120000)
    try:
        testcase.assertTrue(PC.ready(conn, source))
        for d0, d1 in windows:
            lo, hi = base + d0 * DAY, base + d1 * DAY
            series = T._physics_series(reader, (source,), lo, hi)
            slow = A.energy_components_for_period(series, lo, hi)
            fast = PC.period_energy(conn, source, lo, hi)
            with testcase.subTest(window=(d0, d1)):
                for key in ("components_kwh", "per100_kwh"):
                    for name in slow[key]:
                        testcase.assertAlmostEqual(slow[key][name], fast[key][name], places=9)
                for key in ("modelled_kwh", "measured_kwh", "distance_km"):
                    testcase.assertAlmostEqual(slow[key], fast[key], places=9)
                testcase.assertEqual(A.hw_share(series, lo, hi), PC.highway_share(conn, source, lo, hi))
    finally:
        reader.close()
        conn.close()


class PhysicsCacheTests(unittest.TestCase):
    def test_brief5_store_matches_the_scan(self):
        info = FX.replay_db()
        base = 1790812800
        _compare(self, info["db"], info["source_id"],
                 [(0, 21), (6, 13), (13, 21), (19, 20), (20, 21), (9, 10)], base)
        FX.cleanup()

    def test_synthetic_fleet_matches_the_scan(self):
        from demo.tests import helpers
        db = helpers.demo_db()
        conn = sqlite3.connect(db)
        try:
            has_table = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='physics_signals'").fetchone()
            srcs = [r[0] for r in conn.execute("SELECT DISTINCT source_id FROM physics_signals")] if has_table else []
        finally:
            conn.close()
        if not srcs:
            self.skipTest("the demo store has no physics signals")
        src = srcs[0]
        conn = sqlite3.connect(db)
        try:
            PC.build(conn, src)
        finally:
            conn.close()
        conn = sqlite3.connect(db)
        try:
            lo_ts = conn.execute("SELECT MIN(ts) FROM physics_signals WHERE source_id=?", (src,)).fetchone()[0]
        finally:
            conn.close()
        base = int(lo_ts // DAY) * DAY
        _compare(self, db, src, [(0, 5), (3, 8)], base)

    def test_window_without_driving_samples_raises_like_the_scan(self):
        info = FX.replay_db()
        conn = sqlite3.connect(info["db"])
        try:
            with self.assertRaises(ValueError):
                PC.period_energy(conn, info["source_id"], 1790812800 + 19 * DAY, 1790812800 + 19 * DAY)
        finally:
            conn.close()
            FX.cleanup()


if __name__ == "__main__":
    unittest.main()
