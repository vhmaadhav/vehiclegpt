"""Unit tests for Phase A5 (Min/Max+LTTB downsampling and tiered SQLite WAL rollups)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from demo.downsample import minmax_lttb
from privacy import tiered_rollups as tr


class AnalyticsA5Tests(unittest.TestCase):
    def test_minmax_lttb_preserves_injected_spikes(self) -> None:
        pts = [(float(i), 25.0 + (i % 5) * 0.1) for i in range(10000)]
        spike_indices = [500, 2345, 5000, 7777, 9123]
        for idx in spike_indices:
            pts[idx] = (float(idx), 72.5)
        out = minmax_lttb(pts, target_points=500)
        self.assertLessEqual(len(out), 500)
        ys = [y for _, y in out]
        self.assertEqual(sum(1 for y in ys if y >= 72.0), len(spike_indices))

    def test_tiered_rollups_retention_and_query(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "test.sqlite"
            conn = tr.init_tiered_db(db)
            now_ts = 1793000000.0
            with conn:
                # 10 days ago (should be rolled up and pruned from samples)
                old_ts = now_ts - 10 * 86400.0
                conn.execute("INSERT INTO samples VALUES (?,?,?,?)", ("V1", old_ts, "battery_temp_c", 58.0))
                # 1 day ago (should stay in samples AND be rolled up)
                new_ts = now_ts - 86400.0
                conn.execute("INSERT INTO samples VALUES (?,?,?,?)", ("V1", new_ts, "battery_temp_c", 31.0))
            stats = tr.apply_tiered_retention(conn, now_ts, raw_days=7, rollup_days=56)
            self.assertEqual(stats["raw_pruned"], 1)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0], 1)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM rollups_1min").fetchone()[0], 2)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM rollups_1hr").fetchone()[0], 2)

            res = tr.query_chart_series(conn, "V1", "battery_temp_c", now_ts - 14 * 86400.0, now_ts)
            self.assertEqual(res["tier"], "rollups_1hr")
            self.assertTrue(any(v >= 58.0 for _, v in res["points"]))
            conn.close()


if __name__ == "__main__":
    unittest.main()
