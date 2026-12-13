"""Unit tests for Phase B (B1 quality flags + QNX 8.0 5-col, B3 range attribution + PELT/CUSUM, B6 F4/F5/F6)."""
from __future__ import annotations

import os
import tempfile
import unittest

from demo import changepoint as cp
from demo import range_attribution as ra
from demo import service_features as sf
from demo import store as store_mod
from ingest import qnx, quality_flags as qf


class PhaseBTests(unittest.TestCase):
    def test_b1_quality_flags_and_qnx8_5col(self) -> None:
        clean = [{"ts": 100.0 + i, "value": 25.0 + (i % 5) * 0.2, "ref_ts": 100.0 + i} for i in range(40)]
        self.assertEqual(qf.check_signal_quality("battery_temp_c", clean), [])
        bad = list(clean)
        bad[5] = {"ts": 105.0, "value": 200.0, "ref_ts": 105.0}
        flags = qf.check_signal_quality("battery_temp_c", bad)
        self.assertTrue(any(f.flag == "range" for f in flags))

        qa = qnx.QnxAdapter()
        evs = qa.decode(b"Oct 12 14:22:05.123  io-sock.1234  3  2  100  link flap on en0\n", ts=1791814925.0)
        self.assertEqual(len(evs), 1)
        self.assertEqual(evs[0].name, "QNX_ERROR")
        self.assertIn("code=100", evs[0].raw_ref)

    def test_b3_range_attribution_and_pelt_cusum(self) -> None:
        trips = [
            {"ambient_temp_c": 20.0 - i * 0.5, "hvac_power_w": i * 100.0, "speed_kmh": 60.0 + (i % 5) * 5.0,
             "soc_pct": 70.0, "energy_kwh_100km": 14.0 + 0.002 * (i * 100.0) + 0.05 * (60.0 + (i % 5) * 5.0)}
            for i in range(30)
        ]
        res = ra.attribute_range_drop(trips[:20], trips[20:], n_boot=200, seed=7)
        self.assertEqual(res["wording_policy"], "associated_with_only")
        self.assertEqual(res["no_hvac_control_delta"], 0.0)
        for fmeta in res["factors"].values():
            self.assertIn("associated with", fmeta["description"])
            self.assertNotIn("caused by", fmeta["description"])

        # PELT catches mean shift at index 30 and emits 0 false alarms on constant+tiny noise
        shift = [10.0] * 30 + [15.0] * 30
        self.assertEqual(cp.pelt_l2(shift, penalty=5.0, min_seg=5), [30])
        self.assertEqual(cp.pelt_l2([10.0] * 60, penalty=5.0, min_seg=5), [])

    def test_b6_f4_f5_f6(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "phase_b_demo.sqlite")
            store_mod.build_store(db_path)
            tl = sf.build_incident_timeline(db_path, "SYN-FLEET-01", 1791295920.0, rca_scored=True)
        self.assertEqual(tl["feature"], "F4_incident_time_machine")
        self.assertTrue(tl["causal_wording_allowed"])

        ff = sf.guided_fault_finding("P0113", {"battery_temp_c": 54.0})
        self.assertFalse(ff["confirms_repair"])
        self.assertGreaterEqual(len(ff["next_checks"]), 2)
        self.assertIn("never confirms a repair", ff["disclaimer"].lower())

        wl = sf.build_dtc_watch_list([
            {"code": "P0113", "ts": 1000.0},
            {"code": "P0113", "ts": 5000.0},
            {"code": "U0100", "ts": 2000.0},
        ])
        self.assertEqual(wl["n_watch_items"], 1)
        self.assertEqual(wl["items"][0]["dtc"], "P0113")
        self.assertIn("watch list", wl["label"].lower())
        self.assertIn("not a failure prediction", wl["label"].lower())


if __name__ == "__main__":
    unittest.main()
