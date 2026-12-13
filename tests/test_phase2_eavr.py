"""Phase 2 EAVR Regression Tests: VSS 6.1/QUDT, Dual-Axis Q-SIG, and PER."""
from __future__ import annotations

import unittest

from demo import vss_adapter
from demo.store import Reader
from demo.tests import helpers
from per import PER_MODES, retrieve_progressive_evidence
from qsig import (
    HIGH_TRUST_FAULT,
    HIGH_TRUST_NORMAL,
    LOW_TRUST_INVESTIGATE,
    LOW_TRUST_SENSOR_FAULT,
    assess_dual_axis,
    infer_operating_state,
)


class VSSAdapterTests(unittest.TestCase):
    def test_valid_ms_to_kmh_conversion_preserves_raw(self):
        pts = [(1000, 10.0), (1010, 20.0)]
        ad = vss_adapter.adapt_series("renumics", "Vhcl.v", pts)
        self.assertEqual(ad.canonical_id, "speed_kmh")
        self.assertEqual(ad.vss_path, "Vehicle.Speed")
        self.assertEqual(ad.qudt_uri, "http://qudt.org/vocab/unit/KiloM-PER-HR")
        self.assertFalse(ad.unit_declaration_mismatch)
        self.assertEqual(ad.raw_points, ((1000, 10.0), (1010, 20.0)))
        self.assertEqual(ad.adapted_points, ((1000, 36.0), (1010, 72.0)))

    def test_kelvin_declared_as_degc_never_silently_normalized(self):
        pts = [(1000, 298.15), (1010, 298.25), (1020, 298.35)]
        ad = vss_adapter.adapt_series("renumics", "PT.BattHV.Temp", pts)
        self.assertTrue(ad.unit_declaration_mismatch)
        self.assertIn("Kelvin", ad.unit_diagnostic or "")
        # Raw values MUST be preserved verbatim (never silently subtracted 273.15!)
        self.assertEqual(ad.adapted_points[0][1], 298.15)


class DualAxisQSIGTests(unittest.TestCase):
    def _base_driving(self, n: int = 30) -> tuple[dict[str, list[tuple[int, float]]], int, int]:
        t0 = 1_700_000_000
        ts = [t0 + i * 60 for i in range(n)]
        series = {
            "speed_kmh": [(t, 50.0 + (i % 5) * 3.0) for i, t in enumerate(ts)],
            "soc_pct": [(t, 80.0 - i * 0.25) for i, t in enumerate(ts)],
            "battery_temp_c": [(t, 28.0 + (i % 4) * 0.3) for i, t in enumerate(ts)],
            "compressor_power_w": [(t, 650.0 + (i % 3) * 40.0) for i, t in enumerate(ts)],
        }
        return series, ts[0], ts[-1]

    def test_normal_driving_is_high_trust_normal(self):
        series, s, e = self._base_driving()
        rep = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], series, s, e)
        self.assertEqual(rep.operating_state.state, "DRIVING")
        self.assertEqual(rep.quad_state, HIGH_TRUST_NORMAL)
        self.assertFalse(rep.should_abstain)
        self.assertGreaterEqual(rep.measurement_trust, 0.80)
        self.assertLess(rep.vehicle_abnormality, 0.30)

    def test_genuine_corroborated_thermal_fault_not_rejected_as_sensor_corruption(self):
        series, s, e = self._base_driving(30)
        ts = [t for t, _ in series["speed_kmh"]]
        # Smooth, genuine thermal excursion from 36 C to 82 C corroborated by high current & cooling draw
        series["battery_temp_c"] = [(t, 36.0 + i * 1.58) for i, t in enumerate(ts)]
        series["pack_current_a"] = [(t, 120.0 + i * 4.0) for i, t in enumerate(ts)]
        series["compressor_power_w"] = [(t, 1800.0 + i * 40.0) for i, t in enumerate(ts)]
        rep = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], series, s, e)
        self.assertEqual(rep.quad_state, HIGH_TRUST_FAULT)
        self.assertFalse(rep.should_abstain)
        self.assertTrue(rep.should_escalate_per)
        self.assertGreaterEqual(rep.measurement_trust, 0.80)
        self.assertGreaterEqual(rep.vehicle_abnormality, 0.80)

    def test_kelvin_unit_mismatch_is_low_trust_sensor_fault(self):
        series, s, e = self._base_driving(20)
        ts = [t for t, _ in series["speed_kmh"]]
        series["battery_temp_c"] = [(t, 298.15) for t in ts]
        rep = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], series, s, e)
        self.assertEqual(rep.quad_state, LOW_TRUST_SENSOR_FAULT)
        self.assertTrue(rep.should_abstain)
        self.assertLess(rep.measurement_trust, 0.50)

    def test_operating_state_prevents_dc_fast_charge_and_parked_false_alarms(self):
        t0 = 1_700_000_000
        ts = [t0 + i * 60 for i in range(30)]
        fast_chg = {
            "speed_kmh": [(t, 0.0) for t in ts],
            "soc_pct": [(t, 20.0 + i * 1.8) for i, t in enumerate(ts)],
            "pack_power_kw": [(t, -85.0) for t in ts],
            "battery_temp_c": [(t, 34.0 + i * 0.75) for i, t in enumerate(ts)],  # 34 -> 55.8 C normal DC warming
        }
        op = infer_operating_state(fast_chg)
        self.assertEqual(op.state, "FAST_CHARGING")
        rep_temp = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], fast_chg, ts[0], ts[-1])
        self.assertEqual(rep_temp.quad_state, HIGH_TRUST_NORMAL)
        self.assertFalse(rep_temp.should_abstain)

        rep_spd = assess_dual_axis("signal_daily_mean", ["speed_kmh"], fast_chg, ts[0], ts[-1])
        self.assertEqual(rep_spd.quad_state, HIGH_TRUST_NORMAL)
        self.assertFalse(rep_spd.should_abstain)


class PERTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()

    @classmethod
    def tearDownClass(cls):
        helpers.cleanup()

    def test_per_cuts_raw_rows_dramatically_without_losing_mean_accuracy(self):
        # Query clean Mach-E 1 Hz speed window (where samples=1Hz, rollups_1min=1/60th rows!)
        reader = Reader(self.db, max_rows=200_000, max_ms=2000)
        try:
            row = reader.fetchall("SELECT logged_from, logged_to FROM sources WHERE vehicle_id='MACH-E-REC' LIMIT 1")[0]
            s_ts = int(row[0])
            e_ts = min(int(row[1]), s_ts + 3600)

            full = retrieve_progressive_evidence(reader, "mach_e", "signal_daily_mean", "speed_kmh", s_ts, e_ts, mode="full_resolution")
            per = retrieve_progressive_evidence(reader, "mach_e", "signal_daily_mean", "speed_kmh", s_ts, e_ts, mode="per_qsig_cel")

            self.assertGreater(full.cost.raw_rows, 0)
            self.assertEqual(per.cost.raw_rows, 0)
            self.assertLess(per.cost.total_rows, full.cost.total_rows * 0.20)
            self.assertIsNotNone(per.evidence_digest)
            # Weighted rollup mean must match raw full-resolution mean tightly!
            self.assertAlmostEqual(per.computed_mean, full.computed_mean, places=1)
        finally:
            reader.close()

    def test_per_escalates_on_corrupted_stage2_evidence(self):
        reader = Reader(self.db, max_rows=200_000, max_ms=2000)
        try:
            row = reader.fetchall("SELECT logged_from, logged_to FROM sources WHERE vehicle_id='EV-DIAG-01' LIMIT 1")[0]
            s_ts = int(row[0])
            e_ts = s_ts + 1800
            corrupt_s2 = {"battery_temp_c": [(s_ts + i * 60, 298.15) for i in range(20)]}
            res = retrieve_progressive_evidence(
                reader, "ev_diag", "signal_daily_mean", "battery_temp_c", s_ts, e_ts,
                mode="per_qsig_cel", series_override_stage2=corrupt_s2,
            )
            self.assertTrue(res.cost.escalated_to_raw)
            self.assertIn("stage3_raw", res.cost.stages_executed)
        finally:
            reader.close()


if __name__ == "__main__":
    unittest.main()
