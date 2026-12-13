"""Independent unit tests for Vehicle-Specific Healthy Baselines (Milestone 4 Phase 2)."""
from __future__ import annotations

import unittest

from physics import VehicleBaselineStore, evaluate_physics_consistency
from qsig.dual_axis import assess_dual_axis


def _drive_series(temp_base: float = 28.0, n: int = 30, dt_s: int = 30, t0: int = 1_760_000_000):
    ts = [t0 + i * dt_s for i in range(n)]
    return {
        "speed_kmh": [(t, 55.0 + (i % 5) * 2.5) for i, t in enumerate(ts)],
        "soc_pct": [(t, 75.0 - i * 0.2) for i, t in enumerate(ts)],
        "battery_temp_c": [(t, temp_base + (i % 3) * 0.4) for i, t in enumerate(ts)],
        "pack_current_a": [(t, 28.0 + (i % 4) * 2.0) for i, t in enumerate(ts)],
        "ambient_temp_c": [(t, 20.0 + (i % 2) * 0.3) for i, t in enumerate(ts)],
        "cell_voltage_spread_mv": [(t, 15.0 + (i % 3) * 2.0) for i, t in enumerate(ts)],
    }, ts[0], ts[-1]


class VehicleBaselineTests(unittest.TestCase):
    def test_trust_gated_update_and_freeze_on_anomaly_or_investigation(self):
        store = VehicleBaselineStore(min_samples=15, trust_floor=0.80)
        healthy, s, e = _drive_series(temp_base=24.0, n=25)
        da_ok = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], healthy, s, e)
        ph_ok = evaluate_physics_consistency(healthy)

        # Missing trust report -> rejected by default
        res_no_gate = store.update("EV-A", healthy)
        self.assertFalse(res_no_gate.accepted)

        # Investigation active -> frozen
        res_inv = store.update("EV-A", healthy, dual_axis=da_ok, physics_report=ph_ok, investigation_active=True)
        self.assertFalse(res_inv.accepted)

        # Valid healthy update -> accepted & revision increments
        res_acc = store.update("EV-A", healthy, dual_axis=da_ok, physics_report=ph_ok, session_id="trip-1")
        self.assertTrue(res_acc.accepted)
        self.assertEqual(res_acc.revision, 1)

        # Kelvin-corrupted telemetry -> frozen! Revision stays 1
        kelvin = dict(healthy)
        kelvin["battery_temp_c"] = [(t, 298.15) for t, _ in healthy["battery_temp_c"]]
        da_bad = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], kelvin, s, e)
        ph_bad = evaluate_physics_consistency(kelvin)
        res_k = store.update("EV-A", kelvin, dual_axis=da_bad, physics_report=ph_bad, session_id="trip-bad")
        self.assertFalse(res_k.accepted)
        self.assertEqual(res_k.revision, 1)

        # Genuine overheating fault -> frozen so fault cannot become "new normal"!
        overheat = dict(healthy)
        overheat["battery_temp_c"] = [(t, 52.0 + i * 0.5) for i, (t, _) in enumerate(healthy["battery_temp_c"])]
        da_flt = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], overheat, s, e)
        ph_flt = evaluate_physics_consistency(overheat)
        res_f = store.update("EV-A", overheat, dual_axis=da_flt, physics_report=ph_flt, session_id="trip-fault")
        self.assertFalse(res_f.accepted)
        self.assertEqual(res_f.revision, 1)

    def test_strict_vehicle_isolation_and_personalized_envelope_shift(self):
        store = VehicleBaselineStore(min_samples=15)
        # EV-Cold normally operates around 14 degC; EV-Warm normally operates around 34 degC
        ev_cold, s1, e1 = _drive_series(temp_base=14.0, n=30)
        ev_warm, s2, e2 = _drive_series(temp_base=34.0, n=30)
        da_c = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], ev_cold, s1, e1)
        da_w = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], ev_warm, s2, e2)
        self.assertTrue(store.update("EV-Cold", ev_cold, dual_axis=da_c).accepted)
        self.assertTrue(store.update("EV-Warm", ev_warm, dual_axis=da_w).accepted)

        # Unseen EV-New MUST return INSUFFICIENT_CALIBRATION (zero cross-vehicle leakage!)
        ev_new, _, _ = _drive_series(temp_base=25.0, n=20)
        a_new = store.assess_deviation("EV-New", "battery_temp_c", ev_new)
        self.assertEqual(a_new.status, "INSUFFICIENT_CALIBRATION")
        store.assert_no_cross_vehicle_leakage(["EV-Cold", "EV-Warm"], ["EV-New"])

        # Same 35 degC reading is NORMAL for EV-Warm, but ELEVATED_DEVIATION for EV-Cold!
        probe_35, _, _ = _drive_series(temp_base=35.0, n=20)
        a_warm = store.assess_deviation("EV-Warm", "battery_temp_c", probe_35)
        a_cold = store.assess_deviation("EV-Cold", "battery_temp_c", probe_35)
        self.assertEqual(a_warm.status, "NORMAL")
        self.assertEqual(a_cold.status, "ELEVATED_DEVIATION")
        self.assertGreater(a_cold.abnormality_score, a_warm.abnormality_score)


if __name__ == "__main__":
    unittest.main()
