"""Independent unit tests for the Physics Consistency Engine (Milestone 4 Phase 1)."""
from __future__ import annotations

import unittest

from physics import (
    STATUS_ABNORMAL_VEHICLE_STATE,
    STATUS_CONSISTENT,
    STATUS_INCONSISTENT_MEASUREMENT,
    STATUS_INDETERMINATE,
    evaluate_physics_consistency,
)


def _ts(n: int = 20, dt_s: int = 30, t0: int = 1_760_000_000) -> list[int]:
    return [t0 + i * dt_s for i in range(n)]


class PhysicsConsistencyTests(unittest.TestCase):
    def test_missing_prerequisites_strictly_return_indeterminate(self):
        """Never invent battery capacity, cell count, sign conventions, or multi-probe temps."""
        ts = _ts(20, 30)
        series = {
            "speed_kmh": [(t, 50.0) for t in ts],
            "soc_pct": [(t, 80.0 - i * 0.2) for i, t in enumerate(ts)],
            "battery_temp_c": [(t, 28.0 + i * 0.05) for i, t in enumerate(ts)],
            "pack_voltage_v": [(t, 380.0) for t in ts],
            "pack_current_a": [(t, 30.0) for t in ts],
        }
        rep = evaluate_physics_consistency(series)
        # Missing usable_capacity_kwh & sign convention -> SOC check MUST be INDETERMINATE
        self.assertEqual(rep.by_id("soc_current_integration_consistency").status, STATUS_INDETERMINATE)
        self.assertIn("param:usable_capacity_kwh", rep.by_id("soc_current_integration_consistency").missing_prerequisites)
        self.assertIn("param:current_sign_convention", rep.by_id("soc_current_integration_consistency").missing_prerequisites)
        # Missing pack_power_kw -> P=VI MUST be INDETERMINATE
        self.assertEqual(rep.by_id("electrical_power_consistency").status, STATUS_INDETERMINATE)
        # Missing cell_voltages / series_cell_count -> Pack/cell MUST be INDETERMINATE
        self.assertEqual(rep.by_id("pack_cell_voltage_consistency").status, STATUS_INDETERMINATE)
        # Missing cell_voltage_spread_mv -> Cell imbalance MUST be INDETERMINATE
        self.assertEqual(rep.by_id("cell_voltage_imbalance").status, STATUS_INDETERMINATE)
        # Missing multi-probe cell temps -> Cell temp spread MUST be INDETERMINATE
        self.assertEqual(rep.by_id("cell_temperature_spread").status, STATUS_INDETERMINATE)
        # Missing odometer -> Speed/distance MUST be INDETERMINATE
        self.assertEqual(rep.by_id("speed_distance_kinematic_consistency").status, STATUS_INDETERMINATE)
        # Thermal vs load HAS battery_temp_c + pack_current_a over 570 s -> CONSISTENT
        self.assertEqual(rep.by_id("thermal_load_consistency").status, STATUS_CONSISTENT)
        self.assertEqual(rep.measurement_inconsistency_count, 0)
        self.assertEqual(rep.vehicle_abnormality_count, 0)

    def test_electrical_power_p_equals_vi_consistent_and_inconsistent(self):
        ts = _ts(15, 10)
        good = {
            "pack_voltage_v": [(t, 400.0) for t in ts],
            "pack_current_a": [(t, 50.0) for t in ts],
            "pack_power_kw": [(t, 20.0) for t in ts],
        }
        r_good = evaluate_physics_consistency(
            good, vehicle_params={"current_sign_convention": "discharge_positive", "power_sign_convention": "discharge_positive"},
        )
        self.assertEqual(r_good.by_id("electrical_power_consistency").status, STATUS_CONSISTENT)

        bad = dict(good)
        bad["pack_power_kw"] = [(t, 42.0) for t in ts]  # 42 kW vs V*I = 20 kW -> huge violation!
        r_bad = evaluate_physics_consistency(
            bad, vehicle_params={"current_sign_convention": "discharge_positive", "power_sign_convention": "discharge_positive"},
        )
        self.assertEqual(r_bad.by_id("electrical_power_consistency").status, STATUS_INCONSISTENT_MEASUREMENT)
        self.assertGreater(r_bad.trust_penalty, 0.25)

    def test_soc_current_integration_consistency_with_explicit_params(self):
        # 60 kWh pack, 400 V * 75 A = 30 kW for 1800 s (0.5 h) = 15 kWh -> expected delta SOC = -25%
        ts = _ts(31, 60)
        params = {"usable_capacity_kwh": 60.0, "current_sign_convention": "discharge_positive"}
        good = {
            "pack_voltage_v": [(t, 400.0) for t in ts],
            "pack_current_a": [(t, 75.0) for t in ts],
            "soc_pct": [(t, 80.0 - i * (25.0 / 30.0)) for i, t in enumerate(ts)],
        }
        r_good = evaluate_physics_consistency(good, vehicle_params=params)
        self.assertEqual(r_good.by_id("soc_current_integration_consistency").status, STATUS_CONSISTENT)

        # Stuck SOC during 15 kWh discharge -> INCONSISTENT_MEASUREMENT
        bad = dict(good)
        bad["soc_pct"] = [(t, 80.0) for t in ts]
        r_bad = evaluate_physics_consistency(bad, vehicle_params=params)
        self.assertEqual(r_bad.by_id("soc_current_integration_consistency").status, STATUS_INCONSISTENT_MEASUREMENT)

    def test_pack_vs_cell_voltage_sum_and_cell_imbalance(self):
        ts = _ts(10, 30)
        # 96 cells at 3.80 V = 364.8 V; one cell sagging to 3.45 V -> 350 mV imbalance (genuine fault)
        cells_fault = [(t, [3.80] * 95 + [3.45]) for t in ts]
        pack_v_match = [(t, 95 * 3.80 + 3.45) for t in ts]
        r_fault = evaluate_physics_consistency(
            {"pack_voltage_v": pack_v_match}, cell_voltage_frames=cells_fault,
        )
        self.assertEqual(r_fault.by_id("pack_cell_voltage_consistency").status, STATUS_CONSISTENT)
        self.assertEqual(r_fault.by_id("cell_voltage_imbalance").status, STATUS_ABNORMAL_VEHICLE_STATE)
        self.assertGreater(r_fault.abnormality_evidence_boost, 0.15)
        self.assertEqual(r_fault.trust_penalty, 0.0)

        # Corrupt pack voltage sensor reading 420 V while cells sum to 364.45 V -> INCONSISTENT_MEASUREMENT
        r_corrupt = evaluate_physics_consistency(
            {"pack_voltage_v": [(t, 420.0) for t in ts]}, cell_voltage_frames=cells_fault,
        )
        self.assertEqual(r_corrupt.by_id("pack_cell_voltage_consistency").status, STATUS_INCONSISTENT_MEASUREMENT)
        self.assertGreater(r_corrupt.trust_penalty, 0.25)

    def test_cell_temp_spread_and_thermal_vs_load_and_kelvin_unit_rejection(self):
        ts = _ts(20, 60)
        # Unexpected thermal rise under low load + large multi-probe spread -> ABNORMAL_VEHICLE_STATE
        cell_temps = [(t, [32.0, 33.0, 33.5, 45.5]) for t in ts]
        series = {
            "battery_temp_c": [(t, 34.0 + i * 1.1) for i, t in enumerate(ts)],
            "pack_current_a": [(t, 18.0) for t in ts],
            "speed_kmh": [(t, 45.0) for t in ts],
            "ambient_temp_c": [(t, 21.0) for t in ts],
        }
        r = evaluate_physics_consistency(series, cell_temp_frames=cell_temps)
        self.assertEqual(r.by_id("cell_temperature_spread").status, STATUS_ABNORMAL_VEHICLE_STATE)
        self.assertEqual(r.by_id("thermal_load_consistency").status, STATUS_ABNORMAL_VEHICLE_STATE)

        # Kelvin unit mismatch in degC stream -> INCONSISTENT_MEASUREMENT (never silently converted!)
        kelvin = dict(series)
        kelvin["battery_temp_c"] = [(t, 298.15 + i * 0.1) for i, t in enumerate(ts)]
        rk = evaluate_physics_consistency(kelvin)
        self.assertEqual(rk.by_id("thermal_load_consistency").status, STATUS_INCONSISTENT_MEASUREMENT)
        self.assertFalse(rk.by_id("thermal_load_consistency").applicability_conditions["units_valid"])

    def test_speed_distance_kinematics_multirate_and_corrupted_odometer(self):
        # Speed at 1 s, odometer at 10 s (multi-rate): 72 km/h = 0.02 km/s -> 6.0 km over 300 s
        t0 = 1_760_000_000
        spd = [(t0 + i, 72.0) for i in range(301)]
        odo = [(t0 + i * 10, 1000.0 + i * 0.2) for i in range(31)]
        r_good = evaluate_physics_consistency({"speed_kmh": spd, "odometer_km": odo})
        self.assertEqual(r_good.by_id("speed_distance_kinematic_consistency").status, STATUS_CONSISTENT)

        # Corrupted speed sensor (m/s instead of km/h: 20 instead of 72) -> INCONSISTENT_MEASUREMENT
        spd_ms = [(t0 + i, 20.0) for i in range(301)]
        r_bad = evaluate_physics_consistency({"speed_kmh": spd_ms, "odometer_km": odo})
        self.assertEqual(r_bad.by_id("speed_distance_kinematic_consistency").status, STATUS_INCONSISTENT_MEASUREMENT)

    def test_multiday_parked_cooldown_not_flagged_as_thermistor_teleport(self):
        """A 28 degC cooldown across a 12-hour parked overnight gap is physically normal, not a spike."""
        t0 = 1_760_000_000
        # Day 1 warm end of trip (45 C), then 12 hours later Day 2 morning cold start (17 C)
        temps = [(t0 + i * 60, 44.0 + i * 0.2) for i in range(6)] + [
            (t0 + 43200 + i * 60, 17.0 + i * 0.1) for i in range(6)
        ]
        spds = [(t, 50.0) for t, _ in temps]
        r = evaluate_physics_consistency({"battery_temp_c": temps, "speed_kmh": spds})
        self.assertEqual(r.by_id("thermal_load_consistency").status, STATUS_CONSISTENT)
        self.assertEqual(r.measurement_inconsistency_count, 0)


if __name__ == "__main__":
    unittest.main()
