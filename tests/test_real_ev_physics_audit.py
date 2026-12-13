"""Regression & reproducibility tests for the Multi-Vehicle Real-EV Physics Invariant Cross-Audit."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from bench.eval_real_ev_physics_audit import (
    INVARIANT_IDS,
    SCHEMA_VERSION,
    resolve_datasets_dir,
    run_audit,
)
from physics import (
    STATUS_ABNORMAL_VEHICLE_STATE,
    STATUS_CONSISTENT,
    STATUS_INCONSISTENT_MEASUREMENT,
    STATUS_INDETERMINATE,
    evaluate_physics_consistency,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_REPORT_PATH = REPO_ROOT / "results" / "v4_prod" / "real_ev_cross_vehicle_audit.json"


class RealEVPhysicsAuditTests(unittest.TestCase):
    def test_committed_audit_report_schema_provenance_and_metrics(self):
        self.assertTrue(AUDIT_REPORT_PATH.exists(), f"Missing committed report {AUDIT_REPORT_PATH}")
        rep = json.loads(AUDIT_REPORT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(rep["schema"], SCHEMA_VERSION)
        ex = rep["executive_summary"]

        # Verify real-road EV coverage (TUM 7 + Beihang 14 + KU Leuven 2 = 23 real EVs, 41 slices)
        self.assertGreaterEqual(ex["real_road_datasets_audited"], 3)
        self.assertGreaterEqual(ex["real_road_distinct_vehicles"], 21)
        self.assertGreaterEqual(ex["real_road_telemetry_slices"], 21)
        self.assertGreater(ex["real_road_channel_samples"], 10000)

        # Zero measurement errors on healthy real-road slices
        self.assertEqual(
            ex["real_road_healthy_zero_measurement_error_count"],
            ex["real_road_healthy_slices"],
        )
        self.assertEqual(ex["real_road_healthy_zero_measurement_error_rate"], 1.0)
        self.assertEqual(len(ex["real_road_healthy_zero_measurement_error_wilson95"]), 2)

        # Beihang real field faults: 4/4 precision & recall with Wilson CIs
        self.assertEqual(ex["beihang_real_fault_precision"], 1.0)
        self.assertEqual(ex["beihang_real_fault_recall"], 1.0)
        self.assertEqual(len(ex["beihang_real_fault_precision_wilson95"]), 2)
        self.assertEqual(len(ex["beihang_real_fault_recall_wilson95"]), 2)

        # Renumics multi-OEM: 100% raw undeclared-Kelvin caught, 0% post-harmonization false alarms
        self.assertEqual(ex["renumics_raw_undeclared_kelvin_catch_rate"], 1.0)
        self.assertEqual(ex["renumics_harmonized_false_alarm_rate"], 0.0)

        # Per-dataset provenance, licences & honest limits
        ds = rep["datasets"]
        for key in ("tum_7ev_uds", "beihang_515ev_real_faults", "kuleuven_bev_v2", "renumics_multi_oem_fleet"):
            self.assertTrue(ds[key]["available"], f"Dataset {key} missing from report")
            self.assertTrue(ds[key].get("source"))
            self.assertTrue(ds[key].get("licence"))
        self.assertEqual(ds["renumics_multi_oem_fleet"]["kind"], "simulated_multi_oem_fleet_benchmark")
        self.assertTrue(rep["cross_dataset_honest_limits"])

        # Prerequisite safety: never invent capacity/cell count/sign convention
        mat = ex["real_road_invariant_matrix"]
        self.assertEqual(set(mat.keys()), set(INVARIANT_IDS))
        for cid in ("electrical_power_consistency", "soc_current_integration_consistency", "pack_cell_voltage_consistency"):
            self.assertEqual(mat[cid][STATUS_INDETERMINATE], ex["real_road_telemetry_slices"], cid)
            self.assertEqual(mat[cid][STATUS_INCONSISTENT_MEASUREMENT], 0, cid)
            self.assertEqual(mat[cid][STATUS_ABNORMAL_VEHICLE_STATE], 0, cid)

    def test_physics_invariants_core_contracts_without_external_files(self):
        """Self-contained CI check of the 3 core audit contracts on minimal synthetic series."""
        ts = [1_700_000_000 + i * 30 for i in range(12)]
        # 1. Clean EV missing capacity / power / cell channels -> CONSISTENT on thermal, INDETERMINATE on missing
        clean = {
            "speed_kmh": [(t, 55.0) for t in ts],
            "soc_pct": [(t, 80.0 - 0.1 * i) for i, t in enumerate(ts)],
            "battery_temp_c": [(t, 24.0 + 0.05 * i) for i, t in enumerate(ts)],
            "pack_voltage_v": [(t, 385.0) for t in ts],
        }
        r_clean = evaluate_physics_consistency(clean)
        self.assertEqual(r_clean.by_id("thermal_load_consistency").status, STATUS_CONSISTENT)
        self.assertEqual(r_clean.by_id("soc_current_integration_consistency").status, STATUS_INDETERMINATE)
        self.assertEqual(r_clean.by_id("electrical_power_consistency").status, STATUS_INDETERMINATE)
        self.assertEqual(r_clean.measurement_inconsistency_count, 0)
        self.assertEqual(r_clean.vehicle_abnormality_count, 0)

        # 2. Undeclared Kelvin (~298 K) in degC stream -> INCONSISTENT_MEASUREMENT
        kelvin = dict(clean)
        kelvin["battery_temp_c"] = [(t, 298.15) for t in ts]
        r_kelvin = evaluate_physics_consistency(kelvin)
        self.assertEqual(r_kelvin.by_id("thermal_load_consistency").status, STATUS_INCONSISTENT_MEASUREMENT)

        # 3. Sustained cell voltage imbalance (>80 mV) -> ABNORMAL_VEHICLE_STATE
        fault = dict(clean)
        fault["cell_voltage_spread_mv"] = [(t, 240.0 + i * 5.0) for i, t in enumerate(ts)]
        r_fault = evaluate_physics_consistency(fault)
        self.assertEqual(r_fault.by_id("cell_voltage_imbalance").status, STATUS_ABNORMAL_VEHICLE_STATE)

    def test_live_reproducibility_when_datasets_present(self):
        ds_dir = resolve_datasets_dir()
        if not (ds_dir / "tum_uds" / "tum_7ev_slices.json").exists():
            self.skipTest(f"External real-EV datasets not present at {ds_dir}")
        live = run_audit(ds_dir)
        saved = json.loads(AUDIT_REPORT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(live["executive_summary"], saved["executive_summary"])


if __name__ == "__main__":
    unittest.main()
