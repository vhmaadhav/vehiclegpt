"""Unit tests for bench/eval_external.py helpers and schema checks."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from bench import eval_external


class ExternalBenchTests(unittest.TestCase):
    def test_metrics_from_trials(self):
        trials = [
            {"kind": "clean", "gold_unreliable": False, "pred_unreliable": False, "reliability": 0.95, "ms": 1.0},
            {"kind": "on_target", "gold_unreliable": True, "pred_unreliable": True, "reliability": 0.1, "ms": 1.2},
            {"kind": "off_target", "gold_unreliable": False, "pred_unreliable": False, "reliability": 0.9, "ms": 1.1},
        ]
        m = eval_external._metrics_from_trials(trials)
        self.assertEqual(m["precision"], 1.0)
        self.assertEqual(m["recall"], 1.0)
        self.assertEqual(m["f1"], 1.0)
        self.assertEqual(m["clean_far"], 0.0)
        self.assertEqual(m["off_target_far"], 0.0)

    def test_parse_kuleuven_csv_filters_odometer_sentinel(self):
        header = (
            "Timestamp,BattVoltage132,RawBattCurrent132,SOCave292,"
            "BMSmaxPackTemperature,TotalDischargeKWh3D2,TotalChargeKWh3D2,DI_uiSpeed,Odometer3B6\n"
        )
        rows = []
        for i in range(40):
            ts = f"2024-07-24 06:{i // 6:02d}:{(i % 6) * 10:02d}+00:00"
            odo = "4294967.295" if i == 0 else f"{10000.0 + i * 0.25:.3f}"
            rows.append(
                f"{ts},360.0,10.0,{80.0 - i * 0.05:.2f},25.0,{100.0 + i * 0.01:.4f},50.0000,45.0,{odo}\n"
            )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "BEV1_synthetic_fixture_drive1.csv"
            p.write_text(header + "".join(rows), encoding="utf-8")
            parsed = eval_external._parse_kuleuven_csv(p, downsample_s=10)
            self.assertIsNotNone(parsed)
            ea = parsed["energy_accounting"]
            self.assertGreater(ea["distance_km"], 9.0)
            self.assertLess(ea["distance_km"], 10.5)
            self.assertIsNotNone(ea["kwh_per_100km"])


if __name__ == "__main__":
    unittest.main()
