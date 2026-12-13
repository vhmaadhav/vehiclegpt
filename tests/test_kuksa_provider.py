"""Unit tests for the strictly receive-only COVESA VSS v6.1 subscription provider."""
from __future__ import annotations

import ast
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from demo import catalogue as cat
from demo import store as store_mod
from ingest import kuksa_provider as kp

REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_WRITE_SYMBOLS: frozenset[str] = frozenset({
    "set_current_values",
    "set_target_values",
    "set_value",
    "set_values",
    "actuate",
    "send",
    "sendto",
    "sendall",
    "sendmsg",
    "sendmmsg",
    "publish",
    "write_can",
    "tx_frame",
    "VcanTx",
})


class KuksaProviderTests(unittest.TestCase):
    def test_ast_strictly_receive_only_zero_write_or_tx_symbols(self):
        src = Path(kp.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=kp.__file__)
        violations: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in FORBIDDEN_WRITE_SYMBOLS:
                violations.append(f"def {node.name} (line {node.lineno})")
            elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_WRITE_SYMBOLS:
                violations.append(f".{node.attr} (line {node.lineno})")
            elif isinstance(node, ast.Name) and node.id in FORBIDDEN_WRITE_SYMBOLS:
                violations.append(f"name {node.id} (line {node.lineno})")
        self.assertEqual(violations, [], f"Forbidden write/TX symbols found in kuksa_provider.py: {violations}")

    def test_decode_nested_kuksa_val_v1_subscribe_response_and_unit_scaling(self):
        prov = kp.KuksaVss61Provider()
        frame = {
            "updates": [
                {
                    "entry": {
                        "path": "Vehicle.Speed",
                        "value": {"float": 20.0, "timestamp": "2026-10-05T10:00:00Z"},
                        "metadata": {"unit": "m/s"},
                    }
                },
                {
                    "entry": {
                        "path": "Vehicle.Powertrain.Range",
                        "value": {"uint32": 318400, "timestamp": {"seconds": 1791194400, "nanos": 500000000}},
                        "metadata": {"unit": "m"},
                    }
                },
                {
                    "entry": {
                        "path": "Vehicle.Powertrain.TractionBattery.Temperature",
                        "value": {"double": 31.2, "timestamp": 1791194401.0},
                        "metadata": {"unit": "celsius"},
                    }
                },
                {
                    "entry": {
                        "path": "Vehicle.Powertrain.TractionBattery.StateOfCharge.Displayed",
                        "value": {"float": 76.5, "timestamp": 1791194401.0},
                        "metadata": {"unit": "percent"},
                    }
                },
            ]
        }
        samples = prov.decode_frame(json.dumps(frame))
        self.assertEqual(len(samples), 4)
        by_id = {s.signal_id: s for s in samples}
        self.assertAlmostEqual(by_id["speed_kmh"].value, 72.0, places=3)
        self.assertEqual(by_id["speed_kmh"].unit, "km/h")
        self.assertAlmostEqual(by_id["range_km"].value, 318.4, places=3)
        self.assertEqual(by_id["range_km"].unit, "km")
        self.assertAlmostEqual(by_id["range_km"].ts, 1791194400.5, places=3)
        # Legacy VSS 6.0 branch alias resolves to concrete VSS 6.1 leaf sensor:
        self.assertEqual(
            by_id["battery_temp_c"].vss_path,
            "Vehicle.Powertrain.TractionBattery.Temperature.Average",
        )
        self.assertEqual(
            by_id["soc_pct"].vss_path,
            "Vehicle.Powertrain.TractionBattery.StateOfCharge.Current",
        )

    def test_privacy_stripping_blocks_vin_gps_nav_and_scrubs_metadata(self):
        raw_vin = "1HGCM82633A004352"
        lines = [
            json.dumps({"path": "Vehicle.VehicleIdentification.VIN", "value": raw_vin, "ts": 1791194400.0}),
            json.dumps({"path": "Vehicle.CurrentLocation.Latitude", "value": 11.0168, "ts": 1791194400.0}),
            json.dumps({"path": "Vehicle.CurrentLocation.Longitude", "value": 76.9558, "ts": 1791194400.0}),
            json.dumps({"path": "Vehicle.Cabin.Infotainment.Navigation.DestinationSet.Latitude", "value": 12.9, "ts": 1791194400.0}),
            json.dumps({
                "path": "Vehicle.Speed",
                "value": 55.0,
                "ts": 1791194400.0,
                "unit": "km/h",
                "latitude": 11.0168,
                "metadata": {"source": f"ecu-{raw_vin}", "gps": "11.0,76.9"},
            }),
        ]
        # Default redaction without device key
        prov = kp.KuksaVss61Provider()
        samples, _, stats = prov.replay_jsonl(lines)
        self.assertEqual(len(samples), 1)
        self.assertNotIn(raw_vin, samples[0].raw_ref)
        self.assertIn("[VIN_REDACTED]", samples[0].raw_ref)
        # 4 blocked paths + 2 blocked metadata keys (latitude, gps)
        self.assertEqual(stats.privacy_stripped, 6)

        # Device-keyed HMAC pseudonymisation
        prov_hmac = kp.KuksaVss61Provider(device_key=b"test-device-secret-key-32-bytes!")
        samples_h, _, _ = prov_hmac.replay_jsonl(lines)
        self.assertEqual(len(samples_h), 1)
        self.assertNotIn(raw_vin, samples_h[0].raw_ref)
        self.assertIn("VEH-", samples_h[0].raw_ref)

    def test_rejects_nan_inf_bool_kelvin_out_of_range_and_malformed(self):
        prov = kp.KuksaVss61Provider()
        bad_lines = [
            "not valid json {{{",
            json.dumps({"path": "Vehicle.Speed", "value": float("nan"), "ts": 100.0}),
            json.dumps({"path": "Vehicle.Speed", "value": float("inf"), "ts": 101.0}),
            json.dumps({"path": "Vehicle.Speed", "value": True, "ts": 102.0}),
            json.dumps({"path": "Vehicle.Powertrain.TractionBattery.Temperature.Average", "value": 300.15, "ts": 103.0, "unit": "celsius"}),
            json.dumps({"path": "Vehicle.Powertrain.TractionBattery.StateOfCharge.Current", "value": 105.0, "ts": 104.0, "unit": "percent"}),
            json.dumps({"path": "Vehicle.Speed", "value": -5.0, "ts": 105.0, "unit": "km/h"}),
            json.dumps({"path": "Vehicle.Speed", "value": 50.0, "ts": 106.0, "unit": "furlongs/fortnight"}),
            json.dumps({"path": "Vehicle.Unknown.Signal", "value": 1.0, "ts": 107.0}),
        ]
        samples, _, stats = prov.replay_jsonl(bad_lines)
        self.assertEqual(samples, [])
        self.assertEqual(stats.rejected_malformed, 1)
        self.assertEqual(stats.rejected_non_finite, 3)
        self.assertEqual(stats.rejected_unit_mismatch, 2)
        self.assertEqual(stats.rejected_out_of_range, 2)
        self.assertEqual(stats.unmapped_paths, 1)

    def test_quality_flags_detect_gap_duplicate_and_stale(self):
        prov = kp.KuksaVss61Provider(max_gap_s=5.0, stale_run_n=3)
        lines = [
            json.dumps({"path": "Vehicle.Speed", "value": 40.0, "ts": 1000.0, "unit": "km/h"}),
            json.dumps({"path": "Vehicle.Speed", "value": 40.0, "ts": 1000.0, "unit": "km/h"}),  # duplicate
            json.dumps({"path": "Vehicle.Speed", "value": 40.0, "ts": 1012.0, "unit": "km/h"}),  # gap > 5s
            json.dumps({"path": "Vehicle.Speed", "value": 40.0, "ts": 1013.0, "unit": "km/h"}),  # stale (4th identical)
        ]
        samples, flags, stats = prov.replay_jsonl(lines)
        self.assertEqual(len(samples), 4)
        flag_types = {f.flag for f in flags}
        self.assertIn("duplicate", flag_types)
        self.assertIn("gap", flag_types)
        self.assertIn("stale", flag_types)
        self.assertEqual(stats.quality_flags_raised, len(flags))

    def test_ingest_jsonl_to_sqlite_store(self):
        lines = [
            json.dumps({"path": "Vehicle.Speed", "value": 60.0, "ts": float(cat.BASE_TS + 10), "unit": "km/h"}),
            json.dumps({"path": "Vehicle.Powertrain.Range", "value": 285000, "ts": float(cat.BASE_TS + 10), "unit": "m"}),
            json.dumps({"path": "Vehicle.CurrentLocation.Latitude", "value": 11.0, "ts": float(cat.BASE_TS + 10)}),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "kuksa.sqlite"
            conn = sqlite3.connect(db_path)
            conn.executescript(store_mod.SCHEMA)
            summary = kp.ingest_kuksa_jsonl_to_store(lines, conn)
            self.assertEqual(summary["signals_written"], 2)
            self.assertEqual(summary["stats"]["privacy_stripped"], 1)
            rows = conn.execute(
                "SELECT vss_path, value, unit FROM ingest_signals ORDER BY vss_path"
            ).fetchall()
            conn.close()
            self.assertEqual(rows, [
                ("Vehicle.Powertrain.Range", 285.0, "km"),
                ("Vehicle.Speed", 60.0, "km/h"),
            ])

    def test_optional_live_subscriber_guarded_without_dependency(self):
        prov = kp.KuksaVss61Provider()
        with mock.patch.dict("sys.modules", {"kuksa_client": None, "kuksa_client.grpc": None}):
            with self.assertRaises(RuntimeError) as ctx:
                next(prov.subscribe_live())
            self.assertIn("kuksa_client", str(ctx.exception))

    def test_committed_vss_6_1_conformance_report_matches_provider(self):
        report_path = REPO_ROOT / "results" / "v4_prod" / "vss_6_1_conformance_report.json"
        self.assertTrue(report_path.is_file(), f"Missing {report_path}")
        committed = json.loads(report_path.read_text(encoding="utf-8"))
        generated = kp.generate_vss_6_1_conformance_report()
        self.assertEqual(committed, generated)
        self.assertEqual(committed["vss_version"], "6.1")
        self.assertTrue(committed["all_canonical_paths_resolved"])
        self.assertTrue(committed["catalogue_aligned_with_demo_catalogue"])
        self.assertEqual(committed["total_catalogue_signals"], 6)
        self.assertEqual(committed["canonical_vss_signals"], 4)
        self.assertEqual(committed["canonical_leaf_sensors"], 4)
        self.assertEqual(committed["project_local_extensions"], 2)
        self.assertTrue(committed["replay_self_test"]["all_pass"])


if __name__ == "__main__":
    unittest.main()
