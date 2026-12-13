"""Unit tests for COVESA VSS 6.0 conformance validator."""
from __future__ import annotations

import unittest
from pathlib import Path

from bench.eval_vss_conformance import DEFAULT_VSS_JSON, validate_catalogue


class VSSConformanceTests(unittest.TestCase):
    def test_all_canonical_paths_resolve_in_vss_6_0_pinned_snapshot(self):
        rep = validate_catalogue(None)
        self.assertTrue(rep["all_canonical_paths_resolved"])
        self.assertEqual(rep["canonical_vss_signals"], 4)
        self.assertEqual(rep["canonical_paths_resolved"], 4)
        self.assertEqual(rep["project_local_extensions"], 2)

        by_id = {s["signal_id"]: s for s in rep["signals"]}
        self.assertEqual(by_id["speed_kmh"]["unit_conformance"], "exact")
        self.assertEqual(by_id["soc_pct"]["unit_conformance"], "exact")
        self.assertEqual(by_id["range_km"]["unit_conformance"], "scaled_metric")
        self.assertEqual(by_id["battery_temp_c"]["vss_type"], "branch")
        self.assertIsNotNone(by_id["battery_temp_c"]["recommendation"])
        self.assertEqual(by_id["energy_kwh_100km"]["classification"], "project_local_extension")
        self.assertEqual(by_id["compressor_power_w"]["classification"], "project_local_extension")

    def test_upstream_vss_json_matches_if_present(self):
        if not DEFAULT_VSS_JSON.exists():
            self.skipTest("Upstream vss_release_6.0.json not cloned in /tmp")
        rep = validate_catalogue(DEFAULT_VSS_JSON)
        self.assertTrue(rep["all_canonical_paths_resolved"])
        self.assertEqual(rep["canonical_paths_resolved"], 4)


if __name__ == "__main__":
    unittest.main()
