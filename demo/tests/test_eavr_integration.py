"""Unit & HTTP integration tests for opt-in EAVR mode (Dual-Axis + PER + Multi-Hyp + EIG + CEL)."""
from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request

from demo import eavr_engine, pipeline, server
from demo.tests import helpers


def _get(base: str, path: str) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(base + path, timeout=15) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as exc:
        body = json.loads(exc.read())
        exc.close()
        return exc.code, body


def _post(base: str, path: str, payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as exc:
        body = json.loads(exc.read())
        exc.close()
        return exc.code, body


class EAVRIntegrationTests(unittest.TestCase):
    # The store is built from the repo generator (seed 42, data/mach_e) into a temp folder,
    # so the test needs no pre-built demo/data/vehicle_demo.sqlite.

    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()

    @classmethod
    def tearDownClass(cls):
        helpers.cleanup()

    def test_track_a_default_disables_eavr_endpoints(self):
        httpd = server.make_server(self.db, None, port=0, enable_eavr=False)
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            st_h, h = _get(base, "/api/health")
            self.assertEqual(st_h, 200)
            self.assertFalse(h["eavr"])
            st_sc, _ = _get(base, "/api/eavr/scenes")
            self.assertEqual(st_sc, 503)
            st_dg, _ = _post(base, "/api/eavr/diagnose", {"scene_id": "beihang_isc_real"})
            self.assertEqual(st_dg, 503)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_pipeline_eavr_opt_in_attaches_dual_axis_and_per(self):
        pipe = pipeline.Pipeline(
            self.db, llm=None, use_trained_router=True, use_vss_retriever=True, enable_eavr=True,
        )
        out_norm = pipe.ask("What was the daily average battery level between 2026-10-03 and 2026-10-07?", "synthetic")
        self.assertEqual(out_norm["status"], "ok")
        self.assertIn("eavr", out_norm)
        self.assertEqual(out_norm["eavr"]["dual_axis"]["quad_state"], "HIGH_TRUST_NORMAL")
        self.assertTrue(out_norm["cel_verification"]["passed"])

        # Synthetic 2026-10-03..2026-10-07 contains an overheat event -> HIGH_TRUST_FAULT preserved!
        out_flt = pipe.ask("What was the daily average battery temperature between 2026-10-03 and 2026-10-07?", "synthetic")
        self.assertEqual(out_flt["status"], "ok")
        self.assertEqual(out_flt["eavr"]["dual_axis"]["quad_state"], "HIGH_TRUST_FAULT")
        self.assertIn("diagnosis", out_flt["eavr"])
        self.assertTrue(out_flt["cel_verification"]["passed"])

    def test_http_eavr_five_scenes_reveal_and_live_sqlite(self):
        httpd = server.make_server(
            self.db, None, port=0, use_trained_router=True, use_vss_retriever=True, enable_eavr=True,
        )
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            st_h, h = _get(base, "/api/health")
            self.assertEqual(st_h, 200)
            self.assertTrue(h["eavr"])

            st_sc, sc_body = _get(base, "/api/eavr/scenes")
            self.assertEqual(st_sc, 200)
            scenes = sc_body["scenes"]
            self.assertEqual(len(scenes), 5)

            # Verify every scene passes CEL and has explicit provenance badge
            by_id = {}
            for sc in scenes:
                self.assertTrue(sc["provenance_badge"])
                st_d, d = _post(base, "/api/eavr/diagnose", {"scene_id": sc["scene_id"]})
                self.assertEqual(st_d, 200)
                self.assertTrue(d["cel_verification"]["passed"], f"CEL failed on {sc['scene_id']}")
                by_id[sc["scene_id"]] = d

            # Scene 1: Real Beihang ISC -> genuine fault
            self.assertEqual(by_id["beihang_isc_real"]["dual_axis"]["quad_state"], "HIGH_TRUST_FAULT")
            self.assertEqual(by_id["beihang_isc_real"]["diagnosis"]["top_hypothesis"], "cell_imbalance_internal_fault")

            # Scene 2: TUM CUP1 Kelvin corruption -> abstains as sensor fault
            self.assertEqual(by_id["tum_kelvin_corrupt"]["dual_axis"]["quad_state"], "LOW_TRUST_SENSOR_FAULT")
            self.assertTrue(by_id["tum_kelvin_corrupt"]["dual_axis"]["should_abstain"])

            # Scene 3: Interactive step-2 reveal collapses entropy & identifies cooling_system_abnormality
            h0 = by_id["thermal_hvac_multihyp"]["next_best_evidence"]["current_entropy_bits"]
            st_r2, r2 = _post(base, "/api/eavr/diagnose", {
                "scene_id": "thermal_hvac_multihyp",
                "reveal_signals": ["cell_voltage_spread_mv", "compressor_power_w", "ambient_temp_c", "pack_current_a"],
            })
            self.assertEqual(st_r2, 200)
            self.assertTrue(r2["cel_verification"]["passed"])
            self.assertEqual(r2["diagnosis"]["top_hypothesis"], "cooling_system_abnormality")
            self.assertLess(r2["next_best_evidence"]["current_entropy_bits"], h0 * 0.5)

            # Scene 4: Live SQLite PER
            self.assertIn("per", by_id["ev_diag_per_sqlite"])

            # Scene 5: Sparse open-set abstains
            self.assertTrue(by_id["sparse_open_set"]["dual_axis"]["should_abstain"])

            # Live SQLite window endpoint: clean window stays at Stage 2 (>90% raw rows avoided)
            st_live, live_d = _post(base, "/api/eavr/diagnose", {
                "vehicle": "ev_diag", "signal": "soc_pct",
                "start_day": "2026-10-01", "end_day": "2026-10-04",
            })
            self.assertEqual(st_live, 200)
            self.assertTrue(live_d["cel_verification"]["passed"])
            self.assertGreater(live_d["per"]["raw_rows_avoided_pct"], 90.0)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
