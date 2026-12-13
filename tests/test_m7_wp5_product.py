"""End-to-end HTTP integration tests for M7 WP5 VehicleGPT Product Vertical Slice.

Tests every WP5 acceptance criterion over real loopback HTTP (127.0.0.1):
  - Normal vehicle replay (no fabricated incident)
  - Cyber-only scenario (correct cyber incident)
  - Physical-only scenario (correct physical diagnosis)
  - Flagship concurrent cooling + CAN tampering (both detected & correlated)
  - Insufficient evidence dropout (explicit INDETERMINATE)
  - Multiple simultaneous incidents on same vehicle (strict isolation)
  - Full server process restart recovery (SQLite persistence)
  - Grounded conversational queries (including flagship cooling-vs-tamper question) + CEL verified
  - Offline strict CSP & zero external URLs in Engineer Dashboard HTML
"""
from __future__ import annotations

import json
import re
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from demo import server, store


def _get(base: str, path: str) -> tuple[int, dict, bytes]:
    with urllib.request.urlopen(base + path, timeout=15) as r:
        return r.status, dict(r.headers), r.read()


def _post(base: str, path: str, obj: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        base + path,
        data=json.dumps(obj).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


class TestM7WP5EndToEndProduct(unittest.TestCase):
    def test_full_vertical_slice_and_restart_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            demo_db = Path(tmp) / "vehicle_demo.sqlite"
            store.build_store(str(demo_db))
            inc_db = Path(tmp) / "vehicle_incidents.sqlite"
            httpd = server.make_server(
                str(demo_db), None, host="127.0.0.1", port=0,
                enable_qsig=True, enable_cel=True, enable_eavr=True,
                incident_db_path=str(inc_db),
            )
            port = httpd.server_address[1]
            base = f"http://127.0.0.1:{port}"
            th = threading.Thread(target=httpd.serve_forever, daemon=True)
            th.start()
            try:
                # 1. Offline dashboard HTML & strict CSP (zero external CDNs/URLs)
                st_p, hdr_p, raw_p = _get(base, "/")
                html = raw_p.decode("utf-8")
                self.assertEqual(st_p, 200)
                self.assertIn("default-src 'none'", hdr_p.get("Content-Security-Policy", ""))
                self.assertIsNone(re.search(r'(src|href)\s*=\s*"(https?:)?//', html))
                # The incident console now lives in the Scenarios drawer (pane-cpi); same check as before.
                self.assertIn('id="pane-cpi"', html)
                self.assertIn('id="cpi-status"', html)

                # 2. Health & sessions
                st_h, _, raw_h = _get(base, "/api/health")
                self.assertEqual(st_h, 200)
                self.assertTrue(json.loads(raw_h)["incidents"])
                st_s, _, raw_s = _get(base, "/api/incidents/sessions")
                self.assertEqual(st_s, 200)
                self.assertGreaterEqual(len(json.loads(raw_s)["sessions"]), 6)

                # 3. Normal vehicle replay -> ZERO fabricated incidents
                st, r_norm = _post(base, "/api/incidents/replay", {"session_id": "normal_driving"})
                self.assertEqual(st, 200)
                self.assertEqual(len(r_norm["incidents"]), 0)
                self.assertEqual(r_norm["ingestions"][0]["incident_class"], "NORMAL")
                self.assertTrue(r_norm["ingestions"][0]["cel_passed"])

                # 4. Cyber-only scenario
                st, r_cyb = _post(base, "/api/incidents/replay", {"session_id": "cyber_temp_spoofing"})
                self.assertEqual(st, 200)
                self.assertEqual(r_cyb["incidents"][0]["incident_class"], "CYBER_COMPROMISE_ONLY")

                # 5. Physical-only scenario
                st, r_phy = _post(base, "/api/incidents/replay", {"session_id": "physical_cooling_fault"})
                self.assertEqual(st, 200)
                self.assertEqual(r_phy["incidents"][0]["incident_class"], "PHYSICAL_FAULT_ONLY")

                # 6. Flagship concurrent cooling + CAN temperature tampering
                st, r_flag = _post(base, "/api/incidents/replay", {"session_id": "flagship_concurrent_cooling_tamper"})
                self.assertEqual(st, 200)
                flag_inc = r_flag["incidents"][0]
                flag_id = flag_inc["op_incident_id"]
                self.assertEqual(flag_inc["incident_class"], "CONCURRENT_CYBER_AND_PHYSICAL")
                self.assertEqual(flag_inc["severity"], "CRITICAL")
                self.assertEqual(flag_inc["state"], "CONFIRMED")

                # 7. Insufficient evidence dropout -> explicit INDETERMINATE
                st, r_ind = _post(base, "/api/incidents/replay", {"session_id": "insufficient_evidence_dropout"})
                self.assertEqual(st, 200)
                self.assertEqual(r_ind["incidents"][0]["incident_class"], "INDETERMINATE")

                # 8. Multiple simultaneous unrelated incidents on same vehicle -> 2 isolated incidents
                st, r_mul = _post(base, "/api/incidents/replay", {"session_id": "multi_incident_vehicle"})
                self.assertEqual(st, 200)
                self.assertEqual(len(r_mul["incidents"]), 2)
                self.assertNotEqual(r_mul["incidents"][0]["op_incident_id"], r_mul["incidents"][1]["op_incident_id"])

                # 9. Inspect incident detail (evidence graph + timeline)
                st_d, _, raw_d = _get(base, f"/api/incidents/{flag_id}")
                self.assertEqual(st_d, 200)
                det = json.loads(raw_d)
                self.assertGreaterEqual(len(det["timeline"]), 1)
                self.assertGreaterEqual(det["latest_cpi"]["evidence_graph"]["node_count"], 4)

                # 10. Flagship conversational query -> grounded & CEL-verified
                q_flag = "If the battery temperature reading is compromised, how do we know the cooling system is actually failing?"
                st_q, ans = _post(base, "/api/incidents/ask", {"op_incident_id": flag_id, "question": q_flag})
                self.assertEqual(st_q, 200)
                self.assertTrue(ans["cel_verification"]["passed"], ans["cel_verification"])
                self.assertIn("battery_temp_c", ans["compromised_channels"])
                self.assertIn("cell_voltage_spread_mv", ans["trustworthy_channels"])
                self.assertGreaterEqual(len(ans["independent_evidence"]), 2)
            finally:
                httpd.shutdown()
                httpd.server_close()

            # 11. Full server restart recovery on the SAME SQLite incident DB
            httpd2 = server.make_server(
                str(demo_db), None, host="127.0.0.1", port=0,
                enable_qsig=True, enable_cel=True, enable_eavr=True,
                incident_db_path=str(inc_db),
            )
            base2 = f"http://127.0.0.1:{httpd2.server_address[1]}"
            th2 = threading.Thread(target=httpd2.serve_forever, daemon=True)
            th2.start()
            try:
                st_l, _, raw_l = _get(base2, "/api/incidents")
                self.assertEqual(st_l, 200)
                ov = json.loads(raw_l)
                self.assertTrue(ov["store_integrity_ok"])
                self.assertEqual(ov["summary"]["total_incidents"], 6)
                ids_after = {i["op_incident_id"] for i in ov["incidents"]}
                self.assertIn(flag_id, ids_after)
            finally:
                httpd2.shutdown()
                httpd2.server_close()


if __name__ == "__main__":
    unittest.main()
