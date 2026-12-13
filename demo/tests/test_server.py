"""HTTP server: page is self-contained, API answers, bad input is refused, bind is 127.0.0.1."""
from __future__ import annotations

import json
import re
import threading
import unittest
import urllib.error
import urllib.request

from demo import live_stream, server
from demo.tests import helpers


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        cls.httpd = server.make_server(cls.db, None, port=0, enable_live=True)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        helpers.cleanup()

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=5) as resp:
            return resp.status, resp.headers, resp.read()

    def post(self, path, raw: bytes, extra_headers=None):
        hdrs = {"Content-Type": "application/json"}
        if extra_headers:
            hdrs.update(extra_headers)
        req = urllib.request.Request(self.base + path, data=raw,
                                     headers=hdrs, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            try:
                return exc.code, json.loads(exc.read() or b"{}")
            finally:
                exc.close()

    def test_bind_is_loopback_only(self):
        self.assertEqual(self.httpd.server_address[0], "127.0.0.1")
        with self.assertRaises(ValueError):
            server.make_server(self.db, None, host="0.0.0.0", port=0)

    def test_page_is_self_contained(self):
        status, headers, body = self.get("/")
        self.assertEqual(status, 200)
        html = body.decode("utf-8")
        self.assertIn("VehicleGPT demo", html)
        self.assertIn("Mach-E (recorded)", html)
        self.assertIn("Driving", html)
        self.assertIn("Parked", html)
        # no external fonts, scripts, stylesheets or network calls
        self.assertIsNone(re.search(r'(src|href)\s*=\s*"(https?:)?//', html))
        self.assertNotIn("@import", html)
        self.assertIn("default-src 'none'", headers["Content-Security-Policy"])

    def test_health(self):
        status, _, body = self.get("/api/health")
        data = json.loads(body)
        self.assertEqual(status, 200)
        self.assertFalse(data["model"])
        keys = {v["key"] for v in data["vehicles"]}
        self.assertTrue({"synthetic", "mach_e", "ev_diag", "brief5"} <= keys)

    def test_ask_returns_typed_answer(self):
        status, data = self.post("/api/ask", json.dumps({
            "question": "What was the daily average battery temperature between 2026-10-03 and 2026-10-07?",
            "vehicle": "synthetic"}).encode())
        self.assertEqual(status, 200)
        self.assertEqual(data["status"], "ok")
        self.assertIn("spoken", data)
        self.assertTrue(data["card"])
        self.assertEqual(data["path"]["kind"], "rules")
        self.assertIn("query_ms", data["timings"])

    def test_ask_mach_e_refusal(self):
        _, data = self.post("/api/ask", json.dumps({
            "question": "Show the energy consumption from 2026-10-01 to 2026-10-02.",
            "vehicle": "mach_e"}).encode())
        self.assertEqual(data["status"], "signal_unavailable")

    def test_bad_inputs_are_refused(self):
        self.assertEqual(self.post("/api/ask", b"not json")[0], 400)
        self.assertEqual(self.post("/api/ask", json.dumps({"question": "x" * 600}).encode())[0], 400)
        self.assertEqual(self.post("/api/ask", json.dumps({"question": 5}).encode())[0], 400)
        self.assertEqual(self.post("/api/ask", json.dumps({"question": "x", "vehicle": 3}).encode())[0], 400)
        self.assertEqual(self.post("/api/ask", b"x" * 5000)[0], 413)
        self.assertEqual(self.post("/nope", b"{}")[0], 404)

    def test_unknown_get_is_404(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.get("/missing")
        ctx.exception.close()
        self.assertEqual(ctx.exception.code, 404)

    def test_live_and_fault_injection_endpoints(self):
        status, _, body = self.get("/api/live")
        self.assertEqual(status, 200)
        snap = json.loads(body)
        self.assertTrue(snap["enabled"])
        self.assertIn("battery_temp_c", snap)
        self.assertIn("recent_temps", snap)

        # Missing CSRF token is rejected
        st_no_csrf, _ = self.post("/api/fault", json.dumps({"action": "overheat_ramp"}).encode())
        self.assertEqual(st_no_csrf, 403)

        _, _, health_body = self.get("/api/health")
        csrf_hdr = {"X-VehicleGPT-CSRF": json.loads(health_body)["csrf_token"]}

        st_fault, fault_snap = self.post("/api/fault", json.dumps({"action": "overheat_ramp"}).encode(), csrf_hdr)
        self.assertEqual(st_fault, 200)
        self.assertEqual(fault_snap["mode"], "overheat_ramp")

        st_bad, _ = self.post("/api/fault", json.dumps({"action": "unknown_mode"}).encode(), csrf_hdr)
        self.assertEqual(st_bad, 400)

        st_reset, reset_snap = self.post("/api/fault", json.dumps({"action": "reset"}).encode(), csrf_hdr)
        self.assertEqual(st_reset, 200)
        self.assertEqual(reset_snap["mode"], "normal")
        self.assertFalse(reset_snap["hysteresis_active"])

    def test_engineer_report_endpoint(self):
        status, headers, body = self.get("/api/report?vehicle=ev_diag")
        self.assertEqual(status, 200)
        html = body.decode("utf-8")
        self.assertIn("default-src 'none'", headers["Content-Security-Policy"])
        self.assertIsNone(re.search(r'(src|href)\s*=\s*"(https?:)?//', html))
        self.assertIn("Causal Range Attribution", html)
        self.assertIn("Detected Anomalies", html)

        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.get("/api/report?vehicle=no_such_car")
        ctx.exception.close()
        self.assertEqual(ctx.exception.code, 400)


class LiveTelemetryStreamTests(unittest.TestCase):
    def test_hysteresis_arms_under_overheat_ramp_and_clears_on_reset(self):
        stream = live_stream.LiveTelemetryStream(ring_len=10)
        snap0 = stream.snapshot()
        self.assertFalse(snap0["hysteresis_active"])
        self.assertLess(snap0["battery_temp_c"], 40.0)

        stream.trigger_fault("overheat_ramp")
        armed_at = None
        for i in range(15):
            with stream._lock:
                stream._tick_locked()
            snap = stream.snapshot()
            if snap["hysteresis_active"] and armed_at is None:
                armed_at = i
        self.assertIsNotNone(armed_at)
        self.assertTrue(stream.snapshot()["alarm"])
        self.assertEqual(len(stream.snapshot()["recent_temps"]), 10)

        reset_snap = stream.trigger_fault("reset")
        self.assertFalse(reset_snap["hysteresis_active"])
        self.assertFalse(reset_snap["alarm"])
        self.assertLess(reset_snap["battery_temp_c"], 40.0)


if __name__ == "__main__":
    unittest.main()
