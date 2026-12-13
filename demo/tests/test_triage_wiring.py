"""Triage wiring: HTTP-level role gating, model-mode interception, and freeze-frame source labels."""
from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock

from demo import server
from demo import triage_session as ts
from demo.pipeline import Pipeline
from demo.tests import helpers


class HttpTriageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        cls.httpd = server.make_server(cls.db, None, port=0, enable_live=True)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        ts.reset_store()

    def ask(self, payload):
        req = urllib.request.Request(self.base + "/api/ask", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            try:
                return exc.code, json.loads(exc.read() or b"{}")
            finally:
                exc.close()

    def setUp(self):
        ts.reset_store()

    def test_technician_triage_over_http_and_follow_up(self):
        status, data = self.ask({"question": "triage P0A80", "vehicle": "synthetic",
                                 "role": "engineer", "session_id": "http-tech-1"})
        self.assertEqual(status, 200)
        self.assertEqual(data["status"], "triage_started")
        self.assertIn("Next check:", data["spoken"])
        status, data = self.ask({"question": "pump RPM normal", "vehicle": "synthetic",
                                 "role": "engineer", "session_id": "http-tech-1"})
        self.assertEqual(status, 200)
        self.assertIn(data["status"], ("triage_step", "triage_concluded"))

    def test_driver_role_is_refused_over_http(self):
        status, data = self.ask({"question": "triage P0A80", "vehicle": "synthetic",
                                 "role": "driver", "session_id": "http-drv-1"})
        self.assertEqual(status, 200)
        self.assertEqual(data["status"], "triage_refused")
        self.assertIn("service technician", data["spoken"])
        self.assertNotIn("http-drv-1", ts._SESSIONS)

    def test_context_is_cleared_after_request(self):
        self.ask({"question": "triage P0A80", "vehicle": "synthetic", "role": "engineer",
                  "session_id": "http-tech-2"})
        self.assertIsNone(getattr(ts._CTX, "value", None))


class ModelModeInterceptTests(unittest.TestCase):
    def setUp(self):
        ts.reset_store()
        ts.set_request_context(role="technician", session_id="model-1")
        self.pipe = Pipeline(helpers.demo_db(), llm=mock.MagicMock(), mode="model")

    def tearDown(self):
        ts.reset_store()
        ts.clear_request_context()

    def test_triage_is_intercepted_before_the_model(self):
        with mock.patch.object(Pipeline, "_ask_model", side_effect=AssertionError("model called")) as m:
            r = self.pipe.ask("triage P0A80", "synthetic")
            self.assertEqual(r["status"], "triage_started")
            self.assertFalse(r["path"]["model_called"])
            r2 = self.pipe.ask("coolant level low", "synthetic")
            self.assertIn(r2["status"], ("triage_step", "triage_concluded"))
            m.assert_not_called()

    def test_refusal_check_runs_before_triage_in_model_mode(self):
        r = self.pipe.ask("should I replace the coolant pump on triage P0A80?", "synthetic")
        self.assertNotEqual(r["status"], "triage_started")
        r = self.pipe.ask("why does triage P0A80 fail", "synthetic")
        self.assertNotEqual(r["status"], "triage_started")


class FreezeSourceLabelTests(unittest.TestCase):
    def setUp(self):
        ts.reset_store()

    def tearDown(self):
        ts.reset_store()

    def test_store_samples_are_labelled_as_reconstructed(self):
        ff = {"battery_temp_c": 30.5, "soc_pct": 80.0, "source": "store_samples"}
        r = ts.start_session("P0A80", ff, vehicle_id="veh-lbl", sid="lbl-1", now=0.0)
        self.assertIn("Freeze frame reconstructed from logged samples.", r["spoken"])
        self.assertEqual(r["freeze_source"], "reconstructed_from_logged_samples")

    def test_demo_constant_is_labelled(self):
        r = ts.start_session("P0A80", {"source": "demo_constant"}, vehicle_id="veh-lbl", sid="lbl-2", now=0.0)
        self.assertIn("Demo constant freeze frame", r["spoken"])
        self.assertEqual(r["freeze_source"], "demo_constant")

    def test_real_freeze_record_has_no_reconstruction_note(self):
        ff = {"battery_temp_c": 55.0, "coolant_pump_rpm": 300, "source": "store_freeze_frame"}
        r = ts.start_session("P0A80", ff, vehicle_id="veh-lbl", sid="lbl-3", now=0.0)
        self.assertNotIn("reconstructed", r["spoken"])
        self.assertEqual(r["freeze_source"], "stored_freeze_frame")

    def test_source_lands_in_pipeline_envelope(self):
        import time
        r = ts.start_session("P0A80", {"source": "store_samples", "battery_temp_c": 30.5},
                             vehicle_id="veh-lbl", sid="lbl-4", now=0.0)
        out = ts.to_pipeline_result(r, question="triage P0A80", vehicle="synthetic", t0=time.perf_counter())
        self.assertEqual(out["envelope"]["source"], "reconstructed_from_logged_samples")


if __name__ == "__main__":
    unittest.main()
