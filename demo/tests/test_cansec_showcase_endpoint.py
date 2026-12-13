"""POST /api/cansec/showcase — the 60-second Spoofed-CAN-vs-Real-Cooling-Fault beat (issue #17 B1).

Wraps eavr_engine.run_cyber_physical_replay_showcase() over HTTP: the same coherent
telemetry is certified once without CANsec (physics-only EAVR: HIGH_TRUST_NORMAL) and
refused once with the CANsec SecurityEvent (replay suspected, CEL records the
freshness evidence). Deterministic, no LLM, no database.
"""
from __future__ import annotations

import http.server
import json
import threading
import unittest
import urllib.error
import urllib.request

from demo import pipeline as pl
from demo import server
from demo.tests import helpers


class CansecShowcaseEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        cls.pipeline = pl.Pipeline(cls.db)  # rules-capable pipeline; the showcase never calls it
        handler = server.make_handler(cls.pipeline, cls.db)
        cls.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        if cls.pipeline._agent_loop:
            cls.pipeline._agent_loop.close()
        helpers.cleanup()

    def _post(self, body: dict):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/cansec/showcase",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:  # pragma: no cover - only on validation errors
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_showcase_contrasts_without_and_with_cansec(self):
        status, res = self._post({})
        self.assertEqual(status, 200)
        self.assertEqual(res["scene"]["scene_id"], "m6_cyber_physical_replay_showcase")
        self.assertFalse(res["signed_crypto"])
        # without CANsec: physics-only EAVR certifies the coherent replay as normal
        wo = res["without_cansec"]
        self.assertIsNone(wo["security_event"])
        self.assertEqual(wo["dual_axis"]["quad_state"], "HIGH_TRUST_NORMAL")
        self.assertFalse(wo["dual_axis"]["should_abstain"])
        self.assertTrue(wo["cel_verification"]["passed"])
        # with CANsec: the same telemetry is refused and the evidence is recorded
        wi = res["with_cansec"]
        self.assertEqual(wi["security_event"]["verdict"], "SUSPECTED_REPLAY")
        self.assertEqual(wi["security_event"]["freshness_status"], "STATISTICAL_REPLAY_SUSPECTED")
        self.assertEqual(wi["dual_axis"]["quad_state"], "LOW_TRUST_SENSOR_FAULT")
        self.assertTrue(wi["dual_axis"]["should_abstain"])
        self.assertTrue(wi["cel_verification"]["passed"])
        self.assertIn("Abstained", wi["spoken"])
        # the beat is deterministic and fast (no LLM, no DB)
        self.assertIsInstance(res["wall_ms"], float)
        self.assertLess(res["wall_ms"], 500.0)

    def test_signed_crypto_variant(self):
        status, res = self._post({"signed_crypto": True})
        self.assertEqual(status, 200)
        self.assertTrue(res["signed_crypto"])
        self.assertTrue(res["with_cansec"]["dual_axis"]["should_abstain"])

    def test_validation(self):
        status, res = self._post({"signed_crypto": "yes"})
        self.assertEqual(status, 400)
        self.assertIn("signed_crypto", res["error"])


if __name__ == "__main__":
    unittest.main()
