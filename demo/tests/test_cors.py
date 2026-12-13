"""CORS: localhost-served UIs (the showcase) can call the demo API cross-origin.

Browsers block cross-origin reads without Access-Control-Allow-Origin, and the
showcase's JSON POSTs trigger preflights that need an OPTIONS answer. The
server echoes the Origin only for localhost/127.0.0.1/::1 origins (any port);
any other origin gets no ACAO header and fails closed.
"""
from __future__ import annotations

import http.client
import json
import threading
import unittest

from demo import server
from demo.tests import helpers


def _request(port: int, method: str, path: str, headers: dict | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, dict(resp.getheaders()), resp.read()
    finally:
        conn.close()


class CorsServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        cls.httpd = server.make_server(cls.db, None, port=0)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        helpers.cleanup()

    def test_preflight_from_localhost_ui_is_answered(self):
        status, headers, _ = _request(self.port, "OPTIONS", "/api/ask", {
            "Origin": "http://localhost:4173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        })
        self.assertEqual(status, 204)
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), "http://localhost:4173")
        self.assertIn("POST", headers.get("Access-Control-Allow-Methods", ""))
        self.assertIn("Content-Type", headers.get("Access-Control-Allow-Headers", ""))

    def test_preflight_from_a_foreign_origin_fails_closed(self):
        status, _, body = _request(self.port, "OPTIONS", "/api/ask", {
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
        })
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(body), {"error": "forbidden origin"})

    def test_api_response_echoes_localhost_origin(self):
        status, headers, body = _request(self.port, "GET", "/api/health",
                                         {"Origin": "http://127.0.0.1:3000"})
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), "http://127.0.0.1:3000")
        self.assertEqual(headers.get("Vary"), "Origin")
        self.assertTrue(json.loads(body))

    def test_api_response_gives_no_acao_to_foreign_origin(self):
        status, headers, _ = _request(self.port, "GET", "/api/health",
                                      {"Origin": "https://evil.example"})
        self.assertEqual(status, 200)  # same-origin curl still works; only the browser read is blocked
        self.assertIsNone(headers.get("Access-Control-Allow-Origin"))

    def test_post_from_localhost_origin_still_enforces_origin_gate(self):
        # A POST with a *foreign* Origin is refused by the existing CSRF gate.
        body = json.dumps({"question": "What is my range?", "vehicle": "synthetic"}).encode()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request("POST", "/api/ask", body=body, headers={
                "Content-Type": "application/json",
                "Origin": "https://evil.example",
            })
            resp = conn.getresponse()
            self.assertEqual(resp.status, 403)
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
