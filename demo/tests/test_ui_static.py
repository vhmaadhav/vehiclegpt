"""Static UI serving: allow-listed assets, CSP, health keys, stream role handling, proofs, index.html hygiene."""
from __future__ import annotations

import http.client
import json
import os
import re
import threading
import unittest

from demo import server
from demo.tests import helpers

WEB = os.path.join(server.HERE, "web")


class UiStaticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        cls.httpd = server.make_server(cls.db, None, port=0, enable_live=False)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        helpers.cleanup()

    def request(self, method, path, body=None):
        """Raw request: the path is sent exactly as given (no client-side normalisation)."""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        headers = {"Host": f"127.0.0.1:{self.port}"}
        data = None
        if method == "POST":
            headers["Origin"] = f"http://127.0.0.1:{self.port}"
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")
            headers["Content-Length"] = str(len(data))
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        headers_out = {k: v for k, v in resp.getheaders()}
        conn.close()
        return resp.status, headers_out, raw

    def test_js_asset_served_with_js_content_type(self):
        status, headers, body = self.request("GET", "/js/core.js")
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "text/javascript; charset=utf-8")
        self.assertGreater(len(body), 0)

    def test_traversal_and_encoded_traversal_are_404(self):
        for path in ("/js/../server.py", "/js/%2e%2e%2fserver.py", "/js/..%2fserver.py",
                     "/fonts/../server.py", "/fonts/%2e%2e%2fserver.py"):
            with self.subTest(path=path):
                status, _, body = self.request("GET", path)
                self.assertEqual(status, 404)
                self.assertNotIn(b"def make_handler", body)

    def test_unlisted_font_is_404(self):
        status, _, _ = self.request("GET", "/fonts/evil.woff2")
        self.assertEqual(status, 404)

    def test_allow_listed_font_served_as_woff2(self):
        status, headers, body = self.request("GET", "/fonts/Archivo-Variable.woff2")
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "font/woff2")
        self.assertGreater(len(body), 0)

    def test_csp_allows_only_self_scripts_and_self_fonts(self):
        _, headers, _ = self.request("GET", "/")
        csp = headers["Content-Security-Policy"]
        directives = {d.split()[0]: d for d in csp.split(";") if d.strip()}
        self.assertIn("'self'", directives["script-src"])
        self.assertNotIn("unsafe-inline", directives["script-src"])
        self.assertIn("font-src 'self'", csp)
        self.assertIn("default-src 'none'", csp)

    def test_health_reports_network_route_key(self):
        status, _, body = self.request("GET", "/api/health")
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertIn("network_route", data)
        self.assertIn(data["network_route"], (True, False, None))
        self.assertIn("build", data)
        self.assertIn("model", data)  # existing keys kept

    def test_driver_stream_final_has_no_envelope_or_path(self):
        status, headers, raw = self.request("POST", "/api/ask/stream", {
            "question": "Why has my driving range reduced over the last two weeks?",
            "vehicle": "synthetic", "role": "driver", "session_id": "ui-static-test"})
        self.assertEqual(status, 200)
        final = None
        for block in raw.decode("utf-8").split("\n\n"):
            kind, data = None, ""
            for line in block.split("\n"):
                if line.startswith("event: "):
                    kind = line[7:]
                elif line.startswith("data: "):
                    data += line[6:]
            if kind == "final":
                final = json.loads(data)
        self.assertIsNotNone(final, "no final event")
        self.assertEqual(final.get("role"), "driver")
        self.assertNotIn("envelope", final)
        self.assertNotIn("path", final)

    def test_stream_rejects_invalid_role(self):
        status, _, _ = self.request("POST", "/api/ask/stream", {
            "question": "x", "vehicle": "synthetic", "role": "hacker"})
        self.assertEqual(status, 400)

    def test_proofs_list_has_valid_statuses_and_no_contents(self):
        status, _, body = self.request("GET", "/api/proofs")
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertIsInstance(data["proofs"], list)
        names = [p["name"] for p in data["proofs"]]
        self.assertEqual(names, sorted(names))
        for p in data["proofs"]:
            self.assertIn(p["status"], {"PASS", "FAIL", "UNKNOWN"})
            self.assertEqual(set(p), {"name", "source", "status"})
            self.assertTrue(p["source"].endswith("_proof.txt"))

    def test_index_scripts_are_allow_listed_and_exist(self):
        with open(os.path.join(WEB, "index.html"), encoding="utf-8") as fh:
            html = fh.read()
        srcs = re.findall(r'<script\s[^>]*src="([^"]+)"', html)
        self.assertTrue(srcs)
        for src in srcs:
            self.assertTrue(src.startswith("/js/"), src)
            self.assertIsNotNone(server._static_asset(src), src)
            self.assertTrue(os.path.isfile(os.path.join(WEB, src.lstrip("/"))), src)

    def test_index_has_no_inline_handlers_or_inline_scripts(self):
        with open(os.path.join(WEB, "index.html"), encoding="utf-8") as fh:
            html = fh.read()
        self.assertIsNone(re.search(r"\son[a-z]+=", html))
        for tag in re.findall(r"<script\b[^>]*>", html):
            self.assertIn("src=", tag, tag)


if __name__ == "__main__":
    unittest.main()
