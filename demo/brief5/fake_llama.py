"""A stand-in llama-server for dry runs: /health, /apply-template and /completion over HTTP.

It answers the enum heads of the demo's grammar-constrained calls (signal and event type) with
the test suite's own fake, demo/tests/test_pipeline.py reply_by_head, and an empty reply otherwise. Used only by demo/run_brief5.sh --dry; it never serves the Pi run.

    python3 -m demo.brief5.fake_llama --port 8099
"""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def reply(prompt: str, grammar: str) -> str:
    """The test suite's own fake (demo/tests/test_pipeline.py reply_by_head) for the enum heads.

    Any other prompt gets an empty reply, so the pipeline's rules path answers instead."""
    from demo.tests.test_pipeline import reply_by_head
    try:
        return reply_by_head(prompt, grammar)
    except AssertionError:
        return ""


class _Handler(BaseHTTPRequestHandler):
    server_version = "FakeLlama/1"

    def log_message(self, fmt, *args):
        return

    def _send(self, obj, code=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send({"status": "ok"})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0") or 0)
        body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        if self.path == "/apply-template":
            text = "\n".join(str(m.get("content", "")) for m in body.get("messages", []))
            self._send({"prompt": text[-400:] + "\n"})
        elif self.path == "/completion":
            self._send({"content": reply(body.get("prompt", ""), body.get("grammar", "")), "timings": {}})
        else:
            self._send({"error": "not found"}, 404)


def make_server(port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), _Handler)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8099)
    args = ap.parse_args(argv)
    make_server(args.port).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
