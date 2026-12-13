"""Step-2 weak-slice fixes: fast_call minutes default, augmentation generator invariants."""
from __future__ import annotations

import json
import subprocess
import sys
import unittest

ROOT = __file__.rsplit("/tests/", 1)[0]
sys.path.insert(0, ROOT)

from demo.agent import fast_call as fc  # noqa: E402


class MinutesNoDefaultTest(unittest.TestCase):
    """parse_fast_call must refuse (raise) when the pre-trigger minutes are absent.

    The old behaviour silently defaulted minutes_before=15, which produced wrong windows
    for technician phrasings that name the pre-trigger window in a form the regex missed.
    """

    def _run(self, question: str):
        return fc.parse_fast_call(
            "signal_before_event ADAS_DISENGAGE speed_kmh",
            ["2026-10-18"], question)

    def test_digits_minutes_parsed(self):
        tool, args, _ = self._run("average speed 15 minutes before the first takeover on 2026-10-18")
        self.assertEqual(args["minutes_before"], 15)

    def test_missing_minutes_raises(self):
        with self.assertRaises(ValueError):
            self._run("average speed before the first takeover on 2026-10-18")

    def test_out_of_range_clamps_to_240(self):
        tool, args, _ = self._run("average speed 400 minutes before the first takeover on 2026-10-18")
        self.assertEqual(args["minutes_before"], 240)

    def test_missing_minutes_renders_clarifying_question_not_500(self):
        """End-to-end proof: parse_fast_call ValueError renders a clarifying response (HTTP 200), never 500."""
        import os
        import tempfile
        import threading
        import urllib.request
        from unittest import mock

        from demo import server as srv
        from demo import store as store_mod

        class _StubFastLLM:
            base = "http://stub"
            timeout = 1.0

            def healthy(self, ttl=5.0):
                return True

        class _StubFastModel:
            last_completion_probs = []

            def call(self, messages, grammar, max_tokens):
                return "signal_before_event ADAS_DISENGAGE speed_kmh"

            def stream(self, messages, max_tokens):
                yield ""

        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "clarify_min.sqlite")
            audit_path = os.path.join(tmp, "audit.jsonl")
            store_mod.build_store(db_path)
            with mock.patch("demo.agent.backend.LlamaAgentModel", lambda llm: _StubFastModel()), \
                    mock.patch.dict(os.environ, {"VGPT_MODE": "model", "VGPT_FAST_CALL": "1",
                                                 "VGPT_CALL_GUARD": "off", "VGPT_WARM": "0"}):
                httpd = srv.make_server(
                    db_path,
                    llm_url=None,
                    host="127.0.0.1",
                    port=0,
                    voice=None,
                    enable_live=False,
                    audit_log_path=audit_path,
                )
                # Inject stub LLM into server pipeline directly via Pipeline test + HTTP /api/ask
                base = f"http://127.0.0.1:{httpd.server_address[1]}"
                th = threading.Thread(target=httpd.serve_forever, daemon=True)
                th.start()
                try:
                    with urllib.request.urlopen(f"{base}/api/health", timeout=5) as r:
                        csrf = json.loads(r.read().decode("utf-8"))["csrf_token"]
                    # 1. Pipeline fast_call path with stub model returning signal_before_event without minutes
                    from demo import pipeline as pl
                    pipe = pl.Pipeline(db_path, llm=_StubFastLLM())
                    out = pipe.ask("average speed before the first takeover on 2026-10-18", "synthetic")
                    self.assertIn("minutes", out.get("spoken", "").lower())
                    # The shipped stack's L2 asks for the minutes (CLARIFY minutes_before) instead of the old
                    # invalid-CALL fallback to the rules route, which named an example window.
                    self.assertEqual(out.get("mode"), "clarify")
                    self.assertIn("how many minutes before the event", out.get("spoken", "").lower())

                    # 2. HTTP /api/ask returns HTTP 200 (never 500) with clarifying prompt
                    req = urllib.request.Request(
                        f"{base}/api/ask",
                        data=json.dumps({
                            "question": "average speed before the first takeover on 2026-10-18",
                            "vehicle": "synthetic",
                            "role": "engineer",
                        }).encode("utf-8"),
                        headers={
                            "Content-Type": "application/json",
                            "Origin": base,
                            "X-VehicleGPT-CSRF": csrf,
                        },
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5) as r:
                        self.assertEqual(r.status, 200)
                        body = json.loads(r.read().decode("utf-8"))
                    self.assertIn("minutes", body.get("spoken", "").lower())
                    self.assertNotIn("error", body)
                finally:
                    httpd.shutdown()
                    httpd.server_close()
                    th.join(timeout=2)


class GeneratorInvariantsTest(unittest.TestCase):
    """The augmentation generator must be runnable and self-verifying (no held-out reads)."""

    def test_generator_runs_and_verifies(self):
        import tempfile
        import os
        with tempfile.TemporaryDirectory() as tmp:
            r = subprocess.run(
                [sys.executable, os.path.join(ROOT, "train", "build_weak_slice_aug.py"),
                 "--out-dir", tmp],
                capture_output=True, text=True, check=True)
            stats = json.loads(r.stdout)
            self.assertGreaterEqual(stats["verified_kept"], 1000)
            self.assertEqual(stats["generated"] - stats["verified_kept"],
                             sum(v for k, v in stats["dropped"].items() if k != "_examples"))
            # train/dev disjointness
            with open(os.path.join(tmp, "aug_train_items.jsonl"), encoding="utf-8") as fh:
                tr = {json.loads(l)["id"] for l in fh}
            with open(os.path.join(tmp, "aug_dev_items.jsonl"), encoding="utf-8") as fh:
                dv = {json.loads(l)["id"] for l in fh}
            self.assertFalse(tr & dv)
            # all three weak slices present in both splits
            for vtype in ("technician", "hinglish", "distractor"):
                self.assertIn(vtype, stats["train_by_vtype"])
                self.assertIn(vtype, stats["dev_by_vtype"])


if __name__ == "__main__":
    unittest.main()
