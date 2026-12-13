"""Model-first is the default pipeline path; VGPT_MODE=rules keeps the old pipeline; SSE streams the
answer. The llama-server is replaced by a scripted model (demo.agent.backend.LlamaAgentModel)."""
from __future__ import annotations

import http.server
import json
import os
import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock

from demo import pipeline as pl
from demo import server
from demo.agent import loop as L
from demo.tests import helpers
from demo.tests.test_agent_loop import BATTERY_CALL, ScriptedModel

Q_OK = "battery temperature between 2026-10-03 and 2026-10-07"


class StubLlm:
    """Stands in for LlamaClient: the scripted model below does the real work."""
    base = "http://stub"
    timeout = 1.0

    def warm(self):
        return True

    def healthy(self, ttl=5.0):
        return True


class PipelineModeTests(unittest.TestCase):
    # These tests script the legacy JSON CALL loop (ScriptedModel.call). The fast CALL is the shipped default
    # now, so they pin VGPT_FAST_CALL=0; the shipped stack is covered in tests/test_v4_1_demo_parity.py.
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        cls._fast_env = mock.patch.dict(os.environ, {"VGPT_FAST_CALL": "0"})
        cls._fast_env.start()

    @classmethod
    def tearDownClass(cls):
        cls._fast_env.stop()
        helpers.cleanup()

    def make(self, mode=None, calls=(BATTERY_CALL,), answer=None):
        saved = os.environ.get("VGPT_MODE")
        if mode is None:
            os.environ.pop("VGPT_MODE", None)
        else:
            os.environ["VGPT_MODE"] = mode
        try:
            model = ScriptedModel(list(calls)) if answer is None else ScriptedModel(list(calls), answer=answer)
            self.model = model
            patcher = mock.patch("demo.agent.backend.LlamaAgentModel", lambda llm: model)
            patcher.start()
            self.addCleanup(patcher.stop)
            p = pl.Pipeline(self.db, llm=StubLlm())
        finally:
            if saved is None:
                os.environ.pop("VGPT_MODE", None)
            else:
                os.environ["VGPT_MODE"] = saved
        self.addCleanup(lambda: p._agent_loop and p._agent_loop.close())
        return p

    def test_model_first_is_the_default(self):
        p = self.make()
        self.assertEqual(p.mode, "model")
        out = p.ask(Q_OK, "synthetic")
        self.assertEqual(out["mode"], "model")
        self.assertEqual(out["path"]["kind"], "model")
        self.assertEqual(out["family"], "signal_daily_mean")
        self.assertIn("2026-10-03", out["spoken"])
        self.assertIn("CALL", out["path"]["call"])
        self.assertEqual(out["spoken"], out["answer"])

    def test_rules_mode_keeps_the_old_pipeline_and_never_calls_the_model(self):
        p = self.make(mode="rules")
        self.assertEqual(p.mode, "rules")
        out = p.ask(Q_OK, "synthetic")
        self.assertNotIn("mode", out)
        self.assertNotEqual(out["path"].get("kind"), "model")
        self.assertEqual(self.model.call_messages, [])

    def test_question_without_dates_is_asked_not_defaulted(self):
        p = self.make()
        out = p.ask("What is the battery temperature?", "synthetic")
        self.assertEqual(out["mode"], "refused")
        self.assertIn("Which dates", out["spoken"])
        self.assertEqual(self.model.call_messages, [])

    def test_a_vin_in_the_question_is_pseudonymised_before_the_model_and_the_answer(self):
        saved = os.environ.get("VEHICLEGPT_DEVICE_KEY")
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        os.environ["VEHICLEGPT_DEVICE_KEY"] = os.path.join(tmp.name, "k")
        self.addCleanup(tmp.cleanup)
        self.addCleanup(lambda: os.environ.pop("VEHICLEGPT_DEVICE_KEY", None) if saved is None
                        else os.environ.__setitem__("VEHICLEGPT_DEVICE_KEY", saved))
        vin = "5YJ3E1EA7KF317000"
        p = self.make()
        out = p.ask(f"battery temperature for {vin} between 2026-10-03 and 2026-10-07", "synthetic")
        blob = json.dumps(out, ensure_ascii=False)
        self.assertNotIn(vin, blob)
        text = "\n".join(m["content"] for msgs in self.model.call_messages for m in msgs)
        self.assertNotIn(vin, text)


class SseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        saved = os.environ.get("VGPT_MODE")
        os.environ.pop("VGPT_MODE", None)
        cls._fast_env = mock.patch.dict(os.environ, {"VGPT_FAST_CALL": "0"})  # legacy JSON CALL (see PipelineModeTests)
        cls._fast_env.start()
        cls.model = ScriptedModel([BATTERY_CALL])
        cls.patch = mock.patch("demo.agent.backend.LlamaAgentModel", lambda llm: cls.model)
        cls.patch.start()
        cls.pipeline = pl.Pipeline(cls.db, llm=StubLlm())
        if saved is not None:
            os.environ["VGPT_MODE"] = saved
        handler = server.make_handler(cls.pipeline, cls.db)
        cls.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.patch.stop()
        cls._fast_env.stop()
        if cls.pipeline._agent_loop:
            cls.pipeline._agent_loop.close()
        helpers.cleanup()

    def test_stream_sends_card_call_facts_tokens_then_final(self):
        body = json.dumps({"question": Q_OK, "vehicle": "synthetic"}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/api/ask/stream", data=body,
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.assertTrue(resp.headers["Content-Type"].startswith("text/event-stream"))
            raw = resp.read().decode("utf-8")
        events = []
        for block in raw.split("\n\n"):
            kind = None
            data = ""
            for line in block.split("\n"):
                if line.startswith("event: "):
                    kind = line[7:]
                elif line.startswith("data: "):
                    data += line[6:]
            if kind:
                events.append((kind, json.loads(data)))
        kinds = [k for k, _ in events]
        self.assertIn("card", kinds)
        self.assertIn("call", kinds)
        self.assertIn("facts", kinds)
        self.assertIn("token", kinds)
        self.assertEqual(kinds.count("final"), 1, f"expected exactly one final SSE event, got {kinds}")
        self.assertEqual(kinds[-1], "final")
        self.assertIsNotNone([d for k, d in events if k == "card"][0]["card"])
        final = events[-1][1]
        self.assertEqual(final["mode"], "model")
        streamed = "".join(d["text"] for k, d in events if k == "token")
        self.assertEqual(streamed.strip(), final["spoken"].strip())

    def test_bad_request_is_refused_before_the_stream_starts(self):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/api/ask/stream", data=b"{bad",
                                     headers={"Content-Type": "application/json"}, method="POST")
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(cm.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
