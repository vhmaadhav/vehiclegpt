"""Voice path of issue #3: per-request ASR confidence (feature-detected, never text-heuristic), the /api/ask
ASR fields (validated), and the ASR gate that runs before the L3 router and the LLM. Typed input is never gated.
The model and the router are stubs (demo/tests/test_v4_1_stack.py); no sherpa-onnx is needed."""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock

from demo import pipeline as pl
from demo import server, voice
from demo.agent import clarify
from demo.tests import helpers
from demo.tests.test_v4_1_stack import BYPASS_CALL, FakeRouter, StubModel, _decision, _loop

REF = dt.date(2026, 10, 21)
Q_BATTERY = "battery temperature on 2026-10-05"


class _Result:
    """A fake sherpa-onnx recognizer result (ys_log_probs = the 2.0.3 attribute, ys_probs = fallback)."""

    def __init__(self, text: str = "", ys_probs=None, ys_log_probs=None):
        self.text = text
        if ys_probs is not None:
            self.ys_probs = ys_probs
        if ys_log_probs is not None:
            self.ys_log_probs = ys_log_probs


class _Stream:
    def __init__(self, result):
        self.result = result

    def accept_waveform(self, sr, samples):
        self.samples = len(samples)


class _FakeRecognizer:
    def __init__(self, result):
        self._result = result

    def create_stream(self):
        return _Stream(self._result)

    def decode_stream(self, stream):
        return None


def _wav() -> bytes:
    return voice.encode_wav_pcm16([0.0] * 1600, 16000)


class ConfidenceFeatureDetectTests(unittest.TestCase):
    def test_token_logprobs_give_the_geometric_mean_probability(self):
        conf, src = voice.asr_confidence_from_result(_Result("x", ys_probs=[-0.1, -0.3]))
        self.assertEqual(conf, round(math.exp(-0.2), 6))
        self.assertEqual(src, "sherpa_onnx.result.ys_probs.geomean_token_prob")

    def test_ys_log_probs_is_read_first_and_names_itself_in_the_source(self):
        # sherpa-onnx 2.0.3 (verified live on the Pi 5) exposes ys_log_probs, not ys_probs
        conf, src = voice.asr_confidence_from_result(_Result("x", ys_log_probs=[-0.1, -0.3]))
        self.assertEqual(conf, round(math.exp(-0.2), 6))
        self.assertEqual(src, "sherpa_onnx.result.ys_log_probs.geomean_token_prob")

    def test_ys_log_probs_wins_when_both_attributes_exist(self):
        r = _Result("x", ys_probs=[-0.1], ys_log_probs=[-0.9])
        conf, src = voice.asr_confidence_from_result(r)
        self.assertEqual(conf, round(math.exp(-0.9), 6))
        self.assertEqual(src, "sherpa_onnx.result.ys_log_probs.geomean_token_prob")

    def test_bad_ys_log_probs_falls_back_to_usable_ys_probs(self):
        r = _Result("x", ys_probs=[-0.2, -0.2], ys_log_probs=[0.9, 0.8])  # positive: not log-probs
        conf, src = voice.asr_confidence_from_result(r)
        self.assertEqual(conf, round(math.exp(-0.2), 6))
        self.assertEqual(src, "sherpa_onnx.result.ys_probs.geomean_token_prob")

    def test_ys_log_probs_only_invalid_values_give_none(self):
        self.assertEqual(voice.asr_confidence_from_result(_Result("x", ys_log_probs=[0.9, 0.8])), (None, None))
        self.assertEqual(voice.asr_confidence_from_result(_Result("x", ys_log_probs=[])), (None, None))
        self.assertEqual(voice.asr_confidence_from_result(_Result("x", ys_log_probs=["nan"])), (None, None))

    def test_result_without_the_attribute_gives_none_not_a_text_guess(self):
        self.assertEqual(voice.asr_confidence_from_result(_Result("battery temperature")), (None, None))
        fields = voice.asr_result_fields("battery temperature", _Result("battery temperature"))
        self.assertIsNone(fields["asr_confidence"])
        self.assertIsNone(fields["asr_confidence_source"])
        self.assertIsInstance(fields["asr_parseable"], bool)

    def test_values_that_are_not_log_probabilities_are_not_used(self):
        self.assertEqual(voice.asr_confidence_from_result(_Result("x", ys_probs=[0.9, 0.8])), (None, None))
        self.assertEqual(voice.asr_confidence_from_result(_Result("x", ys_probs=[])), (None, None))
        self.assertEqual(voice.asr_confidence_from_result(_Result("x", ys_probs=["nan"])), (None, None))

    def test_moonshine_transcribe_returns_the_fields(self):
        eng = voice.MoonshineASR.__new__(voice.MoonshineASR)
        eng._rec = _FakeRecognizer(_Result("battery temperature on 2026-10-05", ys_probs=[-0.5]))
        eng._lock = threading.Lock()
        out = eng.transcribe_wav(_wav())
        self.assertEqual(out["asr_confidence"], round(math.exp(-0.5), 6))
        self.assertEqual(out["asr_confidence_source"], "sherpa_onnx.result.ys_probs.geomean_token_prob")
        self.assertIsInstance(out["asr_parseable"], bool)

    def test_zipformer_transcribe_without_probs_reports_none(self):
        eng = voice.ZipformerASR.__new__(voice.ZipformerASR)
        eng._rec = _FakeRecognizer(_Result("battery temperature on 2026-10-05"))
        eng._vad = None
        eng._lock = threading.Lock()
        out = eng.transcribe_wav(_wav())
        self.assertIsNone(out["asr_confidence"])
        self.assertIsNone(out["asr_confidence_source"])
        self.assertIs(type(out["asr_parseable"]), bool)
        self.assertEqual(out["text"], "battery temperature on 2026-10-05")


class GatePayloadTests(unittest.TestCase):
    def test_low_confidence_voice_is_gated_and_echoes_the_transcript(self):
        with mock.patch.dict(os.environ, {"VGPT_ASR_THRESHOLD": "0.5"}):
            p = clarify.asr_gate_payload(Q_BATTERY, input_mode="voice", asr_confidence=0.2, asr_parseable=True)
        self.assertEqual(p["reason"], "low_asr_confidence")
        self.assertIn("I didn't catch that clearly", p["message"])
        self.assertIn(Q_BATTERY, p["message"])

    def test_equal_to_threshold_is_not_gated(self):
        with mock.patch.dict(os.environ, {"VGPT_ASR_THRESHOLD": "0.5"}):
            self.assertIsNone(clarify.asr_gate_payload(Q_BATTERY, input_mode="voice", asr_confidence=0.5))

    def test_threshold_unset_means_the_gate_is_off(self):
        with mock.patch.dict(os.environ, {}):
            os.environ.pop("VGPT_ASR_THRESHOLD", None)
            self.assertIsNone(clarify.asr_gate_payload(Q_BATTERY, input_mode="voice", asr_confidence=0.0))

    def test_no_confidence_from_the_engine_means_no_gate(self):
        with mock.patch.dict(os.environ, {"VGPT_ASR_THRESHOLD": "0.5"}):
            os.environ.pop("VGPT_ASR_CONFIDENCE", None)
            self.assertIsNone(clarify.asr_gate_payload(Q_BATTERY, input_mode="voice", asr_confidence=None))

    def test_typed_input_is_never_gated(self):
        with mock.patch.dict(os.environ, {"VGPT_ASR_THRESHOLD": "0.5", "VGPT_ASR_CONFIDENCE": "0.1"}):
            self.assertIsNone(clarify.asr_gate_payload(Q_BATTERY, input_mode="text", asr_confidence=0.1))
            self.assertEqual(clarify.asr_gate_inputs("text", 0.1), (None, None))

    def test_safety_intents_are_not_gated(self):
        with mock.patch.dict(os.environ, {"VGPT_ASR_THRESHOLD": "0.5"}):
            self.assertIsNone(clarify.asr_gate_payload(
                "Why did the ADAS disengage on 2026-10-05?", input_mode="voice", asr_confidence=0.1))


class AskFieldValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        cls.httpd = server.make_server(cls.db, None, port=0)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        helpers.cleanup()

    def post(self, body: dict, path: str = "/api/ask"):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            try:
                return exc.code, json.loads(exc.read() or b"{}")
            finally:
                exc.close()

    def test_bad_asr_fields_are_refused(self):
        for bad in ({"input_mode": "speech"}, {"asr_confidence": 1.5}, {"asr_confidence": -0.1},
                    {"asr_confidence": "0.9"}, {"asr_confidence": True}, {"asr_parseable": "yes"}):
            with self.subTest(bad=bad):
                st, body = self.post({"question": "battery temperature on 2026-10-05", "vehicle": "synthetic", **bad})
                self.assertEqual(st, 400)
                self.assertIn("error", body)

    def test_valid_voice_fields_are_accepted_and_echoed(self):
        with mock.patch.dict(os.environ, {"VGPT_ASR_THRESHOLD": "0.5"}):
            st, body = self.post({"question": "battery temperature on 2026-10-05", "vehicle": "synthetic",
                                  "input_mode": "voice", "asr_confidence": 0.2, "asr_parseable": True})
        self.assertEqual(st, 200)
        self.assertEqual(body.get("input_mode"), "voice")
        self.assertEqual(body["asr"], {"asr_confidence": 0.2, "asr_parseable": True})

    def test_typed_request_has_no_voice_fields_in_the_answer(self):
        st, body = self.post({"question": "battery temperature on 2026-10-05", "vehicle": "synthetic"})
        self.assertEqual(st, 200)
        self.assertNotIn("input_mode", body)

    def test_stream_endpoint_validates_too(self):
        st, body = self.post({"question": "battery temperature on 2026-10-05", "vehicle": "synthetic",
                              "asr_confidence": 3}, path="/api/ask/stream")
        self.assertEqual(st, 400)


class VoiceGateRouteTests(unittest.TestCase):
    """The pipeline with the stub router and the stub model: the gate and the L3 bypass."""

    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()

    @classmethod
    def tearDownClass(cls):
        helpers.cleanup()

    def _pipeline(self, model, router):
        class Llm:
            base = "http://stub"
            timeout = 1.0

            def healthy(self, ttl=5.0):
                return True

        for p in (mock.patch.object(pl.Pipeline, "_agent_model", lambda self: model),
                  mock.patch.object(pl.Pipeline, "_get_fast_router", lambda self: router)):
            p.start()
            self.addCleanup(p.stop)
        return pl.Pipeline(self.db, llm=Llm())

    def _ask(self, pipe, question, **voice):
        return pipe.ask(question, "synthetic", reference_time=dt.datetime(2026, 10, 21), **voice)

    def test_low_confidence_voice_is_clarified_with_no_router_and_no_llm(self):
        model, router = StubModel(), FakeRouter(_decision(True))
        pipe = self._pipeline(model, router)
        with mock.patch.dict(os.environ, {"VGPT_ASR_THRESHOLD": "0.5"}):
            out = self._ask(pipe, Q_BATTERY, input_mode="voice", asr_confidence=0.2, asr_parseable=True)
        self.assertEqual(model.calls, 0)
        self.assertEqual(router.asked, [])
        self.assertEqual(out["mode"], "clarify")
        self.assertEqual(out["layer"], "rules")
        self.assertEqual(out["safety_status"], {"kind": "clarify", "reason": "low_asr_confidence"})
        self.assertIsNone(out["router"])
        self.assertIsNone(out["timings"]["router_ms"])
        self.assertIn(Q_BATTERY, out["spoken"])
        self.assertEqual(out["asr"], {"asr_confidence": 0.2, "asr_parseable": True})

    def test_high_confidence_routine_voice_bypasses_the_llm(self):
        model, router = StubModel(), FakeRouter(_decision(True))
        pipe = self._pipeline(model, router)
        with mock.patch.dict(os.environ, {"VGPT_ASR_THRESHOLD": "0.5"}):
            out = self._ask(pipe, Q_BATTERY, input_mode="voice", asr_confidence=0.93, asr_parseable=True)
        self.assertEqual(model.calls, 0, "routine voice query must not call the LLM")
        self.assertEqual(out["layer"], "L3_fast_path")
        self.assertEqual(out["mode"], "model")
        self.assertEqual(out["router"]["pred_call"], BYPASS_CALL)
        self.assertIsInstance(out["timings"]["router_ms"], float)
        self.assertEqual(out["safety_status"], {"kind": "grounded", "reason": None})

    def test_typed_input_is_unaffected_by_the_gate_and_env_confidence(self):
        model, router = StubModel(), FakeRouter(_decision(True))
        pipe = self._pipeline(model, router)
        with mock.patch.dict(os.environ, {"VGPT_ASR_THRESHOLD": "0.5", "VGPT_ASR_CONFIDENCE": "0.1"}):
            out = self._ask(pipe, Q_BATTERY)
        self.assertEqual(out["layer"], "L3_fast_path")
        self.assertEqual(model.calls, 0)
        self.assertNotIn("input_mode", out)

    def test_gate_is_off_when_the_threshold_is_unset(self):
        model, router = StubModel(), FakeRouter(_decision(True))
        pipe = self._pipeline(model, router)
        with mock.patch.dict(os.environ, {}):
            os.environ.pop("VGPT_ASR_THRESHOLD", None)
            out = self._ask(pipe, Q_BATTERY, input_mode="voice", asr_confidence=0.01)
        self.assertEqual(out["layer"], "L3_fast_path")

    def test_loop_level_gate_runs_before_the_router(self):
        model = StubModel()
        router = FakeRouter(_decision(True))
        loop, runner = _loop(model, self.db, router=router)
        with mock.patch.dict(os.environ, {"VGPT_ASR_THRESHOLD": "0.5"}):
            res = loop.ask(Q_BATTERY, input_mode="voice", asr_confidence=0.1, asr_parseable=False)
        self.assertEqual(res.path, "clarify")
        self.assertEqual(res.clarify["reason"], "low_asr_confidence")
        self.assertEqual(router.asked, [])
        self.assertEqual(model.calls, 0)
        self.assertEqual(runner.runs, 0)


class RowRunnerIntegrationTests(unittest.TestCase):
    """The harness row runner with stub ASR/TTS over the real pipeline and stub model: one routine row."""

    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()

    @classmethod
    def tearDownClass(cls):
        helpers.cleanup()

    def test_routine_row_is_an_l3_bypass_with_the_stage_fields(self):
        from bench import eval_voice_human_pi5 as harness

        class FakeASR:
            def transcribe_wav(self, wav_bytes):
                return {"text": Q_BATTERY, "asr_ms": 3.0, "asr_confidence": 0.9,
                        "asr_confidence_source": "test", "asr_parseable": True}

        class FakeTTS:
            def stream_tts_clauses(self, text):
                yield 0, text, b"", {}

        model, router = StubModel(), FakeRouter(_decision(True))

        class Llm:
            base = "http://stub"
            timeout = 1.0

            def healthy(self, ttl=5.0):
                return True

        with mock.patch.object(pl.Pipeline, "_agent_model", lambda self: model), \
                mock.patch.object(pl.Pipeline, "_get_fast_router", lambda self: router), \
                mock.patch.dict(os.environ, {"VGPT_ASR_THRESHOLD": "0.5"}):
            pipe = pl.Pipeline(self.db, llm=Llm())
            row = {"utterance_id": "t1", "speaker_id": "s", "accent": "indian_english", "noise_condition": "hvac",
                   "category": "routine", "reference_transcript": Q_BATTERY,
                   "gold_call": 'CALL {"tool": "signal_daily_mean", "args": {"signal": "battery_temp_c", '
                                '"start_day": "2026-10-05", "end_day": "2026-10-05"}}'}
            rec = harness.run_row(row, _wav(), asr=FakeASR(), pipeline=pipe, tts=FakeTTS(), vehicle="synthetic")
        self.assertEqual(model.calls, 0)
        self.assertEqual(rec["layer"], "L3_fast_path")
        self.assertTrue(rec["exact_match"], rec)
        self.assertFalse(rec["silent_wrong"])
        self.assertEqual(rec["wer"], 0.0)
        self.assertIsNotNone(rec["cumulative_to_first_audio_ms"])
        for key in ("asr_wall_ms", "pipeline_wall_ms", "tts_first_audio_ms", "router_ms", "llm_call_ms"):
            self.assertIn(key, rec)


if __name__ == "__main__":
    unittest.main()
