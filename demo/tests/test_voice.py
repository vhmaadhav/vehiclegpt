"""Unit tests for offline voice helpers and server /api/asr + /api/tts endpoints."""
from __future__ import annotations

import json
import math
import threading
import unittest
import urllib.error
import urllib.request

from demo import server, voice
from demo.tests import helpers


class VoiceHelperTests(unittest.TestCase):
    def test_split_sentences_preserves_decimals(self):
        text = "Battery temperature rose from 30.8 °C to 55.4 °C. Synthetic data: figures use logged samples."
        parts = voice.split_sentences(text)
        self.assertEqual(len(parts), 2)
        self.assertIn("30.8 °C", parts[0])
        self.assertIn("55.4 °C", parts[0])

    def test_normalize_for_speech_expands_units(self):
        out = voice.normalize_for_speech("Average range dropped by 112.9 km (R² 100%, 2.4 kW, 54 km/h, 30.8 °C).")
        self.assertIn("one hundred twelve point nine kilometers", out)
        self.assertIn("R squared", out)
        self.assertIn("one hundred percent", out)
        self.assertIn("two point four kilowatts", out)
        self.assertIn("fifty four kilometers per hour", out)
        self.assertIn("thirty point eight degrees Celsius", out)

    def test_wav_encode_decode_roundtrip_and_resample(self):
        sr_in = 44100
        samples = [0.4 * math.sin(2.0 * math.pi * 440.0 * i / sr_in) for i in range(4410)]
        wav_bytes = voice.encode_wav_pcm16(samples, sr_in)
        decoded, sr_out = voice.decode_wav_mono_float(wav_bytes, target_sr=16000)
        self.assertEqual(sr_out, 16000)
        self.assertAlmostEqual(len(decoded), 1600, delta=5)

    def test_decode_rejects_bad_wav(self):
        with self.assertRaises(ValueError):
            voice.decode_wav_mono_float(b"not a wav file at all" * 5)

    def test_normalize_asr_transcript_cleans_spoken_dates_and_terms(self):
        self.assertEqual(
            voice.normalize_asr_transcript("Between October three, twenty, twenty, six and October seven, twenty, twenty six?"),
            "Between October 3, 2026 and October 7, 2026?",
        )
        self.assertEqual(
            voice.normalize_asr_transcript("Drop between October 10, 2026 and October 20, 2020? Sixth,"),
            "Drop between October 10, 2026 and October 20, 2026,",
        )
        self.assertEqual(
            voice.normalize_asr_transcript("City vs highway from October 12026 to October 1420, 26th?"),
            "City vs highway from October 12026 to October 14, 2026?",
        )
        self.assertEqual(
            voice.normalize_asr_transcript("show all A D A S driver take over events on October twenty three"),
            "show all ADAS driver takeover events on October 23",
        )

    def test_split_clauses_keeps_decimals_and_splits_long_clauses(self):
        text = "Average battery temperature was 34.8 °C; peak reached 51.2 °C, and zero warnings occurred."
        clauses = voice.split_clauses(text)
        self.assertGreaterEqual(len(clauses), 2)
        self.assertIn("34.8 °C", clauses[0])

    def test_speculative_voice_runner_hit_miss_and_streaming_tts_ttfa(self):
        import time

        calls = []

        def fake_ask(q: str) -> dict:
            calls.append(q)
            time.sleep(0.06)
            return {"spoken": "Average battery temperature was 34.8 °C; peak reached 51.2 °C on October 5."}

        def fake_tts_stream(text: str):
            clauses = voice.split_clauses(text)
            for idx, c in enumerate(clauses):
                time.sleep(0.02)
                yield idx, c, b"RIFF" + bytes([idx]) * 40, {"clause_idx": idx}

        runner = voice.SpeculativeVoiceRunner(fake_ask, tts_stream_fn=fake_tts_stream, stable_ms=200.0)
        try:
            # Case 1: stable partial matches final -> speculative hit, zero wasted compute, TTFA < full E2E
            r_hit = runner.run_utterance(
                partials=[
                    (0.0, "average battery"),
                    (200.0, "average battery temperature on October 5"),
                    (450.0, "average battery temperature on October 5"),
                ],
                final_text="average battery temperature on October 5",
            )
            self.assertTrue(r_hit["speculative_started"])
            self.assertTrue(r_hit["speculative_hit"])
            self.assertFalse(r_hit["wasted_compute"])
            self.assertGreaterEqual(r_hit["n_tts_clauses"], 2)
            self.assertLess(r_hit["ttfa_ms"], r_hit["full_post_final_e2e_ms"])

            # Case 2: final diverges from stable partial -> cancels and reruns, counts wasted compute
            r_miss = runner.run_utterance(
                partials=[
                    (0.0, "average battery temperature on October 5"),
                    (250.0, "average battery temperature on October 5"),
                ],
                final_text="average battery temperature on October 7",
            )
            self.assertTrue(r_miss["speculative_started"])
            self.assertFalse(r_miss["speculative_hit"])
            self.assertTrue(r_miss["wasted_compute"])
            self.assertEqual(runner.wasted_compute_rate, 0.5)
        finally:
            runner.close()

    def test_catalogue_hotwords_rescoring_and_presynth_prefix_cache(self):
        hw = voice.build_catalogue_hotwords()
        hw_joined = "\n".join(hw)
        for required in ("REGEN", "S O C", "D T C", "OVERHEATING", "DISENGAGEMENT", "BATAO",
                         "SUSPENSION :2.2", "FAULT CODES :2.5", "THERMAL :1.6", "COOLING :1.8"):
            self.assertIn(required, hw_joined)

        best, meta = voice.rescore_asr_hypotheses([
            "uh what was the thing",
            "average battery temperature from 2026-10-02 to 2026-10-06",
        ])
        self.assertIn("battery temperature", best)
        self.assertTrue(meta["switched_from_top1"])
        self.assertEqual(meta["best_idx"], 1)

        earcon = voice.generate_ack_earcon_wav()
        samples, sr = voice.decode_wav_mono_float(earcon, target_sr=22050)
        self.assertEqual(sr, 22050)
        self.assertGreater(len(samples), 1000)

        with self.assertRaises(ValueError):
            voice.PreSynthPrefixCache(prefixes={"bad": "Battery is 48 degrees"})

        cache = voice.PreSynthPrefixCache(
            tts_synth_fn=lambda txt: (voice.encode_wav_pcm16([0.0] * 4000, 22050), {"audio_s": 0.9})
        )
        hit = cache.get_prefix("signal_daily_mean")
        self.assertIsNotNone(hit)
        self.assertGreater(len(hit[0]), 44)


class VoiceServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        cls.httpd = server.make_server(cls.db, None, port=0, voice=None)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        helpers.cleanup()

    def post(self, path, raw: bytes, ctype: str = "application/json"):
        req = urllib.request.Request(
            self.base + path, data=raw, headers={"Content-Type": ctype}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            try:
                return exc.code, exc.read()
            finally:
                exc.close()

    def test_health_reports_voice_flags(self):
        with urllib.request.urlopen(self.base + "/api/health", timeout=5) as resp:
            data = json.loads(resp.read())
        self.assertEqual(data["voice"], {"asr": False, "tts": False})

    def test_asr_and_tts_return_503_when_disabled(self):
        code_asr, _ = self.post("/api/asr", b"RIFF" + b"\x00" * 60, "audio/wav")
        self.assertEqual(code_asr, 503)
        code_tts, _ = self.post("/api/tts", json.dumps({"text": "Hello"}).encode())
        self.assertEqual(code_tts, 503)

    def test_tts_rejects_bad_json_and_oversized_text(self):
        code_bad, _ = self.post("/api/tts", b"{bad")
        self.assertEqual(code_bad, 400)
        code_long, _ = self.post("/api/tts", json.dumps({"text": "x" * 700}).encode())
        self.assertEqual(code_long, 400)


if __name__ == "__main__":
    unittest.main()
