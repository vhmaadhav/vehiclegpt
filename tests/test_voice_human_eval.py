"""Human-voice eval harness (bench/eval_voice_human_pi5.py): the metric helpers, manifest validation, and the
dry-run end to end in a temporary folder. The dry run needs no models and no audio content."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from bench import eval_voice_human_pi5 as h

ROOT = Path(__file__).resolve().parents[1]
GOLD_SIGNAL = ('CALL {"tool": "signal_daily_mean", "args": {"signal": "range_km", '
               '"start_day": "2026-10-07", "end_day": "2026-10-12"}}')


class MetricTests(unittest.TestCase):
    def test_wer_counts_word_edits_over_the_reference(self):
        self.assertEqual(h.wer("battery temperature on October 5", "battery temperature on October 5"), 0.0)
        self.assertEqual(h.wer("battery temperature", "battery temprature"), 0.5)
        self.assertIsNone(h.wer("", "anything"))

    def test_exact_match_is_the_fast_call_slot_comparison(self):
        actual = 'CALL {"tool": "signal_daily_mean", "args": {"signal": "range_km", "start_day": "2026-10-07", ' \
                 '"end_day": "2026-10-12", "extra": 1}}'
        self.assertTrue(h.exact_match(GOLD_SIGNAL, actual))          # extra arguments are allowed
        self.assertFalse(h.exact_match(GOLD_SIGNAL, GOLD_SIGNAL.replace("range_km", "soc_pct")))
        self.assertFalse(h.exact_match(GOLD_SIGNAL, None))
        self.assertTrue(h.exact_match("ABSTAIN unsupported_signal", "ABSTAIN  unsupported_signal"))
        self.assertFalse(h.exact_match("ABSTAIN unsupported_signal", "CLARIFY date_window"))

    def test_quantile_and_wilson(self):
        self.assertEqual(h.quantile([1000.0, 2000.0, 3000.0], 0.5), 2000.0)
        self.assertIsNone(h.quantile([], 0.5))
        lo, hi = h.wilson95(20, 20)
        self.assertLess(lo, 1.0)
        self.assertEqual(hi, 1.0)
        self.assertEqual(h.wilson95(0, 0), [0.0, 0.0])

    def test_tts_failure_is_recorded_and_the_run_continues(self):
        import tempfile

        class ASR:
            def transcribe_wav(self, wav_bytes):
                return {"text": "range between October 7 and 12", "asr_ms": 1.0, "asr_confidence": None,
                        "asr_confidence_source": None, "asr_parseable": True}

        class Pipe:
            def ask(self, question, vehicle, **kw):
                return {"mode": "clarify", "layer": "L0_L2_llm", "model_call": "ABSTAIN unsupported_signal",
                        "spoken": "x", "timings": {}, "model_timings": {}}

        class BadTTS:
            def stream_tts_clauses(self, text):
                raise RuntimeError("no voice")
                yield  # pragma: no cover

        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "u1.wav").write_bytes(b"RIFF")
            row = {"wav": "u1.wav", "utterance_id": "u1", "speaker_id": "s1", "accent": "us",
                   "noise_condition": "quiet", "reference_transcript": "range between October 7 and 12",
                   "gold_call": "ABSTAIN unsupported_signal", "category": "oos"}
            manifest = Path(d) / "manifest.jsonl"
            manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
            rows = h.load_manifest(manifest, need_audio=False)
            rows[0]["wav_path"] = str(Path(d) / "u1.wav")
            out = h.run_eval(rows, asr=ASR(), pipeline=Pipe(), tts=BadTTS())
        rec = out["rows"][0]
        self.assertIn("tts:", rec["error"])
        self.assertIsNone(rec["cumulative_to_first_audio_ms"])
        self.assertTrue(rec["exact_match"])

    def test_summary_separates_routine_and_counts_errors_as_not_under_budget(self):
        rows = [
            {"category": "routine", "accent": "a", "noise_condition": "quiet", "cumulative_to_first_audio_ms": 1500.0,
             "exact_match": True, "silent_wrong": False, "mode": "model", "layer": "L3_fast_path", "wer": 0.0},
            {"category": "routine", "accent": "b", "noise_condition": "road", "cumulative_to_first_audio_ms": 2500.0,
             "exact_match": False, "silent_wrong": True, "mode": "model", "layer": "L0_L2_llm", "wer": 0.2},
            {"category": "oos", "accent": "b", "noise_condition": "road", "cumulative_to_first_audio_ms": None,
             "exact_match": False, "silent_wrong": False, "mode": "error", "layer": "", "wer": None},
        ]
        s = h.summarize(rows)
        self.assertEqual(s["overall"]["n"], 3)
        self.assertEqual(s["overall"]["under_budget"]["k"], 1)          # the error row is not under budget
        self.assertEqual(s["routine_only"]["n"], 2)
        self.assertEqual(s["overall"]["silent_wrong"]["k"], 1)
        self.assertEqual(set(s["by_accent"]), {"a", "b"})
        self.assertEqual(s["by_noise_condition"]["road"]["n"], 2)


class ManifestTests(unittest.TestCase):
    def _write(self, tmp: Path, rows: list[dict], name: str = "manifest.jsonl") -> Path:
        p = tmp / name
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return p

    def _row(self, **kw) -> dict:
        base = {"wav": "u1.wav", "utterance_id": "u1", "speaker_id": "s1", "accent": "indian_english",
                "noise_condition": "road", "reference_transcript": "range between October 7 and 12",
                "gold_call": GOLD_SIGNAL, "category": "routine", "consent": True}
        base.update(kw)
        return base

    def test_missing_field_is_refused(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            row = self._row()
            del row["gold_call"]
            with self.assertRaises(ValueError):
                h.load_manifest(self._write(Path(d), [row]), need_audio=False)

    def test_bad_category_is_refused(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                h.load_manifest(self._write(Path(d), [self._row(category="misc")]), need_audio=False)

    def test_live_run_needs_the_audio_and_consent(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = self._write(Path(d), [self._row()])
            with self.assertRaises(ValueError):          # wav missing
                h.load_manifest(p, need_audio=True)
            (Path(d) / "u1.wav").write_bytes(b"RIFF")
            with_consent_off = self._write(Path(d), [self._row(consent=False)], "consent_off.jsonl")
            with self.assertRaises(ValueError):
                h.load_manifest(with_consent_off, need_audio=True)
            rows = h.load_manifest(p, need_audio=True)
            self.assertEqual(Path(rows[0]["wav_path"]).name, "u1.wav")
            bad_hash = self._write(Path(d), [self._row(wav_sha256="0" * 64)], "bad_hash.jsonl")
            with self.assertRaises(ValueError):
                h.load_manifest(bad_hash, need_audio=True)
            good = self._write(Path(d), [self._row(wav_sha256=h.sha256_file(Path(d) / "u1.wav"))], "good_hash.jsonl")
            self.assertEqual(len(h.load_manifest(good, need_audio=True)), 1)


class DryRunTests(unittest.TestCase):
    def test_dry_run_end_to_end_in_a_temporary_folder(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            (tmp / "u1.wav").write_bytes(b"RIFF")
            (tmp / "u2.wav").write_bytes(b"RIFF")
            rows = [
                self._row_dict("u1", "routine", GOLD_SIGNAL, "u1.wav"),
                self._row_dict("u2", "oos", "ABSTAIN unsupported_signal", "u2.wav"),
            ]
            manifest = tmp / "manifest.jsonl"
            manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            out_dir = tmp / "out"
            rc = h.main(["--dry-run", "--manifest", str(manifest), "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            outs = sorted(out_dir.glob("human_eval_*_dryrun.json"))
            self.assertEqual(len(outs), 1)
            doc = json.loads(outs[0].read_text(encoding="utf-8"))
            self.assertTrue(doc["dry_run"])
            self.assertEqual(doc["schema"], h.SCHEMA)
            self.assertEqual(doc["manifest"]["n_rows"], 2)
            self.assertFalse(doc["manifest"]["n_within_protocol_20_30"])
            self.assertEqual([r["layer"] for r in doc["rows"]], ["L3_fast_path", "L0_L2_llm"])
            self.assertTrue(all(r["exact_match"] for r in doc["rows"]))
            self.assertEqual(doc["summary"]["routine_only"]["n"], 1)
            self.assertEqual(doc["summary"]["overall"]["clarify_rate"]["k"], 1)
            self.assertTrue(list(out_dir.glob("*.run-manifest.json")))

    def test_dry_run_refuses_the_results_folder(self):
        with self.assertRaises(SystemExit):
            h.main(["--dry-run", "--manifest", str(ROOT / "nope.jsonl"), "--out-dir", str(h.RESULTS_DIR)])

    @staticmethod
    def _row_dict(uid, category, gold, wav):
        return {"wav": wav, "utterance_id": uid, "speaker_id": "s", "accent": "us", "noise_condition": "quiet",
                "reference_transcript": f"reference for {uid}", "gold_call": gold, "category": category}


if __name__ == "__main__":
    unittest.main()
