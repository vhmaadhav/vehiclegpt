"""Unit tests for Stage 3 voice OOD evaluation helpers."""
from __future__ import annotations

import unittest

from bench import eval_voice_ood as vo
from bench import render_spoken_ood as rs


class VoiceOodHelperTests(unittest.TestCase):
    def test_render_spoken_en_generic_rules(self) -> None:
        self.assertIn("twelfth of October twenty twenty six", rs.render_spoken_en("Check 12/10/2026"))
        self.assertIn("thirteen to seventeen October", rs.render_spoken_en("Show 13-17 Oct"))
        self.assertIn("eighth", rs.render_spoken_en("On the 8th"))
        self.assertIn("B M S", rs.render_spoken_en("Check BMS and DTC in QNX"))
        self.assertIn("D T C", rs.render_spoken_en("Check BMS and DTC in QNX"))
        self.assertIn("Q N X", rs.render_spoken_en("Check BMS and DTC in QNX"))
        self.assertIn("kilowatt hours per hundred kilometers", rs.render_spoken_en("Avg kWh/100 km"))
        self.assertIn("what is", rs.render_spoken_en("What's wrong?").lower())

    def test_cer_exact_and_substitution(self) -> None:
        self.assertEqual(vo.cer("hello world", "Hello   World"), 0.0)
        self.assertAlmostEqual(vo.cer("abcd", "abxd"), 0.25)
        self.assertEqual(vo.cer("", ""), 0.0)
        self.assertEqual(vo.cer("", "x"), 1.0)

    def test_summarize_voice_pass_retention_and_wer(self) -> None:
        clean_recs = [
            {"vtype": "owner_casual", "refused": False, "date_err": False, "slot_ok": True, "call_ok": True, "ms": 1000.0},
            {"vtype": "owner_casual", "refused": False, "date_err": False, "slot_ok": True, "call_ok": True, "ms": 1200.0},
        ]
        asr_pass = {
            "records": [
                {"vtype": "owner_casual", "refused": False, "date_err": False, "slot_ok": True, "call_ok": True, "ms": 1100.0},
                {"vtype": "owner_casual", "refused": False, "date_err": True, "slot_ok": True, "call_ok": False, "ms": 1300.0},
            ],
            "by_slice": {"owner_casual": {"n": 2}},
        }
        asr_meta = [
            {"transcript": "a b", "wer_raw": 0.0, "wer_spoken": 0.0, "cer_raw": 0.0, "asr_ms": 200.0},
            {"transcript": "a c", "wer_raw": 0.5, "wer_spoken": 0.25, "cer_raw": 0.2, "asr_ms": 300.0},
        ]
        out = vo._summarize_voice_pass(asr_pass, clean_recs, asr_meta)
        self.assertEqual(out["date_retention_rate"], 0.5)
        self.assertEqual(out["date_retention_given_clean_ok"], 0.5)
        self.assertEqual(out["slot_retention_rate"], 0.5)
        self.assertEqual(out["slot_retention_given_clean_ok"], 0.5)
        self.assertEqual(out["call_retention_given_clean_ok"], 0.5)
        self.assertEqual(out["wer_raw_mean"], 0.25)
        self.assertEqual(out["wer_spoken_mean"], 0.125)
        self.assertEqual(out["cer_raw_mean"], 0.1)
        self.assertEqual(out["asr_p50_ms"], 250.0)
        self.assertEqual(out["e2e_voice_p50_ms"], 1450.0)


if __name__ == "__main__":
    unittest.main()
