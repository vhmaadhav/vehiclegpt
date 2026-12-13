"""Unit tests for Phase A2 (clarify gate) and Phase A3 (spoken-form input normaliser)."""
from __future__ import annotations

import time
import unittest

from demo.agent import clarify, spoken_norm


class SpokenNormTests(unittest.TestCase):
    def test_spelled_codes_and_units(self) -> None:
        txt, _ = spoken_norm.normalise_spoken_input("Check B M S and D T C in Q N X and E C U over C A N")
        self.assertIn("BMS", txt)
        self.assertIn("DTC", txt)
        self.assertIn("QNX", txt)
        self.assertIn("ECU", txt)
        self.assertIn("CAN", txt)

        u_txt, _ = spoken_norm.normalise_spoken_input("Average kilowatt hours per hundred kilometers and degrees celsius")
        self.assertIn("kWh/100 km", u_txt)
        self.assertIn("°C", u_txt)

    def test_spoken_en_and_hi_numbers_and_dates(self) -> None:
        t1, _ = spoken_norm.normalise_spoken_input("Range on twelfth of October twenty twenty six")
        self.assertIn("12 October 2026", t1)
        t2, _ = spoken_norm.normalise_spoken_input("Speed from thirteen to seventeen October")
        self.assertIn("13-17 October", t2)
        t3, _ = spoken_norm.normalise_spoken_input("pichle saat din mein pandrah minute pehle")
        self.assertIn("7 din", t3)
        self.assertIn("15 minute", t3)

    def test_runtime_under_2ms(self) -> None:
        q = "Check B M S temperature from thirteenth to seventeenth of October twenty twenty six in degrees celsius"
        t0 = time.perf_counter()
        for _ in range(50):
            spoken_norm.normalise_spoken_input(q)
        avg_ms = ((time.perf_counter() - t0) * 1000.0) / 50.0
        self.assertLess(avg_ms, 2.0, f"spoken_norm avg {avg_ms:.3f} ms >= 2.0 ms")


class ClarifyGateTests(unittest.TestCase):
    def test_extract_margins_and_gate_trigger(self) -> None:
        probs = [
            {"content": "compare", "top_logprobs": [{"token": "compare", "logprob": -0.5}, {"token": "trip", "logprob": -0.9}]},
            {"content": "_modes", "top_logprobs": [{"token": "_modes", "logprob": 0.0}]},
            {"content": " ", "top_logprobs": [{"token": " ", "logprob": 0.0}]},
            {"content": "speed", "top_logprobs": [{"token": "speed", "logprob": -0.2}, {"token": "range", "logprob": -2.5}]},
        ]
        m = clarify.extract_margins(probs, "compare_modes speed_kmh")
        self.assertTrue(m["has_probs"])
        self.assertAlmostEqual(m["tool_margin"], 0.4, places=3)
        self.assertAlmostEqual(m["slot_margin"], 2.3, places=3)
        self.assertAlmostEqual(m["min_margin"], 0.4, places=3)

        triggered, payload = clarify.evaluate_gate(
            "How fast was I going?", "compare_modes", {"signal": "speed_kmh", "start_day": "2026-10-10", "end_day": "2026-10-15"},
            m, margin_threshold=0.8,
        )
        self.assertTrue(triggered)
        self.assertIsNotNone(payload)
        self.assertEqual(len(payload["options"]), 2)
        self.assertIn("Did you mean", payload["message"])

    def test_safety_intent_never_clarified(self) -> None:
        probs = [
            {"content": "find", "top_logprobs": [{"token": "find", "logprob": -0.6}, {"token": "list", "logprob": -0.7}]},
        ]
        m = clarify.extract_margins(probs, "find_events BATTERY_OVERHEAT_WARN")
        triggered, payload = clarify.evaluate_gate(
            "Did the battery overheat?", "find_events", {"event_type": "BATTERY_OVERHEAT_WARN"},
            m, margin_threshold=5.0,
        )
        self.assertFalse(triggered)
        self.assertIsNone(payload)

    def test_asr_confidence_combined_gate(self) -> None:
        probs = [{"content": "trip", "top_logprobs": [{"token": "trip", "logprob": -0.01}, {"token": "compare", "logprob": -5.0}]}]
        m = clarify.extract_margins(probs, "trip_summary")
        triggered, payload = clarify.evaluate_gate(
            "Summarize my trips", "trip_summary", {}, m,
            margin_threshold=0.5, asr_confidence=0.4, asr_threshold=0.65,
        )
        self.assertTrue(triggered)
        self.assertEqual(payload["reason"], "low_asr_confidence")


if __name__ == "__main__":
    unittest.main()
