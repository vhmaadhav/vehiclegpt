"""Unit tests for Qwen3 A55-tier validation & A55 kit helpers (zero GGUF loaded)."""
from __future__ import annotations

import unittest

from bench import eval_qwen3_a55_tier_pi5 as q3


class TestQwen3A55Helpers(unittest.TestCase):
    def test_check_thinking_disabled_outputs_clean(self) -> None:
        res = q3.check_thinking_disabled_outputs([
            "signal_daily_mean battery_temp_c",
            "list_dtcs",
            "compare_modes speed_kmh",
        ])
        self.assertTrue(res["thinking_disabled_verified"])
        self.assertEqual(res["think_tag_hits_n"], 0)

    def test_check_thinking_disabled_outputs_catches_think_tag(self) -> None:
        res = q3.check_thinking_disabled_outputs([
            "signal_daily_mean battery_temp_c",
            "<think>let me reason</think>\nlist_dtcs",
        ])
        self.assertFalse(res["thinking_disabled_verified"])
        self.assertEqual(res["think_tag_hits_n"], 1)
        self.assertEqual(res["hit_indices"], [1])


if __name__ == "__main__":
    unittest.main()
