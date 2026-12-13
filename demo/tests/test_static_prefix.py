"""The arm G prompt is byte-identical before the question for every family and candidate list, so the KV
cache of the static prefix is reused on every request (static_list layout, the default)."""
from __future__ import annotations

import os
import unittest
from unittest import mock

from demo import llm as llmlib


class StaticPrefixTests(unittest.TestCase):
    def _sys_and_user(self, q, family, cands):
        msgs = llmlib.arm_g_messages(q, family, cands, layout="static_list")
        return msgs[0]["content"], msgs[1]["content"]

    def test_system_text_is_identical_across_families_and_candidates(self):
        a = self._sys_and_user("What was the battery temperature?", "signal_daily_mean", ["battery_temp_c"])
        b = self._sys_and_user("Compare speed in two modes.", "compare_modes", ["speed_kmh", "soc_pct"])
        self.assertEqual(a[0], b[0])

    def test_family_line_comes_after_the_question(self):
        _, user = self._sys_and_user("Explain the energy change.", "explain_change", [])
        self.assertTrue(user.startswith("<question>"), user[:40])
        self.assertTrue(user.rstrip().endswith("The question is about: explain_change."))

    def test_n_predict_default_is_the_bench_value_and_is_switchable(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VGPT_ARM_G_NPREDICT", None)
            self.assertEqual(llmlib.arm_g_n_predict(), 24)
        with mock.patch.dict(os.environ, {"VGPT_ARM_G_NPREDICT": "12"}):
            self.assertEqual(llmlib.arm_g_n_predict(), 12)


if __name__ == "__main__":
    unittest.main()
