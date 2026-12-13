"""Unit tests for bench/eval_merged_smoke_pi5.py pure/offline helpers (zero GGUF)."""
from __future__ import annotations

import unittest

from bench import eval_merged_smoke_pi5 as ms


class TestMergedSmokeHelpers(unittest.TestCase):
    def test_measure_resilience_and_privacy_overhead_runs(self) -> None:
        out = ms.measure_resilience_and_privacy_overhead(n_batches=20, n_db_opens=10)
        self.assertEqual(out["n_batches"], 20)
        self.assertEqual(out["n_db_opens"], 10)
        self.assertGreater(out["sqlite_executemany_baseline_ms"]["p50"], 0.0)
        self.assertGreater(out["resilient_writer_plus_status_flag_ms"]["p50"], 0.0)
        self.assertIn("sqlcipher_available_on_pi5", out)

    def test_quantile_interpolation(self) -> None:
        self.assertEqual(ms._q([10.0, 20.0, 30.0, 40.0], 0.50), 25.0)
        self.assertEqual(ms._q([], 0.95), 0.0)


if __name__ == "__main__":
    unittest.main()
