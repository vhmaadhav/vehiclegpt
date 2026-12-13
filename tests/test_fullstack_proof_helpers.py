"""Unit tests for bench/eval_fullstack_proof_pi5.py pure helper functions (no GGUF loaded)."""
from __future__ import annotations

import os
import unittest

from bench import eval_fullstack_proof_pi5 as fp


class TestFullstackProofHelpers(unittest.TestCase):
    def test_parse_cpu_caps_extracts_arm_flags(self) -> None:
        sample_log = (
            "system_info: n_threads = 2 (n_threads_batch = 2) / 4 | "
            "CPU : NEON = 1 | ARM_FMA = 1 | FP16_VA = 1 | DOTPROD = 1 | "
            "MATMUL_INT8 = 0 | I8MM = 0 | SVE = 0 | LLAMAFILE = 1 |\n"
        )
        out = fp._parse_cpu_caps(sample_log)
        self.assertEqual(out["flags"]["NEON"], 1)
        self.assertEqual(out["flags"]["DOTPROD"], 1)
        self.assertEqual(out["flags"]["I8MM"], 0)
        self.assertEqual(out["flags"]["MATMUL_INT8"], 0)
        self.assertEqual(len(out["startup_lines"]), 1)

    def test_proc_mem_mib_reads_current_process(self) -> None:
        mem = fp._proc_mem_mib(os.getpid())
        self.assertIsNotNone(mem["vm_rss_mib"])
        self.assertIsNotNone(mem["vm_hwm_mib"])
        self.assertGreater(mem["vm_rss_mib"], 0.0)
        self.assertGreaterEqual(mem["vm_hwm_mib"], mem["vm_rss_mib"])

    def test_summarize_recs_computes_percentiles_and_ci(self) -> None:
        recs = [
            {
                "id": f"i{i}",
                "raw": "list_dtcs",
                "call_ok": i < 9,
                "wall_ms": 1000.0 + i * 120.0,
                "prompt_ms": 200.0,
                "predicted_ms": 800.0 + i * 100.0,
                "predicted_n": 5,
                "ms_per_tok": (800.0 + i * 100.0) / 5.0,
            }
            for i in range(10)
        ]
        s = fp._summarize_recs(recs)
        self.assertEqual(s["n"], 10)
        self.assertEqual(s["call_exact_n"], 9)
        self.assertAlmostEqual(s["call_exact"], 0.9, places=4)
        self.assertEqual(s["under_2s_n"], 9)
        self.assertGreater(s["wall_ms"]["p95"], s["wall_ms"]["p50"])
        self.assertEqual(len(s["under_2s_wilson95"]), 2)

    def test_build_manifest_accepts_harness_kwargs(self) -> None:
        from pathlib import Path
        import tempfile
        from bench import run_manifest

        with tempfile.TemporaryDirectory() as td:
            out_m = Path(td) / "proof.run-manifest.json"
            p = run_manifest.write_manifest(
                out_m,
                harness_path=str(Path(fp.__file__).resolve()),
                model_path=None,
                binary_path=None,
                dataset_path=None,
                telemetry={"canonical_cap_verified": False},
                extra={"script": "bench/eval_fullstack_proof_pi5.py"},
            )
            self.assertEqual(p, out_m)
            self.assertTrue(out_m.is_file())


if __name__ == "__main__":
    unittest.main()
