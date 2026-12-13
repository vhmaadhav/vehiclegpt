"""Unit tests for bench/pi5_canonical_summary.py (8 Dec canonical benchmark summarizer)."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from bench import pi5_canonical_summary as pcs


class CanonicalSummaryTests(unittest.TestCase):
    def test_summarize_discards_warmup_computes_wilson_and_gates_p99(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "provenance.json").write_text(json.dumps({
                "model_name": "MiniCPM5-1B-Q4_0.gguf",
                "model_sha256": "deadbeef" * 8,
                "app_git_sha": "abcdef1",
                "load_mode": "dio",
            }), encoding="utf-8")

            fields = [
                "ts_utc", "phase", "route", "idx", "question", "http_status", "path",
                "total_ms", "ttft_ms", "call_ms", "tool_ms", "prompt_tokens",
                "cached_tokens", "output_tokens", "prefill_tps", "decode_tps", "answer_len",
            ]
            with (d / "canonical_requests.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                w.writeheader()
                # Warmup outlier must be discarded
                w.writerow({
                    "ts_utc": "2026-12-08T10:00:00Z", "phase": "warmup", "route": "R0_rules",
                    "idx": 0, "question": "w", "http_status": 200, "path": "rules",
                    "total_ms": 99999.0, "ttft_ms": 99999.0, "call_ms": "", "tool_ms": "",
                    "prompt_tokens": 0, "cached_tokens": 0, "output_tokens": 0,
                    "prefill_tps": "", "decode_tps": "", "answer_len": 10,
                })
                # 100 measured R0 requests (all < 2000 ms) -> p99 enabled
                for i in range(100):
                    w.writerow({
                        "ts_utc": "2026-12-08T10:01:00Z", "phase": "measured", "route": "R0_rules",
                        "idx": i, "question": "q", "http_status": 200, "path": "rules",
                        "total_ms": 30.0 + i, "ttft_ms": 30.0 + i, "call_ms": 0.0, "tool_ms": 5.0,
                        "prompt_tokens": 0, "cached_tokens": 0, "output_tokens": 0,
                        "prefill_tps": "", "decode_tps": "", "answer_len": 50,
                    })
                # 20 measured R1 requests (15 < 2000 ms, 5 >= 2000 ms) -> p99 gated (None)
                for i in range(20):
                    tot = 1500.0 if i < 15 else 2400.0
                    w.writerow({
                        "ts_utc": "2026-12-08T10:02:00Z", "phase": "measured", "route": "R1_warm_model",
                        "idx": i, "question": "q", "http_status": 200, "path": "model",
                        "total_ms": tot, "ttft_ms": 400.0, "call_ms": 300.0, "tool_ms": 8.0,
                        "prompt_tokens": 120, "cached_tokens": 90, "output_tokens": 25,
                        "prefill_tps": 52.0, "decode_tps": 18.8, "answer_len": 90,
                    })

            tfields = ["ts_utc", "phase", "temp_c", "clock_mhz", "throttled", "cgroup_cur_mib", "cgroup_peak_mib", "llama_pss_mib"]
            with (d / "canonical_telemetry.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=tfields)
                w.writeheader()
                w.writerow({"ts_utc": "t0", "phase": "measured", "temp_c": 54.0, "clock_mhz": 2400.0, "throttled": "0x0", "cgroup_cur_mib": 780.0, "cgroup_peak_mib": 794.9, "llama_pss_mib": 710.0})
                w.writerow({"ts_utc": "t1", "phase": "sustained", "temp_c": 61.5, "clock_mhz": 2400.0, "throttled": "0x0", "cgroup_cur_mib": 785.0, "cgroup_peak_mib": 801.2, "llama_pss_mib": 712.0})
                w.writerow({"ts_utc": "t2", "phase": "sustained", "temp_c": 62.0, "clock_mhz": 2300.0, "throttled": "0x20000", "cgroup_cur_mib": 782.0, "cgroup_peak_mib": 801.2, "llama_pss_mib": 711.0})

            rep = pcs.summarize(d)
            r0 = rep["routes"]["R0_rules"]
            self.assertEqual(r0["n"], 100)
            self.assertLess(r0["total_p95_ms"], 200.0)  # warmup 99999 was discarded
            self.assertIsNotNone(r0["total_p99_ms"])
            self.assertTrue(r0["passes_2s_p95"])

            r1 = rep["routes"]["R1_warm_model"]
            self.assertEqual(r1["n"], 20)
            self.assertIsNone(r1["total_p99_ms"])
            self.assertEqual(r1["under_2s_count"], 15)
            self.assertAlmostEqual(r1["under_2s_rate"], 0.75, places=3)
            self.assertFalse(r1["passes_2s_p95"])
            lo, hi = r1["under_2s_wilson95"]
            self.assertGreater(lo, 0.5)
            self.assertLess(hi, 0.95)

            mt = rep["memory_and_thermal"]
            self.assertEqual(mt["cgroup_peak_mib_max"], 801.2)
            self.assertEqual(mt["temp_c_peak"], 62.0)
            self.assertEqual(mt["throttled_samples"], 1)
            self.assertEqual(mt["sustained_clock_mhz_start"], 2400.0)
            self.assertEqual(mt["sustained_clock_mhz_end"], 2300.0)

            md = pcs.render_markdown(rep)
            self.assertIn("R0_rules", md)
            self.assertIn("n<100", md)

    def test_llama_client_request_timings_summary(self):
        from demo.llm import LlamaClient

        cli = LlamaClient("http://127.0.0.1:8091")
        cli.reset_request_timings()
        cli.record_timings({"prompt_n": 20, "cache_n": 790, "predicted_n": 25, "prompt_ms": 400.0, "predicted_ms": 1250.0})
        cli.record_timings({"prompt_n": 40, "cache_n": 835, "predicted_n": 35, "prompt_ms": 800.0, "predicted_ms": 1750.0})
        s = cli.request_timings_summary()
        self.assertEqual(s["prompt_n"], 60)
        self.assertEqual(s["cache_n"], 1625)
        self.assertEqual(s["predicted_n"], 60)
        self.assertEqual(s["completions"], 2)
        self.assertAlmostEqual(s["prompt_per_second"], 50.0, places=1)
        self.assertAlmostEqual(s["predicted_per_second"], 20.0, places=1)

    def test_pipeline_local_date_preserves_caller_timezone(self):
        import datetime as dt
        from demo.pipeline import Pipeline

        ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
        ref_ist = dt.datetime(2026, 10, 21, 1, 30, tzinfo=ist)  # UTC is 2026-10-20T20:00Z
        self.assertEqual(Pipeline._local_date("synthetic", ref_ist), dt.date(2026, 10, 21))
        self.assertEqual(Pipeline._ref_dt("synthetic", ref_ist).date(), dt.date(2026, 10, 20))

    def test_independent_crosscheck_20_and_freeze_manifest(self):
        from bench import freeze_eval_spec as fes
        from bench import independent_crosscheck_20 as ic
        from demo.tests import helpers

        db = helpers.demo_db()
        try:
            rep = ic.evaluate(db, mode="rules")
            self.assertEqual(rep["total"], 20)
            self.assertEqual(rep["passed"], 20, [x for x in rep["items"] if not x["passed"]])
        finally:
            helpers.cleanup()

        with tempfile.TemporaryDirectory() as tmp:
            mf_path = Path(tmp) / "manifest.json"
            mf = fes.build_manifest()
            self.assertGreaterEqual(mf["file_count"], 15)
            mf_path.write_text(json.dumps(mf, indent=2), encoding="utf-8")
            ok, errs = fes.verify_manifest(mf_path)
            self.assertTrue(ok, errs)
            # Tampering a recorded hash triggers DRIFT
            mf["files"]["bench/pi5_canonical_summary.py"]["sha256"] = "0" * 64
            mf_path.write_text(json.dumps(mf, indent=2), encoding="utf-8")
            ok2, errs2 = fes.verify_manifest(mf_path)
            self.assertFalse(ok2)
            self.assertTrue(any("DRIFT:" in e for e in errs2))

    def test_claim_hygiene_checker_catches_retired_claims(self):
        from bench import check_never_claims as cnc

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "deck.md"
            bad.write_text(
                "Our accuracy is 57.9% and RAM is 803.2 MiB with KUKSA Databroker.\n"
                "We are ISO 26262 compliant and encrypted at rest.\n"
                "Average AI latency is 35.9 ms.\n",
                encoding="utf-8",
            )
            hits = cnc.scan_file(bad)
            rules = {h["rule"] for h in hits}
            self.assertIn("RETIRED_HEADLINE_ACC", rules)
            self.assertIn("PHANTOM_RAM", rules)
            self.assertIn("KUKSA_REF", rules)
            self.assertIn("FALSE_CERTIFICATION", rules)
            self.assertIn("UNQUALIFIED_ENCRYPT_AT_REST", rules)
            self.assertIn("RULES_AS_AI_LATENCY", rules)

            good = Path(tmp) / "clean.md"
            good.write_text(
                "35.9 ms is rules-only route R0 (model_calls=0).\n"
                "SQLite is plaintext (encryption at rest is opt-in and not wired).\n"
                "ISO 26262 compliant certification is not claimed.\n",
                encoding="utf-8",
            )
            self.assertEqual(cnc.scan_file(good), [])

    def test_run_manifest_writes_required_fields(self):
        from bench import run_manifest as rm

        with tempfile.TemporaryDirectory() as tmp:
            out_p = Path(tmp) / "run-manifest.json"
            dummy_gguf = Path(tmp) / "dummy.gguf"
            dummy_gguf.write_bytes(b"GGUF-test")
            rm.write_manifest(
                out_p,
                harness_path=Path(rm.__file__),
                model_path=dummy_gguf,
                grammar_text='root ::= "ok"',
                dataset_path=Path("bench/ood_r2/ood_v1.jsonl"),
                ambient_c=24.5,
                cooler="none",
            )
            m = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertEqual(m["schema"], "vehiclegpt.run_manifest.v1")
            self.assertTrue(m["git_sha"])
            self.assertEqual(m["gguf"]["name"], "dummy.gguf")
            self.assertEqual(len(m["gguf"]["sha256"]), 64)
            self.assertEqual(len(m["grammar_sha256"]), 64)
            self.assertEqual(len(m["harness"]["sha256"]), 64)
            self.assertEqual(m["host"]["cooler"], "none")
            self.assertEqual(m["host"]["ambient_c"], 24.5)
            self.assertIn("cgroup_cap", m["host"])
            self.assertIn("swap", m["host"])


if __name__ == "__main__":
    unittest.main()
