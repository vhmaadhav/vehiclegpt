"""Checks for enforced limits and safe handling of incomplete benchmark runs."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import run_cpu_proxy as proxy
import run_eval


class TestLimits(unittest.TestCase):
    def test_selects_the_pinned_runtime_for_each_packing(self):
        manifest = {"runtime": {"tag": "b11819"}, "runtimes": {
            "upstream": {"tag": "b11819", "binary": "upstream-server"},
            "prism": {"tag": "prism-b10787", "binary": "prism-server"}}}
        self.assertEqual(proxy.model_runtime(manifest, {"runtime": "prism"})[1]["binary"],
                         "prism-server")
        self.assertEqual(proxy.model_runtime(manifest, {})[1]["binary"], "upstream-server")
        self.assertEqual(proxy.model_runtime({"runtime": {"tag": "b11819"}}, {})[1]["binary"],
                         "bin/cpu/llama-b11819/llama-server")

    def test_distinguishes_budget_oom_from_runtime_assertion(self):
        self.assertEqual(proxy.failure_reason({}, {"oom_killed": True}, ""), "memory_limit_oom")
        metadata = {"after": {"memory.events": "oom 1\noom_kill 1"}}
        self.assertEqual(proxy.failure_reason(metadata, {}, "GGML_ASSERT failed"), "memory_limit_oom")
        self.assertEqual(proxy.failure_reason({}, {}, "GGML_ASSERT failed"), "runtime_assertion")
        self.assertEqual(proxy.failure_reason({}, {}, "model exited"), "runtime_failure")

    def test_failed_run_is_reported_without_inventing_accuracy(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            (dest / "raw").mkdir()
            (dest / "failures.json").write_text(json.dumps([
                {"model": "large-model", "returncode": 137, "reason": "memory_limit_oom"}]))
            with patch.object(proxy, "DEST", dest):
                proxy.report()
            self.assertIn("memory_limit_oom", (dest / "summary.md").read_text())
            self.assertEqual(len((dest / "summary.csv").read_text().splitlines()), 1)

    def test_completed_records_need_successful_limit_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            (dest / "raw").mkdir()
            path = dest / "raw/model__cpu2_2g.jsonl"
            records = [{"arm": arm} for arm in "ABCR"] + [
                {"_summary": {"label": "model", "n_queries": 1, "arms": list("ABCR")}}]
            path.write_text("\n".join(map(json.dumps, records)) + "\n")
            self.assertFalse(proxy.successful_run(path, "model", 1))
            meta_path = dest / "model.metadata.json"
            meta = {"returncode": 0, "after": {"memory.max": str(proxy.BUDGET), "memory.swap.max": "0"}}
            meta_path.write_text(json.dumps(meta))
            self.assertTrue(proxy.successful_run(path, "model", 1))
            meta["returncode"] = 137
            meta_path.write_text(json.dumps(meta))
            self.assertFalse(proxy.successful_run(path, "model", 1))

    def test_refuses_unbounded_or_swap_enabled_environment(self):
        for memory, swap in [("max", "0"), (str(proxy.BUDGET), "max"),
                             (str(proxy.BUDGET * 2), "0")]:
            with self.assertRaises(RuntimeError):
                proxy.verify_limits({"memory.max": memory, "memory.swap.max": swap}, [0, 1])

    def test_requires_two_cpus(self):
        state = {"memory.max": str(proxy.BUDGET), "memory.swap.max": "0"}
        proxy.verify_limits(state, [0, 1])
        with self.assertRaises(RuntimeError):
            proxy.verify_limits(state, list(range(16)))

    def test_partial_run_is_not_complete(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "run.jsonl"
            p.write_text(json.dumps({"arm": "A"}) + "\n")
            self.assertFalse(proxy.complete(p, "model", 50))
            summary = {"_summary": {"label": "model", "n_queries": 50, "arms": list("ABCR")}}
            p.write_text(json.dumps(summary) + "\n")
            self.assertFalse(proxy.complete(p, "model", 50))
            records = [{"arm": arm} for arm in "ABCR" for _ in range(50)] + [summary]
            p.write_text("\n".join(map(json.dumps, records)) + "\n")
            self.assertTrue(proxy.complete(p, "model", 50))
            self.assertFalse(proxy.complete(p, "model", 200))

    def test_midrun_failure_retains_completed_records_without_summary(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "partial.jsonl"
            args = ["run_eval.py", "--model", "unused", "--binary", "unused", "--label", "rules",
                    "--config", "test", "--arms", "R", "--limit", "2", "--db",
                    str(root / "data/vehicle.sqlite"), "--queries", str(root / "data/queries.jsonl"),
                    "--out", str(out), "--logdir", d]
            with patch.object(sys, "argv", args), patch.object(run_eval, "arm_rules", side_effect=[
                    (None, 0, 0, None, "no slots"), RuntimeError("injected failure")]):
                with self.assertRaisesRegex(RuntimeError, "injected failure"):
                    run_eval.main()
            records = [json.loads(line) for line in out.read_text().splitlines()]
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["arm"], "R")
            self.assertNotIn("_summary", records[0])


if __name__ == "__main__":
    unittest.main()
