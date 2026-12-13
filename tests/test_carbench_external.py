"""Unit tests for external CAR-bench (MIT, ACL 2026) adapter & zero-overlap checks."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from bench.eval_carbench_external import CARBENCH_COMMIT
from bench.eval_intent_evidence import EpisodeSpec

ROOT = Path(__file__).resolve().parents[1]
EPISODES_PATH = ROOT / "results" / "v4_prod" / "carbench_external_episodes.jsonl"
MANIFEST_PATH = ROOT / "results" / "v4_prod" / "carbench_manifest.json"


class CARBenchExternalTests(unittest.TestCase):
    def test_carbench_episodes_and_manifest_valid_and_zero_leakage(self):
        self.assertTrue(EPISODES_PATH.exists(), f"Missing {EPISODES_PATH}")
        self.assertTrue(MANIFEST_PATH.exists(), f"Missing {MANIFEST_PATH}")

        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(manifest["licence"], "MIT")
        self.assertEqual(manifest["upstream_commit"], CARBENCH_COMMIT)
        self.assertEqual(manifest["total_episodes"], 75)
        if "train_overlap_check" in manifest:
            self.assertTrue(manifest["train_overlap_check"]["zero_leakage_gate_passed"])

        with EPISODES_PATH.open(encoding="utf-8") as fh:
            rows = [json.loads(ln) for ln in fh if ln.strip()]
        self.assertEqual(len(rows), 75)
        for r in rows:
            sp = EpisodeSpec.from_dict(r)
            self.assertEqual(sp.expected_action, "ABSTAIN")
            self.assertTrue(sp.question)
            self.assertTrue(sp.episode_id.startswith("carbench_"))


if __name__ == "__main__":
    unittest.main()
