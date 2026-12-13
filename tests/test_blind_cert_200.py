"""Unit and gate tests for the 200-episode independent blind certification pack."""
from __future__ import annotations

import json
import unittest

from bench.eval_intent_evidence import EpisodeSpec
from train.v4_build_blind_cert_200 import ROOT, build_blind_cert_200
from train.v4_reward_oracle import RewardOracle


class TestBlindCert200(unittest.TestCase):
    def test_builder_200_rows_pass_reward_oracle(self) -> None:
        rows = build_blind_cert_200()
        self.assertEqual(len(rows), 200)
        counts = {"ANSWER": 0, "ABSTAIN": 0, "CLARIFY": 0}
        for r in rows:
            counts[r["expected_action"]] += 1
        self.assertEqual(counts, {"ANSWER": 140, "ABSTAIN": 30, "CLARIFY": 30})

        with RewardOracle() as oracle:
            for r in rows:
                res = oracle.score_completion(EpisodeSpec.from_dict(r), r["target"])
                self.assertTrue(res.score["exact_ok"], f"Failed on {r['id']}: {res.score}")
                self.assertFalse(res.score["silent_wrong"], f"SW on {r['id']}")

    def test_saved_overlap_gate_passed(self) -> None:
        v4_dir = ROOT / "results" / "v4_prod"
        jsonl_p = v4_dir / "blind_cert_200.jsonl"
        ov_p = v4_dir / "custodian_overlap_blind_cert_200.json"
        self.assertTrue(jsonl_p.exists(), "Run train/v4_build_blind_cert_200.py first")
        self.assertTrue(ov_p.exists())
        ov = json.loads(ov_p.read_text(encoding="utf-8"))
        self.assertEqual(ov["total_episodes"], 200)
        self.assertEqual(ov["oracle_exact"], "200/200")
        self.assertTrue(ov["zero_leakage_gate_passed"])


if __name__ == "__main__":
    unittest.main()
