"""Unit tests for v4 300-intent generator, multi-teacher execution filter, and custodian auditor."""
from __future__ import annotations

import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from train.v4_build_intents import build_raw_intent_families, verify_and_split_families, write_intent_outputs
from train.v4_custodian_audit import (
    audit_overlap,
    sample_blind_review,
    score_blind_review,
)
from train.v4_synth_multiteacher import CostCapExceeded, CostLedger, run_synthesis


class V4DataEngineTests(unittest.TestCase):
    def test_300_plus_intents_verified_and_zero_split_overlap(self):
        raw = build_raw_intent_families()
        verified, manifest = verify_and_split_families(raw)
        self.assertGreaterEqual(manifest["total_verified"], 300)
        self.assertEqual(manifest["dropped_count"], 0, f"Unexpected drops: {manifest['dropped_examples']}")
        self.assertTrue(manifest["zero_split_fixture_overlap"])
        self.assertTrue(manifest["zero_split_family_overlap"])

        required_slices = {
            "hinglish",
            "technician",
            "correction_negation",
            "distractor",
            "contrastive",
            "unanswerable_abstain",
            "ambiguous_clarify",
        }
        self.assertTrue(required_slices.issubset(set(manifest["by_slice"].keys())))

        # Verify zero overlap across train/dev/audit by fixture_id and family_id
        by_split: dict[str, set[str]] = {"train": set(), "dev": set(), "audit": set()}
        for r in verified:
            by_split[r["split"]].add(r["fixture_id"])
        self.assertEqual(len(by_split["train"] & by_split["dev"]), 0)
        self.assertEqual(len(by_split["train"] & by_split["audit"]), 0)
        self.assertEqual(len(by_split["dev"] & by_split["audit"]), 0)

    def test_multiteacher_execution_filter_resumable_and_cost_capped(self):
        tmp = Path(tempfile.mkdtemp(prefix="vgpt-synth-test-"))
        try:
            raw = build_raw_intent_families()
            verified, manifest = verify_and_split_families(raw)
            subset = [r for r in verified[:18]]  # includes ANSWER, plus add ABSTAIN/CLARIFY
            subset += [r for r in verified if r["expected_action"] in ("ABSTAIN", "CLARIFY")][:6]
            intents_dir = tmp / "intents"
            write_intent_outputs(intents_dir, subset, manifest)
            intents_file = intents_dir / "v4_intents_all.jsonl"

            calls = 0

            def fake_teacher(intent, teacher, n_variants):
                nonlocal calls
                calls += 1
                q = intent["question"]
                if intent["expected_action"] == "ANSWER":
                    # One valid paraphrase + one date-drifted bad paraphrase
                    return [
                        f"Check this record please: {q}",
                        "Show battery temp on 2026-10-01 instead.",
                    ]
                if intent["expected_action"] == "ABSTAIN" and intent.get("expected_abstain_reason") == "unsupported_unit":
                    # One valid preserving psi/kelvin + one stripped unit bad paraphrase
                    return [f"Technician ask: {q}", "Show battery temperature in celsius on 2026-10-12."]
                return [f"Variant ({teacher}): {q}"]

            out_dir = tmp / "synth"
            summary1 = run_synthesis(
                intents_file,
                out_dir,
                teachers=("nebius", "glm"),
                generator_fn=fake_teacher,
            )
            self.assertGreater(summary1["total_accepted"], len(subset))
            self.assertGreater(summary1["dropped_total"], 0)
            self.assertIn("nebius", summary1["accepted_by_teacher"])
            self.assertIn("glm", summary1["accepted_by_teacher"])

            # Resumable run should reuse checkpoint and make 0 additional generator calls
            calls_before = calls
            summary2 = run_synthesis(
                intents_file,
                out_dir,
                teachers=("nebius", "glm"),
                generator_fn=fake_teacher,
            )
            self.assertEqual(calls, calls_before)
            self.assertEqual(summary2["total_accepted"], summary1["total_accepted"])

            # Cost cap enforcement
            ledger = CostLedger({"nebius": 0.001, "mistral": 25.0, "openai": 10.0, "glm": 10.0})
            with self.assertRaises(CostCapExceeded):
                ledger.record("nebius", 2000, 1000)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_custodian_overlap_blind_redaction_and_100row_gate(self):
        ref = {
            "sealed_holdout": [
                "What was the battery pack temperature from 2026-10-05 to 2026-10-07?",
                "2026-10-16 ko overheat warning se 15 minutes pehle battery temp kitna tha?",
            ]
        }
        cands = [
            {
                "id": "cand_exact_dup",
                "slice": "technician",
                "question": "What was the battery pack temperature from 2026-10-08 to 2026-10-10?",
            },
            {
                "id": "cand_clean_unique",
                "slice": "hinglish",
                "question": "Gaadi ka compressor wattage 2026-10-11 se 2026-10-14 tak check karo.",
            },
        ]
        rep = audit_overlap(cands, ref, cosine_threshold=0.85, custodian_blind=True)
        self.assertFalse(rep["zero_leakage_gate_passed"])
        self.assertEqual(rep["normalized_matches"], 1)
        self.assertGreaterEqual(rep["cosine_flagged_count"], 1)
        # Custodian blind must redact reference text and matched corpus identity
        for item in rep["flagged_items"]:
            self.assertEqual(item["matched_corpus"], "REDACTED_CORPUS")
            self.assertNotIn("matched_reference", item)
            self.assertNotIn("candidate_question", item)

        # 100-row blind review sampling & scoring gate
        tmp = Path(tempfile.mkdtemp(prefix="vgpt-blind-test-"))
        try:
            synth_rows = [
                {
                    "id": f"r_{i}",
                    "family_id": f"fam_{i // 3}",
                    "fixture_id": f"fix_{i // 3}",
                    "slice": ("hinglish", "technician", "distractor")[i % 3],
                    "teacher": ("nebius", "mistral", "openai")[i % 3],
                    "split": "train",
                    "question": f"Sample diagnostic question #{i} from 2026-10-05 to 2026-10-07",
                    "expected_action": "ANSWER",
                    "gold_tool": "signal_daily_mean",
                    "gold_args": {"signal": "battery_temp_c", "start_day": "2026-10-05", "end_day": "2026-10-07"},
                }
                for i in range(150)
            ]
            csv_path = tmp / "blind_100.csv"
            key_path = tmp / "blind_key.json"
            sample_blind_review(synth_rows, csv_path, key_path, n=100)

            with csv_path.open(newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 100)
            self.assertNotIn("teacher", rows[0])
            self.assertNotIn("split", rows[0])

            # Fill 97 valid, 3 minor invalid, 0 high-severity false -> PASS
            filled_pass = tmp / "filled_pass.csv"
            with filled_pass.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                for idx, r in enumerate(rows):
                    r_copy = dict(r)
                    r_copy["valid_intent"] = "false" if idx < 3 else "true"
                    r_copy["high_severity_false_label"] = "false"
                    w.writerow(r_copy)
            res_pass = score_blind_review(filled_pass)
            self.assertTrue(res_pass["gate_passed"])
            self.assertEqual(res_pass["valid_rate"], 0.97)

            # Fill 96 valid, 1 high-severity false -> FAIL
            filled_fail = tmp / "filled_fail.csv"
            with filled_fail.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                for idx, r in enumerate(rows):
                    r_copy = dict(r)
                    r_copy["valid_intent"] = "false" if idx < 4 else "true"
                    r_copy["high_severity_false_label"] = "true" if idx == 0 else "false"
                    w.writerow(r_copy)
            res_fail = score_blind_review(filled_fail)
            self.assertFalse(res_fail["gate_passed"])
            self.assertEqual(res_fail["high_severity_false_labels"], 1)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
