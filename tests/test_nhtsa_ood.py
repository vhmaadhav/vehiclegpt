"""Offline unit tests for the NHTSA ODI EV OOD benchmark harvester."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from train.v4_custodian_audit import audit_overlap
from train.v4_harvest_nhtsa_ood import build_ood_episodes_from_records, scrub_complaint_text


class TestNhtsaOodHarvester(unittest.TestCase):
    def test_scrub_vins_and_pii(self) -> None:
        raw = "Owner John called 555-867-5309, emailed owner@example.com about VIN 1FTFW1E84MFA12345 at https://dealer.example.com"
        cleaned, counts = scrub_complaint_text(raw)
        self.assertNotIn("1FTFW1E84MFA12345", cleaned)
        self.assertNotIn("owner@example.com", cleaned)
        self.assertNotIn("555-867-5309", cleaned)
        self.assertNotIn("https://dealer.example.com", cleaned)
        self.assertGreaterEqual(counts["vins_scrubbed"], 1)
        self.assertEqual(counts["emails_redacted"], 1)
        self.assertEqual(counts["phones_redacted"], 1)
        self.assertEqual(counts["urls_redacted"], 1)

    def test_build_ood_episodes_and_zero_overlap(self) -> None:
        sample_recs = []
        for i in range(12):
            sample_recs.append({
                "odiNumber": 900000 + i,
                "components": "ELECTRICAL SYSTEM,TRACTION BATTERY",
                "dateOfIncident": "10/08/2026",
                "summary": f"Battery warning appeared with sudden power loss on steep highway grade during complaint #{i} test case.",
            })
        episodes, manifest = build_ood_episodes_from_records(
            {(2023, "hyundai", "IONIQ 5"): sample_recs},
            abstain_per_vehicle=4,
            clarify_per_vehicle=3,
            grounded_per_vehicle=3,
        )
        self.assertEqual(manifest["total_episodes"], 10)
        self.assertEqual(manifest["by_slice"]["nhtsa_ood_abstain"], 4)
        self.assertEqual(manifest["by_slice"]["nhtsa_ood_clarify"], 3)
        self.assertEqual(manifest["by_slice"]["nhtsa_ood_grounded"], 3)

        # Check grounded CALL format parses cleanly
        for ep in episodes:
            if ep["expected_action"] == "ANSWER":
                self.assertTrue(ep["target"].startswith("CALL {"))
                obj = json.loads(ep["target"][5:])
                self.assertIn("tool", obj)
                self.assertEqual(obj["day"], "2026-10-08")

        ov = audit_overlap(
            [{"id": e["episode_id"], "question": e["question"]} for e in episodes],
            {"train": ["What was my average driving speed on 2026-10-01?"]},
            custodian_blind=True,
        )
        self.assertTrue(ov["zero_leakage_gate_passed"])


if __name__ == "__main__":
    unittest.main()
