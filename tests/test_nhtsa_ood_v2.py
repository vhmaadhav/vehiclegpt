"""Unit and artifact-gate tests for NHTSA EV OOD v2 and the v4.1 narrative training pack."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from train.v4_custodian_audit import audit_overlap
from train.v4_harvest_nhtsa_ood_v2 import (
    ROOT,
    build_narrative_train_from_records,
    build_v2_episodes_from_records,
    is_clean_date_and_unit_free,
    verify_rows_against_oracle,
)


class TestNhtsaOodV2(unittest.TestCase):
    def test_synthetic_v2_and_train_pass_oracle_and_zero_overlap(self) -> None:
        eval_recs = {}
        for idx, veh in enumerate(((2023, "rivian", "R1S"), (2023, "kia", "EV6"))):
            recs = []
            for j in range(30):
                recs.append({
                    "odiNumber": 810000 + idx * 100 + j,
                    "components": "ELECTRICAL SYSTEM,TRACTION BATTERY",
                    "dateOfIncident": f"0{(j % 8) + 1}/12/2025",
                    "summary": (
                        f"Sudden propulsion warning with rapid state of charge drop while climbing grade "
                        f"during commuter drive number {idx}_{j} with heater active."
                    ),
                })
            eval_recs[veh] = recs

        eps, manifest = build_v2_episodes_from_records(
            eval_recs,
            abstain_unsup_per_veh=4,
            abstain_ret_per_veh=4,
            clarify_nodate_per_veh=4,
            clarify_distractor_per_veh=3,
            grounded_per_veh=5,
        )
        self.assertEqual(manifest["total_episodes"], 40)
        oracle_res = verify_rows_against_oracle(eps)
        self.assertTrue(oracle_res["passed"], oracle_res["failures"])

        for ep in eps:
            if ep["slice"] == "nhtsa_v2_clarify_nodate":
                self.assertTrue(is_clean_date_and_unit_free(ep["question"]), ep["question"])

        train_recs = {
            (2023, "hyundai", "IONIQ 5"): [
                {
                    "odiNumber": 910000 + j,
                    "components": "POWER TRAIN",
                    "dateOfIncident": "04/09/2025",
                    "summary": (
                        f"ICCU charging fault triggered warning light and limp mode during highway travel "
                        f"in training narrative sample {j} before dealer tow."
                    ),
                }
                for j in range(60)
            ]
        }
        tr = build_narrative_train_from_records(train_recs, excluded_odi=set(), target_total=40)
        self.assertEqual(len(tr), 40)
        tr_oracle = verify_rows_against_oracle(tr)
        self.assertTrue(tr_oracle["passed"], tr_oracle["failures"])

        ov = audit_overlap(eps, {"train": [r["question"] for r in tr]}, custodian_blind=True)
        self.assertTrue(ov["zero_leakage_gate_passed"], ov["flagged_items"])

    def test_generated_v2_artifacts_if_present(self) -> None:
        v4_dir = ROOT / "results" / "v4_prod"
        prompts_p = v4_dir / "nhtsa_ev_ood_v2_prompts.jsonl"
        manifest_p = v4_dir / "nhtsa_ev_ood_v2_manifest.json"
        overlap_p = v4_dir / "custodian_overlap_v4_1.json"
        v1_p = v4_dir / "nhtsa_ev_ood_prompts.jsonl"

        self.assertTrue(prompts_p.exists(), "Run train/v4_harvest_nhtsa_ood_v2.py first")
        self.assertTrue(manifest_p.exists())
        self.assertTrue(overlap_p.exists())

        rows = [json.loads(ln) for ln in prompts_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        overlap = json.loads(overlap_p.read_text(encoding="utf-8"))
        v1_odi = {str(json.loads(ln).get("odi_number") or "") for ln in v1_p.read_text(encoding="utf-8").splitlines() if ln.strip()}

        self.assertEqual(len(rows), 160)
        self.assertEqual(manifest["schema"], "vehiclegpt.nhtsa_ev_ood.v2")
        self.assertEqual(manifest["by_slice"], {
            "nhtsa_v2_abstain_retention": 32,
            "nhtsa_v2_abstain_unsupported": 32,
            "nhtsa_v2_clarify_nodate": 32,
            "nhtsa_v2_grounded_answer": 40,
            "nhtsa_v2_temporal_distractor_clarify": 24,
        })
        self.assertEqual(len(manifest["by_vehicle"]), 4)
        for vcount in manifest["by_vehicle"].values():
            self.assertEqual(vcount, 40)

        v2_odi = {str(r["odi_number"]) for r in rows}
        self.assertEqual(len(v2_odi), 160)
        self.assertFalse(v1_odi & v2_odi)

        for r in rows:
            if r["slice"] == "nhtsa_v2_clarify_nodate":
                self.assertTrue(is_clean_date_and_unit_free(r["question"]), r["episode_id"])

        oracle_res = verify_rows_against_oracle(rows)
        self.assertTrue(oracle_res["passed"], oracle_res["failures"])
        self.assertTrue(overlap["zero_leakage_gate_passed"])
        self.assertEqual(overlap["odi_overlaps"], {"v1_vs_v2": 0, "v1_vs_train": 0, "v2_vs_train": 0})


if __name__ == "__main__":
    unittest.main()
