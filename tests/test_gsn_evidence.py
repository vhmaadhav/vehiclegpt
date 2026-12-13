"""Unit tests for the GSN safety-case evidence verifier (`scripts/verify_gsn_evidence.py`)."""
from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from scripts import verify_gsn_evidence as vge

REPO_ROOT = Path(__file__).resolve().parents[1]
GSN_PATH = REPO_ROOT / "docs" / "r2" / "SAFETY_CASE_GSN.md"


class GSNEvidenceTests(unittest.TestCase):
    def test_repo_safety_case_gsn_verifies_cleanly(self):
        report = vge.verify_gsn(GSN_PATH, repo_root=REPO_ROOT)
        self.assertTrue(report["passed"], f"GSN verification errors: {report['errors']}")
        self.assertEqual(report["errors"], [])
        self.assertGreaterEqual(report["leaves_checked"], 20)
        self.assertGreaterEqual(report["json_leaves_validated"], 8)
        self.assertEqual(report["strategies_covered"], ["S1", "S2", "S3", "S4", "S5"])
        self.assertIn("ingest/rx_only.py", report["ast_rx_only_modules"])
        self.assertIn("ingest/kuksa_provider.py", report["ast_rx_only_modules"])

    def test_sotif_matrix_covers_all_three_areas_with_at_least_10_rows(self):
        text = GSN_PATH.read_text(encoding="utf-8")
        self.assertIn("Area 1 — Known-Safe", text)
        self.assertIn("Area 2 — Known-Unsafe", text)
        self.assertIn("Area 3 — Unknown-Unsafe", text)
        sotif_rows = re.findall(r"^\|\s*\d+\s*\|\s*\*\*Area [123]", text, flags=re.M)
        self.assertGreaterEqual(len(sotif_rows), 10, f"Expected >=10 SOTIF rows, found {len(sotif_rows)}")

    def test_gsn_doc_preserves_strict_honesty_posture(self):
        text = GSN_PATH.read_text(encoding="utf-8")
        # Must explicitly disclaim certification/compliance
        self.assertIn("No ISO 26262, ASIL, ISO 21448 SOTIF, UNECE R155/R156, ASPICE, or India DPDP certification or compliance is claimed", text)
        # Must include Mermaid flowchart
        self.assertIn("```mermaid", text)
        self.assertIn("flowchart TD", text)

    def test_ast_rx_only_passes_canonical_modules_and_catches_write_calls(self):
        for rel in ("ingest/rx_only.py", "ingest/kuksa_provider.py"):
            ok, viols = vge.check_ast_rx_only(REPO_ROOT / rel)
            self.assertTrue(ok, f"{rel} failed AST RX-only check: {viols}")

        with tempfile.TemporaryDirectory() as tmp:
            bad_tx = Path(tmp) / "bad_tx.py"
            bad_tx.write_text("def push(sock):\n    sock.sendto(b'frame', ('can0',))\n", encoding="utf-8")
            ok_tx, viols_tx = vge.check_ast_rx_only(bad_tx)
            self.assertFalse(ok_tx)
            self.assertTrue(any("sendto" in v for v in viols_tx))

            bad_vss = Path(tmp) / "bad_vss.py"
            bad_vss.write_text("def mutate(client):\n    client.set_target_values({'Vehicle.Speed': 90})\n", encoding="utf-8")
            ok_vss, viols_vss = vge.check_ast_rx_only(bad_vss)
            self.assertFalse(ok_vss)
            self.assertTrue(any("set_target_values" in v for v in viols_vss))

            bad_act = Path(tmp) / "bad_act.py"
            bad_act.write_text("def actuate(cmd):\n    return cmd\n", encoding="utf-8")
            ok_act, viols_act = vge.check_ast_rx_only(bad_act)
            self.assertFalse(ok_act)
            self.assertTrue(any("actuate" in v for v in viols_act))

    def test_verifier_rejects_missing_path_and_failed_json_leaf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Provide clean required RX-only modules in temp root
            (root / "ingest").mkdir(parents=True)
            (root / "ingest" / "rx_only.py").write_text("def recv_only(s):\n    return s.recv(16)\n", encoding="utf-8")
            (root / "ingest" / "kuksa_provider.py").write_text("def read_only():\n    return []\n", encoding="utf-8")
            (root / "results").mkdir(parents=True)
            (root / "results" / "bad_proof.json").write_text(json.dumps({"all_pass": False}), encoding="utf-8")
            (root / "docs").mkdir(parents=True)
            bad_gsn = root / "docs" / "SAFETY_CASE_GSN.md"
            bad_gsn.write_text(
                "# Bad GSN\n"
                "Cites nonexistent `results/does_not_exist.json` inline.\n\n"
                "| Leaf ID | Strategy | Artifact Path | Check Type | Summary |\n"
                "|---|---|---|---|---|\n"
                "| Sn1 | S1 | `results/bad_proof.json` | json | Failing proof |\n"
                "| Sn2 | S2 | `results/missing_leaf.txt` | text | Missing file |\n",
                encoding="utf-8",
            )
            rep = vge.verify_gsn(bad_gsn, repo_root=root)
            self.assertFalse(rep["passed"])
            joined = "\n".join(rep["errors"])
            self.assertIn("bad_proof.json", joined)
            self.assertIn("missing_leaf.txt", joined)
            self.assertIn("does_not_exist.json", joined)
            self.assertIn("Missing required strategy S3", joined)

    def test_cli_main_exits_zero_and_writes_optional_json_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "gsn_report.json"
            rc = vge.main(["--repo-root", str(REPO_ROOT), "--json-out", str(out_json)])
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(data["passed"])


if __name__ == "__main__":
    unittest.main()
