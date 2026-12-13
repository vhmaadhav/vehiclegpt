"""Zero unresolved conflicts in docs/r2/BASELINE_TABLE.md, and the check itself fails when it should.

Runs scripts/check_baseline_conflicts.py. The table and the scoped docs are committed, so no external
result roots are needed.

unittest-native (no pytest dependency): tmp_path fixtures become TemporaryDirectory.
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts import build_baseline_table as bt
from scripts import check_baseline_conflicts as chk

WT = Path(__file__).resolve().parents[1]
TABLE = WT / "docs" / "r2" / "BASELINE_TABLE.md"


class BaselineConflictTests(unittest.TestCase):
    def test_committed_table_has_no_unresolved_conflicts(self) -> None:
        self.assertEqual(chk.problems(), [])

    def test_check_script_exits_zero(self) -> None:
        run = subprocess.run([sys.executable, str(WT / "scripts" / "check_baseline_conflicts.py")],
                             capture_output=True, text=True, check=False)
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_check_fails_on_a_contaminated_string_left_in_a_scoped_doc(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baseline-conflicts-") as tmp:
            docs = Path(tmp)
            (docs / "DECK_OUTLINE_10SLIDES.md").write_text(
                "Headline: 85.0% [73.9, 91.9] on ood_v1\n", encoding="utf-8")
            found = chk.problems(docs_dir=docs)
        self.assertTrue(any(
            p.startswith("K01: flagged string") and "DECK_OUTLINE_10SLIDES.md" in p for p in found))

    def test_check_fails_when_a_row_is_not_resolved(self) -> None:
        lines = TABLE.read_text(encoding="utf-8").splitlines()
        flipped = [ln.replace("| RESOLVED |", "| UNRESOLVED |", 1) if ln.startswith("| K04 |") else ln
                   for ln in lines]
        with tempfile.TemporaryDirectory(prefix="baseline-conflicts-") as tmp:
            table = Path(tmp) / "BASELINE_TABLE.md"
            table.write_text("\n".join(flipped) + "\n", encoding="utf-8")
            problems = chk.problems(table=table)
        self.assertIn("K04: status 'UNRESOLVED', expected RESOLVED", problems)

    def test_builder_marks_absent_sources_and_the_pending_run(self) -> None:
        md, _ = bt.build()
        self.assertIn("| Status |", md)
        self.assertIn("not in this checkout", md)  # external Stream B root, listed rather than guessed
        self.assertIn("pi_unified|", md)  # the unified shipped-demo Pi 5 run is a visible hook, not a number
        self.assertIn("Counts: 22 checks", md)


if __name__ == "__main__":
    unittest.main()
