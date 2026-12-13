"""Golden test: scripts/build_baseline_table.py regenerates its committed table byte for byte.

The fixture is the reference output of the reconciled (issue #4) script on the data-owner machine:
the committed Stream A root plus the external Stream B matched-run root. It needs the Stream A and B
result roots on this machine, so it skips elsewhere. The worktree path is stored as a placeholder
and substituted at test time.

unittest-native (no pytest dependency): the machine-specific skip is a skipUnless decorator.
"""

import unittest
from pathlib import Path

from scripts import build_baseline_table as bt

FIXTURE = Path(__file__).parent / "fixtures" / "baseline_table_old_output.md"
FIXTURE_WT = "/home/maadhav/.gemini/antigravity/scratch/vehiclegpt-r2-simplify"


class BaselineTableGoldenTests(unittest.TestCase):
    def test_wilson_matches_the_deck_interval(self) -> None:
        lo, hi = bt.wilson(51, 60)
        self.assertEqual((round(100 * lo, 1), round(100 * hi, 1)), (73.9, 91.9))

    @unittest.skipUnless(
        all(p.is_dir() for p in bt.ROOTS.values()), "needs Stream A/B roots"
    )
    def test_table_equals_the_original_script_output(self) -> None:
        out, ok = bt.build()
        self.assertTrue(ok)
        self.assertEqual(out, FIXTURE.read_text(encoding="utf-8").replace(FIXTURE_WT, str(bt.WT)))


if __name__ == "__main__":
    unittest.main()
