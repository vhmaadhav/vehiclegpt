"""End-to-end test for scripts/demo_director.py (zero GGUF, live CopilotWatcher + CEL + Audit)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts import demo_director


class DemoDirectorTests(unittest.TestCase):
    def test_auto_all_7_beats_pass_with_zero_stubs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "beats"
            rc = demo_director.main(["--auto", "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            files = sorted(out_dir.glob("beat_*.json"))
            self.assertEqual(len(files), 7)

            by_beat = {}
            for p in files:
                data = json.loads(p.read_text(encoding="utf-8"))
                by_beat[data["beat"]] = data["output"]

            self.assertEqual(by_beat[1]["http_status"], 200)
            self.assertEqual(by_beat[2]["http_status"], 200)
            self.assertTrue(by_beat[2]["cel_passed"])
            self.assertTrue(by_beat[3]["lookup"]["cel_passed"])
            self.assertTrue(by_beat[3]["live_why"]["cel_passed"])
            # Beat 4: live CopilotWatcher (zero PR #34 stub)
            self.assertEqual(by_beat[4]["status"], "live")
            self.assertEqual(by_beat[4]["watcher"], "running")
            self.assertIsNotNone(by_beat[4]["last_tick_ts"])
            # Beat 5: live what-if + preferences
            self.assertEqual(by_beat[5]["status"], "live")
            self.assertEqual(by_beat[5]["whatif_family"], "whatif_range")
            self.assertTrue(by_beat[5]["whatif_cel_passed"])
            self.assertEqual(by_beat[5]["preferences_status"], 200)
            # Beat 6: technician freeze frame + workbench
            self.assertEqual(by_beat[6]["dtc"], "P0A80")
            self.assertTrue(by_beat[6]["cel_passed"])
            self.assertEqual(by_beat[6]["workbench_status"], 200)
            # Beat 7: Spotlight refusal, Driving Mode <=15 words, RBAC 403, Audit OK
            self.assertEqual(by_beat[7]["spotlight_mode"], "refused")
            self.assertTrue(by_beat[7]["driving_mode_enforced"])
            self.assertLessEqual(by_beat[7]["driving_mode_words"], 15)
            self.assertEqual(by_beat[7]["rbac_driver_fleet_status"], 403)
            self.assertTrue(by_beat[7]["audit_ok"])


if __name__ == "__main__":
    unittest.main()
