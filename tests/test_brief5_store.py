"""Brief 5 store: the protocol-path replay equals load_direct (up to the documented differences),
and the demo catalogue registers the vehicle."""
from __future__ import annotations

import os
import sqlite3
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import brief5_fixture as FX  # noqa: E402
from demo import catalogue as cat  # noqa: E402
from demo.brief5 import replay as RP  # noqa: E402
from scenarios import load_direct as LD  # noqa: E402


class Brief5StoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.info = FX.replay_db()
        cls.db = cls.info["db"]
        cls.direct_db = os.path.join(FX._TMP, "direct.sqlite")
        LD.load(FX.NAME, cls.direct_db, cls.info["scenario_jsonl"])

    @classmethod
    def tearDownClass(cls):
        FX.cleanup()

    def test_catalogue_registers_the_vehicle(self):
        v = cat.VEHICLES["brief5"]
        self.assertEqual(v["sources"], ("replay-brief5_demo",))
        self.assertIn("brief5", cat.DEFAULT_REFERENCE_TS)
        con = sqlite3.connect(self.db)
        try:
            src = con.execute("SELECT id FROM sources").fetchall()
        finally:
            con.close()
        self.assertIn(("replay-brief5_demo",), src)

    def test_replay_has_no_drops_or_unrouted_frames(self):
        rep = self.info["replay"]
        self.assertEqual(rep["dropped_total"], 0)
        self.assertEqual(rep["unrouted"], 0)
        self.assertEqual(rep["frames_or_units_sent"], rep["frames_or_units_received"])

    def test_replay_equals_load_direct_on_the_tables_the_tools_read(self):
        a = RP._tables(self.direct_db, f"scn-{FX.NAME}")
        b = RP._tables(self.db, f"replay-{FX.NAME}")
        self.assertEqual(len(a["samples"]), len(b["samples"]))
        self.assertEqual([x[0] for x in a["samples"]], [x[0] for x in b["samples"]])
        self.assertEqual([x[1] for x in a["samples"]], [x[1] for x in b["samples"]])
        for x, y in zip(a["samples"], b["samples"]):
            for i in (3, 4, 5, 6):
                if x[i] is None or y[i] is None:
                    self.assertEqual(x[i] is None, y[i] is None)
                else:
                    self.assertLessEqual(abs(x[i] - y[i]), 0.01)
        self.assertEqual(len(a["trips"]), len(b["trips"]))
        self.assertEqual(len(a["pre_event_frames"]), len(b["pre_event_frames"]))

    def test_event_difference_is_only_the_documented_one(self):
        a = {(ts, typ) for ts, typ, _ in RP._tables(self.direct_db, f"scn-{FX.NAME}")["events"]}
        b = {(ts, typ) for ts, typ, _ in RP._tables(self.db, f"replay-{FX.NAME}")["events"]}
        # the adapters announce the two SOME/IP services at the timeline start; load_direct does not
        self.assertEqual(b - a, {(1790812800, "SOMEIP_SERVICE_UP")})
        self.assertEqual(a - b, set())


if __name__ == "__main__":
    unittest.main()
