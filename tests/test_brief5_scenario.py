"""Brief 5 composite scenario: determinism, the storyline the questions rely on, and the oracle file."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from demo.brief5 import build as B  # noqa: E402
from scenarios import engine as E  # noqa: E402
from scenarios import to_ingest as TI  # noqa: E402


def _digest(records) -> str:
    h = hashlib.sha256()
    for r in records:
        h.update(json.dumps(r, sort_keys=True, separators=(",", ":")).encode())
    return h.hexdigest()


class Brief5ScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scn = E.load_scenario(B.YAML)
        cls.res = E.simulate(cls.scn, account=True)
        cls.truth = cls.res["truth"]
        cls.recs = cls.res["records"]

    def test_generation_is_deterministic(self):
        again = E.simulate(self.scn, account=True)["records"]
        self.assertEqual(_digest(self.recs), _digest(again))

    def test_reference_clock_and_days(self):
        self.assertEqual(self.scn["days"], 21)
        self.assertEqual(self.scn["reference_ts"], "2026-10-21T23:59:00Z")
        self.assertEqual(B._day(E.BASE_TS + 21 * E.DAY_S - 60), 20)

    def test_adas_yesterday_has_four_distinct_reasons(self):
        yday = [d for d in self.truth["disengagements"] if B._day(d["ts"]) == B.YESTERDAY_DAY]
        self.assertEqual(len(yday), 4)
        reasons = sorted(d["reason"] for d in yday)
        self.assertEqual(reasons, ["driver_override", "driver_override", "lane_lines_lost", "sensor_blocked"])

    def test_overheat_chain_order(self):
        c = self.truth["chain"]
        order = [c["pump_service_down"], c["pack_45c"], c["bms_dtc_p0a80"], c["overheat_warn_55c"]]
        self.assertEqual(order, sorted(order))
        warn = c["overheat_warn_55c"] - E.BASE_TS
        self.assertEqual(B._iso(c["overheat_warn_55c"]), "2026-10-21T15:39:29Z")
        self.assertTrue(warn > 0)

    def test_qnx_burst_and_outages_today(self):
        warn = self.truth["chain"]["overheat_warn_55c"]
        qnx_before = [r for r in self.recs if r["protocol"] == "qnx" and r["ts"] < warn]
        self.assertEqual(len(qnx_before), 62)
        today = [s for s in self.truth["someip"] if B._day(s["ts"]) == B.TODAY_DAY]
        self.assertEqual(sum(1 for s in today if s["state"] == "down"), 3)

    def test_dtcs_active_today(self):
        codes = sorted(d["dtc"] for d in self.truth["dtcs"])
        self.assertEqual(codes, ["P0A80", "U0073", "U0100", "U0121", "U0140", "U0155", "U0415"])

    def test_converter_maps_every_key(self):
        _ing, report = TI.convert(self.recs)
        self.assertEqual(report["unmapped"], {})

    def test_oracle_file_matches_engine_truth(self):
        with open(B.ORACLE_PATH, encoding="utf-8") as fh:
            committed = json.load(fh)
        fresh = B.build_oracle(self.scn, self.truth, self.recs)
        self.assertEqual(committed["answers"], json.loads(json.dumps(fresh["answers"], default=str)))
        a = fresh["answers"]
        self.assertEqual(a["q2_efficiency"]["date"], "2026-10-21")
        self.assertEqual(a["q2_efficiency"]["runner_up_date"], "2026-10-14")
        self.assertEqual(a["q3_adas_yesterday"]["date"], "2026-10-20")
        self.assertEqual(a["q4_pre_overheat"]["warning_ts"], "2026-10-21T15:39:29Z")
        self.assertEqual(a["q8_qnx_before_warning"]["count_before_warning"], 62)


if __name__ == "__main__":
    unittest.main()
