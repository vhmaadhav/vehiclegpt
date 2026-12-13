"""Direct load into the demo-store schema and the oracle check, on small scenarios."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from demo import store as S  # noqa: E402
from demo import tools as T  # noqa: E402
from scenarios import engine as E  # noqa: E402
from scenarios import load_direct as L  # noqa: E402


class TestDirectLoad(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def _load(self, name):
        scn = E.load_scenario(os.path.join(ROOT, "scenarios", "yaml", f"{name}.yaml"))
        tl = os.path.join(self.tmp, f"{name}.jsonl")
        E.write_jsonl(E.simulate(scn)["records"], tl)
        db = os.path.join(self.tmp, f"{name}.sqlite")
        return L.load(name, db_path=db, timeline=tl), db

    def test_overheat_store_has_trip_events_and_prevent_buffer(self):
        info, db = self._load("battery_overheat")
        self.assertEqual(info["trips_derived"], 1)
        self.assertEqual(info["events"], 1)
        self.assertEqual(info["pre_event_frames"], 181)

    def test_tools_read_the_loaded_store(self):
        info, db = self._load("battery_overheat")
        reader = S.Reader(db, max_rows=1_000_000, max_ms=60_000)
        try:
            env = T.run(reader, "pre_event_replay",
                        {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-01", "window_s": 180},
                        info["vehicle_key"])
        finally:
            reader.close()
        self.assertEqual(env["status"], "ok")
        self.assertEqual(env["value"]["event_time"], "2026-10-01 15:36")

    def test_city_highway_store_counts_trips_by_speed(self):
        info, db = self._load("dtc_storm_someip_outage")
        reader = S.Reader(db, max_rows=1_000_000, max_ms=60_000)
        try:
            env = T.run(reader, "trip_summary", {"start_day": "2026-10-01", "end_day": "2026-10-01"},
                        info["vehicle_key"])
        finally:
            reader.close()
        self.assertEqual(env["count"], 1)


if __name__ == "__main__":
    unittest.main()
