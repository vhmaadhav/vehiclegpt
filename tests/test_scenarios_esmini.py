"""esmini bridge: CSV parsing, event detection, timeline schema, determinism, oracles.

The offline tests use the committed CSV sample (scenarios/esmini/samples/) and synthetic tracks.
The live test runs esmini headless and is skipped unless ESMINI_HOME points at an unpacked release.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scenarios import engine as E  # noqa: E402
from scenarios import esmini_bridge as B  # noqa: E402

SAMPLE = os.path.join(ROOT, "scenarios", "esmini", "samples", "cut_in_hard_brake_sample.csv")
XODR_3KM = B.SCENARIOS["cut_in_hard_brake"]["xodr"]
ORACLE_DIR = os.path.join(ROOT, "scenarios", "oracles")
ALLOWED_PROTOCOLS = {"canfd", "uds", "someip", "vhal", "qnx", "adas", "camera", "can"}
KNOWN_UNITS = {p[1] for p in E.SIG.values()} | {u for _, u in B.ESM_SIG.values()} | {
    "°C", "%", "W", "kPa", "km", "kWh/100 km"}


def _track(speeds_ms, accels, lane_ids=None, offsets=None, collisions=None, dt=0.05):
    n = len(speeds_ms)
    return {
        "t": [round(i * dt, 6) for i in range(n)],
        "speed": list(speeds_ms), "accel": list(accels),
        "s": [0.0] * n, "t_lat": [0.0] * n,
        "lane_id": list(lane_ids or [-1] * n), "lane_offset": list(offsets or [0.0] * n),
        "heading_rel": [0.0] * n,
        "collision_other": list(collisions or [[] for _ in range(n)]),
        "name": "Ego",
    }


class TestParse(unittest.TestCase):
    def test_sample_parses_ego_track(self):
        tr = B.parse_csv(SAMPLE)
        self.assertEqual(tr["name"], "Ego")
        self.assertEqual(len(tr["t"]), 141)
        self.assertAlmostEqual(tr["speed"][0], 27.78, places=2)
        self.assertEqual(set(tr["lane_id"][:5]), {-1})
        self.assertAlmostEqual(tr["t"][-1], 14.0, places=3)

    def test_sample_is_small(self):
        self.assertLessEqual(os.path.getsize(SAMPLE), 100 * 1024)

    def test_missing_ego_is_an_error(self):
        with self.assertRaises(ValueError):
            B.parse_csv(SAMPLE, ego_name="NoSuchVehicle")

    def test_lane_half_widths_from_opendrive(self):
        hw = B.lane_half_widths(XODR_3KM)
        self.assertEqual(hw[-1], 2.0)
        self.assertEqual(hw[0], 1.5)


class TestEvents(unittest.TestCase):
    def test_hard_brake_on_sample(self):
        tr = B.parse_csv(SAMPLE)
        evs = B.detect_events(tr, B.lane_half_widths(XODR_3KM))
        hb = [e for e in evs if e["event"] == "HARD_BRAKE"]
        self.assertEqual(len(hb), 1)
        self.assertGreater(hb[0]["speed_kmh"], 90.0)
        self.assertLess(hb[0]["decel_ms2"], -6.0)
        self.assertTrue(all(e["event"] != "LANE_DEPARTURE" for e in evs))

    def test_no_event_below_threshold(self):
        n = 200
        tr = _track([20.0] * n, [-5.9] * n)
        self.assertEqual(B.detect_events(tr, {-1: 2.0}), [])

    def test_hard_brake_is_one_event_per_episode(self):
        acc = [0.0] * 10 + [-7.0] * 20 + [0.0] * 10 + [-6.5] * 5 + [0.0] * 5
        tr = _track([25.0] * len(acc), acc)
        hb = [e for e in B.detect_events(tr, {-1: 2.0}) if e["event"] == "HARD_BRAKE"]
        self.assertEqual(len(hb), 2)
        self.assertAlmostEqual(hb[0]["t"], 0.5, places=3)

    def test_lane_departure_and_return_rearms(self):
        offs = [0.0] * 20 + [2.6] * 20 + [0.0] * 20 + [2.3] * 20 + [0.0] * 10
        tr = _track([27.78] * len(offs), [0.0] * len(offs), offsets=offs)
        ld = [e for e in B.detect_events(tr, {-1: 2.0}) if e["event"] == "LANE_DEPARTURE"]
        self.assertEqual(len(ld), 2)
        self.assertEqual(ld[0]["lane_id"], -1)

    def test_lane_change_is_not_a_departure(self):
        n = 60
        lanes = [-1] * 20 + [-2] * 40
        offs = [0.0] * 20 + [2.5] + [0.0] * 39   # the lane-change sample is off-centre; then centred in -2
        tr = _track([27.78] * n, [0.0] * n, lane_ids=lanes, offsets=offs)
        self.assertEqual([e for e in B.detect_events(tr, {-1: 2.0, -2: 2.0}) if e["event"] == "LANE_DEPARTURE"], [])

    def test_collision_rising_edge(self):
        n = 30
        coll = [[] for _ in range(n)]
        for i in range(10, 14):
            coll[i] = ["OverTaker"]
        tr = _track([10.0] * n, [0.0] * n, collisions=coll)
        ce = [e for e in B.detect_events(tr, {-1: 2.0}) if e["event"] == "COLLISION"]
        self.assertEqual(len(ce), 1)
        self.assertEqual(ce[0]["other"], "OverTaker")


class TestTimeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = B.SCENARIOS["cut_in_hard_brake"]
        cls.res = B.process(SAMPLE, spec["xodr"], "cut_in_hard_brake", spec["class"], spec["phases"])

    def test_schema_validity(self):
        recs = self.res["records"]
        ts = [r["ts"] for r in recs]
        self.assertEqual(ts, sorted(ts))
        for r in recs:
            self.assertIn(r["protocol"], ALLOWED_PROTOCOLS)
            self.assertEqual(set(r.keys()), {"ts", "protocol", "payload"})
            p = r["payload"]
            if "vss" in p:
                self.assertEqual(set(p.keys()), {"vss", "value", "unit"})
                self.assertIn(p["unit"], KNOWN_UNITS)
                self.assertIsInstance(p["value"], float)
            else:
                self.assertIn("event", p)
            self.assertEqual(round(r["ts"], 3), r["ts"])
        self.assertGreater(ts[0], 1.7e9)  # epoch seconds

    def test_events_are_in_timeline_with_speed(self):
        adas = [r["payload"] for r in self.res["records"] if r["protocol"] == "adas"]
        self.assertEqual([p["event"] for p in adas], ["HARD_BRAKE"])
        self.assertIn("speed_kmh", adas[0])
        self.assertIn("decel_ms2", adas[0])

    def test_energy_signals_present(self):
        vss = {r["payload"]["vss"] for r in self.res["records"] if "vss" in r["payload"]}
        for path in (E.SIG["soc"][0], E.SIG["pack_temp"][0], E.SIG["range"][0], E.SIG["energy"][0]):
            self.assertIn(path, vss)
        for path, _, _ in (B.ESM_SIG[k] + ("",) for k in ("road_s", "road_t", "lane_id", "lane_offset", "heading_rel")):
            self.assertIn(path, vss)

    def test_no_gps_or_world_position(self):
        vss = {r["payload"]["vss"] for r in self.res["records"] if "vss" in r["payload"]}
        self.assertFalse([v for v in vss if re.search(r"(?i)latitude|longitude|position|gps|world", v)])

    def test_determinism(self):
        spec = B.SCENARIOS["cut_in_hard_brake"]
        again = B.process(SAMPLE, spec["xodr"], "cut_in_hard_brake", spec["class"], spec["phases"])
        self.assertEqual(json.dumps(self.res["records"], sort_keys=True), json.dumps(again["records"], sort_keys=True))

    def test_write_jsonl_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.jsonl")
            B.write_jsonl(self.res["records"], p)
            with open(p, encoding="utf-8") as fh:
                back = [json.loads(line) for line in fh]
            self.assertEqual(back, json.loads(json.dumps(self.res["records"])))


class TestScenarioFiles(unittest.TestCase):
    def test_xosc_files_are_openscenario_and_roads_exist(self):
        for name, spec in B.SCENARIOS.items():
            root = ET.parse(spec["xosc"]).getroot()
            self.assertEqual(root.tag, "OpenSCENARIO", name)
            logic = root.find("RoadNetwork/LogicFile").get("filepath")
            road = os.path.normpath(os.path.join(os.path.dirname(spec["xosc"]), logic))
            self.assertTrue(os.path.exists(road), road)
            self.assertEqual(os.path.abspath(road), os.path.abspath(spec["xodr"]), name)

    def test_city_highway_mix_is_about_ten_minutes(self):
        root = ET.parse(B.SCENARIOS["city_highway_mix"]["xosc"]).getroot()
        stop = root.find("Storyboard/StopTrigger").find(".//SimulationTimeCondition")
        self.assertEqual(float(stop.get("value")), 600.0)


class TestOracleFiles(unittest.TestCase):
    def test_committed_oracles_have_expected_shape(self):
        for name in B.SCENARIOS:
            path = os.path.join(ORACLE_DIR, f"esmini_{name}.json")
            if not os.path.exists(path):
                self.skipTest(f"{path} not generated yet")
            with open(path, encoding="utf-8") as fh:
                o = json.load(fh)
            self.assertEqual(o["scenario"], name)
            self.assertIn("HARD_BRAKE", o["events"])
            self.assertIn("energy_by_phase", o)


class TestEngineMirror(unittest.TestCase):
    def test_pack_constants_match_engine(self):
        # The pack and energy-average lines in esmini_bridge.energy_run repeat engine.simulate. Check the
        # constants they use are the engine's defaults.
        veh = E.VEHICLE_DEFAULTS
        self.assertEqual(veh["heat_fraction"], 0.03)
        self.assertEqual(veh["h_pump_on_w_per_k"], 150.0)
        self.assertEqual(veh["pack_c_kj_per_k"], 150.0)
        self.assertEqual(veh["energy_tau_s"], 300.0)

    def test_energy_run_uses_engine_step(self):
        # 1 s at a constant 20 m/s on flat ground must cost what the engine step costs.
        veh = dict(E.VEHICLE_DEFAULTS)
        st = E._State(veh)
        st.ambient, st.hvac_kw, st.tyre_bar = B.AMBIENT_C, B.HVAC_KW, veh["nominal_bar"]
        st.temp = B.PACK_START_C          # the cold-pack loss factor depends on pack temperature
        st.v_ms, st.accel = 20.0, 0.0
        direct, _, _ = E._drive_second(st, veh, 0.0)
        tr = _track([20.0] * 40, [0.0] * 40)
        run = B.energy_run(tr, [("highway", 0.0, 1e9)], "mirror", noise=False)
        self.assertEqual(run["seconds"], 1)
        self.assertAlmostEqual(run["by_phase"]["highway"]["energy_kwh"], direct, places=5)


@unittest.skipUnless(os.environ.get("ESMINI_HOME"), "ESMINI_HOME not set; live esmini test skipped")
class TestLiveEsmini(unittest.TestCase):
    def _run(self, name):
        spec = B.SCENARIOS[name]
        with tempfile.TemporaryDirectory() as d:
            csv_path = os.path.join(d, f"{name}.csv")
            B.run_esmini(spec["xosc"], csv_path, os.path.join(d, f"{name}.log"))
            return B.process(csv_path, spec["xodr"], name, spec["class"], spec["phases"])

    def test_cut_in_matches_oracle(self):
        res = self._run("cut_in_hard_brake")
        counts = {}
        for e in res["events"]:
            counts[e["event"]] = counts.get(e["event"], 0) + 1
        self.assertEqual(counts.get("HARD_BRAKE"), 1)
        self.assertNotIn("LANE_DEPARTURE", counts)
        self.assertNotIn("COLLISION", counts)
        with open(os.path.join(ORACLE_DIR, "esmini_cut_in_hard_brake.json"), encoding="utf-8") as fh:
            o = json.load(fh)
        self.assertAlmostEqual(res["events"][0]["t"], o["events"]["HARD_BRAKE"]["t_s"][0], places=3)

    def test_lane_departure_matches_oracle(self):
        res = self._run("lane_departure")
        ld = [e for e in res["events"] if e["event"] == "LANE_DEPARTURE"]
        self.assertEqual(len(ld), 1)
        with open(os.path.join(ORACLE_DIR, "esmini_lane_departure.json"), encoding="utf-8") as fh:
            o = json.load(fh)
        self.assertAlmostEqual(ld[0]["t"], o["events"]["LANE_DEPARTURE"]["t_s"][0], places=3)

    def test_city_highway_mix_has_no_events_and_matches_energy(self):
        res = self._run("city_highway_mix")
        self.assertEqual(res["events"], [])
        with open(os.path.join(ORACLE_DIR, "esmini_city_highway_mix.json"), encoding="utf-8") as fh:
            o = json.load(fh)
        got = res["energy"]["by_phase"]
        for ph in ("city", "highway"):
            self.assertAlmostEqual(got[ph]["kwh_per_100km"], o["energy_by_phase"][ph]["kwh_per_100km"], places=3)


if __name__ == "__main__":
    unittest.main()
