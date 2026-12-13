"""Physics energy model for explain_change: closure against SOC-measured energy, component signs,
the decomposition, and a second scenario seed checked against the generator's own accounting."""
from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from unittest import mock

from demo import analytics as A
from demo import catalogue as cat
from demo import store as S
from demo import tools
from scenarios import engine as E
from scenarios import load_direct as LD

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPEC = A.VEHICLE_SPEC


def _series(speeds, accel=0.0, ambient=18.0, pack=20.0, hvac=0.5, pump=1.0, tyre=250.0, t0=0, dt=5,
            soc_start=90.0):
    """Synthetic emitted signals for a constant drive; SOC integrates the model's own energy so the
    measured SOC drop is consistent with the model."""
    n = len(speeds)
    ts = [float(t0 + i * dt) for i in range(n)]
    sig = {"speed_kmh": (ts, list(speeds)), "accel_ms2": (ts, [accel] * n),
           "hvac_kw": ([float(t0)], [hvac]), "ambient_c": ([float(t0)], [ambient]),
           "pack_temp_c": ([float(t0)], [pack]), "tyre_kpa": ([float(t0)], [tyre]),
           "pump_on": ([float(t0)], [pump]), "soc_pct": ([], [])}
    comp = A.energy_components_for_period(sig, t0, t0 + n * dt + 1)
    soc_end = soc_start - 100.0 * comp["modelled_kwh"] / SPEC["capacity_kwh"]
    sig["soc_pct"] = ([ts[0], ts[-1]], [soc_start, soc_end])
    return sig


class PhysicsModelTests(unittest.TestCase):
    def test_closure_is_near_100_when_soc_follows_the_model(self):
        sig = _series([30.0] * 240, accel=0.0)
        out = A.energy_components_for_period(sig, 0, 240 * 5 + 1)
        self.assertGreater(out["closure_pct"], 99.0)
        self.assertLess(out["closure_pct"], 101.0)

    def test_regeneration_gives_a_negative_inertia_component(self):
        sig = _series([40.0] * 60, accel=-1.0)
        out = A.energy_components_for_period(sig, 0, 60 * 5 + 1)
        self.assertLess(out["components_kwh"]["inertia"], 0.0)

    def test_cold_battery_term_is_zero_when_warm_and_positive_when_cold(self):
        warm = A.energy_components_for_period(_series([50.0] * 120, pack=25.0), 0, 120 * 5 + 1)
        cold = A.energy_components_for_period(_series([50.0] * 120, pack=0.0), 0, 120 * 5 + 1)
        self.assertEqual(warm["components_kwh"]["cold_battery"], 0.0)
        self.assertGreater(cold["components_kwh"]["cold_battery"], 0.0)

    def test_pump_off_removes_the_pump_load(self):
        on = A.energy_components_for_period(_series([30.0] * 120, pump=1.0), 0, 120 * 5 + 1)
        off = A.energy_components_for_period(_series([30.0] * 120, pump=0.0), 0, 120 * 5 + 1)
        self.assertGreater(on["components_kwh"]["auxiliary"], off["components_kwh"]["auxiliary"])

    def test_no_driving_is_refused(self):
        with self.assertRaises(ValueError):
            A.energy_components_for_period({"speed_kmh": ([], []), "accel_ms2": ([], []), "hvac_kw": ([], []),
                                            "ambient_c": ([], []), "pack_temp_c": ([], []),
                                            "tyre_kpa": ([], []), "pump_on": ([], []),
                                            "soc_pct": ([], [])}, 0, 10)


class DecompositionTests(unittest.TestCase):
    def test_hvac_only_change_is_attributed_to_hvac(self):
        a = _series([30.0] * 240, hvac=0.5, t0=0)
        b = _series([30.0] * 240, hvac=2.5, t0=100000)
        merged = {k: (list(a[k][0]) + list(b[k][0]), list(a[k][1]) + list(b[k][1]))
                  for k in a if a[k] is not None and k != "soc_pct"}
        merged["soc_pct"] = (list(a["soc_pct"][0]) + list(b["soc_pct"][0]),
                             list(a["soc_pct"][1]) + list(b["soc_pct"][1]))
        trips = [{"mean_range_km": 330.0, "mean_energy_kwh_100km": 18.0}]
        trips_b = [{"mean_range_km": 200.0, "mean_energy_kwh_100km": 30.0}]
        out = A.physics_decomposition(merged, (0, 240 * 5 + 1), (100000, 100000 + 240 * 5 + 1), trips, trips_b)
        top = out["factors"][0]
        self.assertEqual(top["id"], "hvac_kw")
        self.assertGreater(top["share_pct"], 90.0)
        self.assertGreater(top["delta_energy"], 0.0)

    def test_components_sum_to_the_measured_change(self):
        a = _series([25.0] * 240, pack=15.0, t0=0)
        b = _series([70.0] * 240, pack=2.0, t0=100000)
        merged = {k: (list(a[k][0]) + list(b[k][0]), list(a[k][1]) + list(b[k][1])) for k in a}
        out = A.physics_decomposition(merged, (0, 240 * 5 + 1), (100000, 100000 + 240 * 5 + 1),
                                      [{"mean_range_km": 300.0, "mean_energy_kwh_100km": 18.0}],
                                      [{"mean_range_km": 200.0, "mean_energy_kwh_100km": 30.0}])
        self.assertAlmostEqual(out["factor_sum"] + out["unexplained"], out["delta_range_km"], delta=0.2)
        self.assertLess(abs(out["unexplained_energy_pct"]), 2.0)


class SecondSeedTests(unittest.TestCase):
    """range_drop_2wk with seed 23 (not the oracle seed). The tool's shares are compared with the
    generator's own accounting for the same seed, so this is not tuned to the oracle numbers."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="seed-attr-")
        os.makedirs(os.path.join(cls.tmp, "yaml"))
        scn = E.load_scenario(os.path.join(ROOT, "scenarios", "yaml", "range_drop_2wk.yaml"))
        scn["seed"] = 23
        scn["name"] = "range_drop_2wk_seed23"
        import yaml
        with open(os.path.join(cls.tmp, "yaml", "range_drop_2wk_seed23.yaml"), "w", encoding="utf-8") as fh:
            yaml.safe_dump(scn, fh)
        cls.scn = scn
        truth = E.simulate(scn, noise=False, account=True)
        timeline = os.path.join(cls.tmp, "t.jsonl")
        E.write_jsonl(E.simulate(scn)["records"], timeline)
        db = os.path.join(cls.tmp, "s.sqlite")
        with mock.patch.object(LD, "HERE", cls.tmp):
            LD.load("range_drop_2wk_seed23", db_path=db, timeline=timeline)
        cls.reader = S.Reader(db, max_rows=10_000_000, max_ms=600_000)
        cls.key = LD.vehicle_key("range_drop_2wk_seed23")
        cls.truth = truth["truth"]

    @classmethod
    def tearDownClass(cls):
        cls.reader.close()
        cat.VEHICLES.pop(cls.key, None)
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _truth_shares(self):
        bd, days = self.truth["energy_breakdown_kwh"], self.truth["days"]
        def week(rng):
            k = {c: 0.0 for c in ("rolling", "aero", "inertia", "cold_battery", "auxiliary", "pump", "hvac")}
            km = 0.0
            for d in rng:
                for c in k:
                    k[c] += bd[str(d)].get(c, 0.0)
                km += days[str(d)]["distance_km"]
            per = {"motion": (k["rolling"] + k["aero"]) / km * 100, "inertia": k["inertia"] / km * 100,
                   "cold_battery": k["cold_battery"] / km * 100, "auxiliary": (k["auxiliary"] + k["pump"]) / km * 100,
                   "hvac": k["hvac"] / km * 100}
            return per
        w1, w2 = week(range(0, 7)), week(range(7, 14))
        d = {c: w2[c] - w1[c] for c in w1}
        tot = sum(d.values())
        return {c: 100.0 * d[c] / tot for c in d}

    def test_closure_and_shares_follow_the_generator(self):
        env = tools.run(self.reader, "explain_change",
                        {"signal": "range_km", "start_day": "2026-10-01", "end_day": "2026-10-14"}, self.key)
        v = env["value"]
        self.assertEqual(v["model"], "physics_energy_model")
        self.assertLess(v["delta_range_km"], -50.0)
        for wk in ("period_a", "period_b"):
            self.assertLess(abs(v["closure"][wk]["closure_pct"] - 100.0), 5.0)
        truth = self._truth_shares()
        tool = {f["id"]: f["delta"] / v["delta"] * 100.0 for f in v["factors"]}
        pairs = {"hvac_kw": truth["hvac"], "cold_deg": truth["cold_battery"],
                 "speed_profile": truth["motion"], "driving_style": truth["inertia"],
                 "auxiliary_and_other": truth["auxiliary"]}
        for fid, exp in pairs.items():
            self.assertLess(abs(tool[fid] - exp), 3.0, (fid, tool[fid], exp))


if __name__ == "__main__":
    unittest.main()
