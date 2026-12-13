"""Capability registry: supported metrics, aliases, abstentions with no substitution, per-vehicle support,
and support decided by the store's own schema and availability rows."""
from __future__ import annotations

import os
import shutil
import sqlite3
import tempfile
import unittest

from demo import registry as reg
from demo.pipeline import Pipeline
from demo.tests import helpers


class RegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        cls.reg = reg.get_registry(cls.db)
        cls.pipe = Pipeline(cls.db, llm=None)

    @classmethod
    def tearDownClass(cls):
        helpers.cleanup()

    def resolve(self, question, vehicle="ev_diag"):
        return self.reg.resolve(question, vehicle)

    # --- built from the store -----------------------------------------------------------
    def test_registry_is_built_from_the_store_schema(self):
        names = {m.canonical for m in self.reg.metrics()}
        self.assertEqual(names, {"speed_kmh", "soc_pct", "battery_temp_c", "energy_kwh_100km",
                                 "range_km", "compressor_power_w"})
        energy = self.reg.get("energy_kwh_100km")
        self.assertEqual(energy.column, "energy_kwh_100km")
        self.assertEqual(energy.unit, "kWh/100 km")
        self.assertEqual(energy.available_for, frozenset({"ev_diag", "synthetic"}))

    def test_a_signal_without_a_telemetry_column_is_not_registered(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "s.sqlite")
            shutil.copy(self.db, db)
            con = sqlite3.connect(db)
            con.execute("INSERT INTO signals VALUES ('tyre_pressure_kpa', 'Vehicle.Tyre.Pressure', 'kPa', "
                        "'tyre pressure', 'tyre pressure in kPa')")
            con.execute("INSERT INTO signal_availability VALUES ('tyre_pressure_kpa', 'synthetic-diag-v1', 1, 'x')")
            con.commit()
            con.close()
            r = reg.load_registry(db)
            self.assertIsNone(r.get("tyre_pressure_kpa"))
            self.assertEqual(r.resolve("tyre pressure", "ev_diag").kind, "unsupported")

    def test_support_follows_the_store_availability_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "s.sqlite")
            shutil.copy(self.db, db)
            con = sqlite3.connect(db)
            con.execute("UPDATE signal_availability SET available = 1 WHERE signal_id = 'energy_kwh_100km' "
                        "AND source_id = 'mache-A'")
            con.commit()
            con.close()
            r = reg.load_registry(db)
            res = r.resolve("energy consumption", "mach_e")
            self.assertEqual(res.kind, "supported")
            self.assertEqual(res.metric.canonical, "energy_kwh_100km")

    # --- supported metrics and aliases ----------------------------------------------------
    def test_supported_metrics(self):
        cases = {
            "What was the average battery temperature?": "battery_temp_c",
            "What was the daily average battery state of charge?": "soc_pct",
            "What was the average vehicle speed?": "speed_kmh",
            "What was the estimated range?": "range_km",
            "What was the energy consumption?": "energy_kwh_100km",
            "What was the compressor power?": "compressor_power_w",
        }
        for q, want in cases.items():
            with self.subTest(q=q):
                res = self.resolve(q)
                self.assertEqual(res.kind, "supported")
                self.assertEqual(res.metric.canonical, want)

    def test_aliases_resolve_to_the_same_metric(self):
        cases = {
            "pack temperature": "battery_temp_c",
            "battery level": "soc_pct",
            "charge level": "soc_pct",
            "soc": "soc_pct",
            "state of charge": "soc_pct",
            "efficiency": "energy_kwh_100km",
            "kwh": "energy_kwh_100km",
            "driving distance": "range_km",
            "speed": "speed_kmh",
        }
        for phrase, want in cases.items():
            with self.subTest(phrase=phrase):
                res = self.resolve(f"What was the {phrase} last week?")
                self.assertEqual(res.kind, "supported", res)
                self.assertEqual(res.metric.canonical, want)

    def test_no_metric_in_the_question(self):
        res = self.resolve("What was the daily average between 2026-10-03 and 2026-10-07?")
        self.assertEqual(res.kind, "none")
        self.assertEqual(res.mentions, ())
        r = self.pipe.ask("What was the daily average between 2026-10-03 and 2026-10-07?", "ev_diag")
        self.assertEqual(r["status"], "unsupported")
        self.assertIn("Name a signal", r["spoken"])

    # --- unsupported metrics: abstain, never substitute ----------------------------------
    def test_unsupported_metrics_abstain_and_name_the_metric(self):
        cases = {
            "What was the daily average battery voltage from 2026-10-03 to 2026-10-05?": "battery_voltage",
            "What was the daily average brake pressure from 2026-10-03 to 2026-10-05?": "brake_pressure",
            "What was the daily average tyre pressure from 2026-10-03 to 2026-10-05?": "tyre_pressure",
            "What was the daily average motor torque from 2026-10-03 to 2026-10-05?": "motor_torque",
            "What was the daily average cabin temperature from 2026-10-03 to 2026-10-05?": "cabin_temperature",
            "What was the daily average battery current from 2026-10-03 to 2026-10-05?": "battery_current",
        }
        for q, key in cases.items():
            with self.subTest(q=q):
                res = self.resolve(q)
                self.assertEqual(res.kind, "unsupported")
                self.assertIsNone(res.metric)
                r = self.pipe.ask(q, "ev_diag")
                self.assertEqual(r["status"], "unsupported")
                self.assertIsNone(r["envelope"]["signal_id"])
                self.assertIn(f"No {key} signal is recorded for this vehicle; available:", r["spoken"])
                self.assertIn("battery state of charge", r["spoken"])  # available metrics are listed

    def test_a_named_component_is_never_dropped(self):
        # "motor speed" must not answer with vehicle speed, nor "tyre pressure" with anything else.
        self.assertEqual(self.resolve("What was the motor speed?").kind, "unsupported")
        self.assertEqual(self.resolve("What was the cabin temperature?").kind, "unsupported")
        self.assertEqual(self.resolve("What was the battery cell voltage?").kind, "unsupported")

    def test_bare_quantity_with_a_component_only_metric_does_not_substitute(self):
        # "power" alone must not become compressor power; "temperature" alone must not become battery temp.
        self.assertEqual(self.resolve("What was the average power?").kind, "unsupported")
        self.assertEqual(self.resolve("What was the average temperature?").kind, "unsupported")

    def test_explain_with_unsupported_metric_abstains(self):
        r = self.pipe.ask("Why did the battery voltage drop between 2026-10-01 and 2026-10-28?", "ev_diag")
        self.assertEqual(r["status"], "unsupported")
        self.assertIn("battery_voltage", r["spoken"])
        self.assertIsNone(r["envelope"]["signal_id"])

    # --- one vehicle has the metric, another does not -------------------------------------
    def test_metric_present_for_one_vehicle_and_absent_for_another(self):
        res = self.reg.resolve("What was the energy consumption?", "mach_e")
        self.assertEqual(res.kind, "unavailable")
        self.assertEqual(res.metric.canonical, "energy_kwh_100km")
        r = self.pipe.ask("Show the energy consumption from 2026-10-01 to 2026-10-02.", "mach_e")
        self.assertEqual(r["status"], "signal_unavailable")
        self.assertIn("Energy consumption is not recorded for Mach-E", r["spoken"])
        self.assertIn("Recorded for this vehicle:", r["spoken"])
        self.assertIn("battery state of charge", r["spoken"])
        self.assertNotIn("energy consumption,", r["spoken"].split("Recorded for this vehicle:")[1])

        compressor = self.reg.resolve("What was the compressor power?", "synthetic")
        self.assertEqual(compressor.kind, "unavailable")  # registered, not recorded by this vehicle
        self.assertEqual(self.reg.resolve("What was the compressor power?", "ev_diag").kind, "supported")

    def test_mach_e_has_no_energy_and_the_synthetic_fleet_has_no_compressor(self):
        self.assertNotIn("energy consumption", self.reg.available_labels("mach_e"))
        self.assertNotIn("compressor power", self.reg.available_labels("synthetic"))

    # --- ambiguity -----------------------------------------------------------------------
    def test_two_metrics_in_one_question_are_not_merged(self):
        res = self.resolve("Compare the battery temperature with the cabin temperature.")
        self.assertEqual(res.kind, "unsupported")  # cabin temperature is not recorded: abstain


if __name__ == "__main__":
    unittest.main()
