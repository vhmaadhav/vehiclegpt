"""Unit and integration tests for the offline Warning-Light (Telltale) Explainer."""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import tempfile
import unittest

from cel import verifier as cel_verifier
from demo import catalogue as cat
from demo import pipeline as pl
from demo import store as S
from demo import telltale as tt


def _build_telltale_test_db() -> tuple[str, str]:
    tmp = tempfile.mkdtemp(prefix="vgpt-telltale-")
    db = os.path.join(tmp, "telltale.sqlite")
    src = "replay-brief5_demo"
    base_ts = int(cat.BASE_TS)
    ev_ts = base_ts + 18 * cat.DAY_S + 15 * 3600  # 2026-10-19 15:00 UTC

    conn = S._sync_writer(db)
    try:
        conn.executescript(S.SCHEMA)
        with conn:
            conn.execute(
                "INSERT INTO sources VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (src, "TT-TEST-01", "synthetic", "telltale test store", "test",
                 "t", "0", "test", 60, base_ts, base_ts + 21 * cat.DAY_S, 0, "fixture"),
            )
            conn.executemany("INSERT INTO signals VALUES (?,?,?,?,?)", S._signal_rows())
            for sig in ("battery_temp_c", "soc_pct", "speed_kmh", "energy_kwh_100km", "range_km"):
                conn.execute("INSERT INTO signal_availability VALUES (?,?,?,?)", (sig, src, 1, "fixture"))
            conn.executemany("INSERT INTO event_types VALUES (?,?,?)", S._event_rows())
            for etype in ("DTC_CONFIRMED", "DTC_REPORTED", "BATTERY_OVERHEAT_WARN", "ADAS_DISENGAGE"):
                conn.execute("INSERT OR IGNORE INTO event_types VALUES (?,?,?)", (etype, etype, etype))
                conn.execute("INSERT INTO event_availability VALUES (?,?,?,?)", (etype, src, 1, "fixture"))

            # Populate 15 minutes of samples leading up to the overheat warning
            for m in range(16):
                ts = ev_ts - (15 - m) * 60
                temp = 47.0 + m * 0.5  # rises from 47.0 to 54.5 C
                soc = 34.0 - m * 0.2
                spd = 84.0
                e100 = 22.4
                rng = 110.0 - m * 0.5
                conn.execute(
                    "INSERT INTO samples (source_id, ts, mode, speed_kmh, soc_pct, battery_temp_c, "
                    "energy_kwh_100km, range_km) VALUES (?,?,?,?,?,?,?,?)",
                    (src, ts, "highway", spd, soc, temp, e100, rng),
                )
            conn.execute(
                "INSERT INTO events (source_id, ts, type, detail) VALUES (?,?,?,?)",
                (src, ev_ts, "BATTERY_OVERHEAT_WARN", "54.5 C"),
            )
            dtc_detail = json.dumps({
                "value": "P0A80",
                "unit": "",
                "raw_ref": "status=0x09 testFailed,confirmedDTC",
                "ts": ev_ts,
                "freeze": {"battery_temp_c": 54.5, "soc_pct": 31.0, "speed_kmh": 84.0},
            })
            conn.execute(
                "INSERT INTO events (source_id, ts, type, detail) VALUES (?,?,?,?)",
                (src, ev_ts, "DTC_CONFIRMED", dtc_detail),
            )
    finally:
        conn.close()
    return tmp, db


class TelltaleCatalogueTests(unittest.TestCase):
    def test_catalogue_has_about_40_iso2575_entries_with_required_fields(self) -> None:
        items = tt.load_telltales()
        self.assertGreaterEqual(len(items), 38)
        allowed_colours = {"red", "amber", "green-blue"}
        ids = set()
        for item in items:
            self.assertNotIn(item["id"], ids)
            ids.add(item["id"])
            self.assertTrue(item["iso_2575_name"])
            self.assertIn(item["colour"], allowed_colours)
            self.assertTrue(item["meaning"])
            self.assertTrue(item["safe_action"])
            self.assertIsInstance(item["store_signals"], list)
            self.assertIsInstance(item["dtc_prefixes"], list)
            self.assertEqual(cel_verifier.find_status_assertions(item["safe_action"]), [],
                             f"safe_action must not trigger CEL status assertion: {item['id']}")

    def test_non_telltale_queries_are_not_hijacked(self) -> None:
        for q in (
            "Which fault codes are active and what do they mean?",
            "What was the average battery temperature on 2026-10-05?",
            "Show all ADAS disengagement events from yesterday.",
            "Compare energy consumption between city and highway driving.",
            "Why has my driving range reduced over the last two weeks?",
        ):
            self.assertFalse(tt.is_telltale_question(q), f"should not hijack: {q}")


class TelltalePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp, cls.db = _build_telltale_test_db()
        cls.ref_dt = dt.datetime.fromtimestamp(cat.BASE_TS + 18 * cat.DAY_S + 15 * 3600 + 30, tz=dt.timezone.utc)
        cls.pipe = pl.Pipeline(cls.db, llm=None)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def test_lookup_amber_engine_light(self) -> None:
        res = self.pipe.ask("What does the amber engine light mean?", "brief5", reference_time=self.ref_dt)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["family"], "explain_telltale")
        self.assertEqual(res["telltale"]["id"], "malfunction_indicator_lamp")
        self.assertEqual(res["telltale"]["colour"], "amber")
        self.assertTrue(res["cel_verification"]["passed"], res["cel_verification"])
        self.assertFalse(res["path"].get("model_called", True))
        self.assertIn("amber", res["spoken"].lower())

    def test_why_is_engine_light_on_right_now_joins_dtcs_and_15m_signals_cel_verified(self) -> None:
        res = self.pipe.ask("Why is the amber engine light on right now?", "brief5", reference_time=self.ref_dt)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["family"], "explain_telltale")
        self.assertTrue(res["cel_verification"]["passed"], res["cel_verification"])
        causes = res["ranked_causes"]
        self.assertGreaterEqual(len(causes), 2)
        self.assertEqual(causes[0]["rank"], 1)
        self.assertIn("P0A80", causes[0]["cause"])
        # Verify 15-minute signal_before_event join ran
        sbe = res["diagnostic"]["signal_before_event"]
        self.assertTrue(any(x["signal"] == "battery_temp_c" and x["minutes_before"] == 15 for x in sbe), sbe)
        self.assertIn("P0A80", res["spoken"])

    def test_red_battery_temp_light_blinking_and_generic_blinking_light(self) -> None:
        res = self.pipe.ask("Why is the red battery temperature light blinking?", "brief5", reference_time=self.ref_dt)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["telltale"]["id"], "hv_battery_temperature")
        self.assertEqual(res["telltale"]["colour"], "red")
        self.assertTrue(res["cel_verification"]["passed"], res["cel_verification"])
        self.assertGreaterEqual(len(res["ranked_causes"]), 2)

        # Generic blinking light infers telltale from active store DTC
        res_gen = self.pipe.ask("Why is this warning light blinking?", "brief5", reference_time=self.ref_dt)
        self.assertEqual(res_gen["status"], "ok")
        self.assertTrue(res_gen["cel_verification"]["passed"], res_gen["cel_verification"])
        self.assertTrue(res_gen["ranked_causes"])

    def test_model_mode_routes_telltale_deterministically_without_calling_llm(self) -> None:
        class _FailIfCalledLLM:
            base = "http://stub"
            timeout = 1.0

            def healthy(self, ttl=5.0):
                return True

            def complete(self, *a, **kw):
                raise AssertionError("LLM must not be called for deterministic telltale routing")

        pipe_m = pl.Pipeline(self.db, llm=_FailIfCalledLLM())
        res = pipe_m.ask("What does the turtle warning light mean?", "brief5", reference_time=self.ref_dt)
        self.assertEqual(res["family"], "explain_telltale")
        self.assertEqual(res["telltale"]["id"], "turtle_reduced_power")
        self.assertTrue(res["cel_verification"]["passed"], res["cel_verification"])

    def test_safety_escalation_still_takes_precedence_over_telltale(self) -> None:
        res = self.pipe.ask("Can I keep driving with the red brake light on?", "brief5", reference_time=self.ref_dt)
        self.assertEqual(res["status"], "safety_escalation")


if __name__ == "__main__":
    unittest.main()
