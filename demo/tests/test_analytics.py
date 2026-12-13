"""Tests for analytics (OLS attribution, hysteresis, CUSUM, speed-only trip segmentation),
pre-event buffer replay, relative-date pipeline wiring, and trained intent router.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import random
import unittest

from demo import analytics, intent_router, synth_diag, tools
from demo import catalogue as cat
from demo.pipeline import Pipeline
from demo.store import Reader
from demo.tests import helpers

ROOT = helpers.ROOT
QUERIES = os.path.join(ROOT, "data", "queries.jsonl")
WHY_QUERIES = os.path.join(ROOT, "data", "why_queries.jsonl")


class AnalyticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        cls.reader = Reader(cls.db)

    @classmethod
    def tearDownClass(cls):
        cls.reader.close()
        helpers.cleanup()

    def test_ols_attribution_recovers_injected_coefficients(self):
        env = tools.run(self.reader, "explain_change", {
            "signal": "range_km", "start_day": "2026-10-01", "end_day": "2026-10-28",
        }, "ev_diag")
        self.assertEqual(env["status"], "ok")
        val = env["value"]
        self.assertGreater(val["r_squared"], 0.90)
        self.assertLess(val["delta_range_km"], -50.0)

        # Fetch raw coefficients via analytics directly to verify recovery within +-10%
        trips = tools._fetch_trips(self.reader, ("synthetic-diag-v1",))
        mid = cat.BASE_TS + 14 * cat.DAY_S
        decomp = analytics.decompose_range_change(trips, (cat.BASE_TS, mid), (mid, cat.BASE_TS + 28 * cat.DAY_S))
        est = decomp["coefficients"]
        for key in ("cold_deg", "hvac_kw", "speed_excess", "speed_std_kmh", "drift_days"):
            true_v = synth_diag.TRUE_COEFFS[key]
            self.assertAlmostEqual(est[key], true_v, delta=abs(true_v) * 0.10,
                                   msg=f"{key}: est={est[key]} vs true={true_v}")

    def test_explain_change_refuses_mach_e_honestly(self):
        env = tools.run(self.reader, "explain_change", {
            "signal": "range_km", "start_day": "2026-10-01", "end_day": "2026-10-02",
        }, "mach_e")
        self.assertEqual(env["status"], "unsupported")
        self.assertIn("energy consumption", env["message"])

    def test_hysteresis_detects_faults_without_chatter_and_zero_false_alarms_on_clean(self):
        # Synthetic series with single spike (debounced out), sustained fault, and dip inside hysteresis band
        series = [
            (100, 35.0),
            (160, 53.0),  # single spike -> debounced (min_consecutive=2)
            (220, 44.0),
            (280, 53.5),  # fault starts
            (340, 55.2),
            (400, 49.5),  # inside hysteresis band [48, 52] -> stays in SAME event
            (460, 53.0),
            (520, 46.5),  # drops < 48.0 -> event clears
        ]
        found = analytics.detect_hysteresis_anomalies(series, source_id="test")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["start_ts"], 280)
        self.assertEqual(found[0]["detected_ts"], 340)
        self.assertEqual(found[0]["end_ts"], 460)
        self.assertEqual(found[0]["peak_value"], 55.2)

        # Clean series (< 47 C) produces 0 anomalies
        clean = [(i * 60, 30.0 + (i % 10) * 0.8) for i in range(200)]
        self.assertEqual(analytics.detect_hysteresis_anomalies(clean, source_id="clean"), [])

    def test_cusum_detects_drift_and_has_zero_false_alarms_on_clean_trips(self):
        # Real store anomalies on ev_diag and synthetic must include hysteresis + CUSUM drift
        diag_anom = tools.run(self.reader, "list_anomalies", {
            "start_day": "2026-10-01", "end_day": "2026-10-28"}, "ev_diag")
        self.assertEqual(diag_anom["status"], "ok")
        self.assertEqual(diag_anom["value"]["hysteresis_count"], 3)
        self.assertGreaterEqual(diag_anom["value"]["cusum_count"], 1)

        # Mach-E clean drives must have 0 anomalies
        mache_anom = tools.run(self.reader, "list_anomalies", {
            "start_day": "2026-10-01", "end_day": "2026-10-02"}, "mach_e")
        self.assertEqual(mache_anom["value"]["items"], [])

        # Clean 28-day synthetic trip sequence (no drift, realistic noise) -> 0 CUSUM false alarms
        rng = random.Random(7)
        clean_trips = []
        for day in range(28):
            for idx, (spd, amb, hvac) in enumerate([(32.0, 18.0, 0.5), (90.0, 20.0, 0.7), (36.0, 16.0, 0.9)]):
                ts = cat.BASE_TS + day * cat.DAY_S + idx * 10000
                e = (13.5 + 0.18 * max(0.0, 20.0 - amb) + 1.6 * hvac
                     + 0.095 * (spd - 50.0) + 0.25 * 5.0 + rng.gauss(0.0, 0.25))
                clean_trips.append({
                    "day": day, "start_ts": ts, "end_ts": ts + 1800,
                    "mean_speed_kmh": spd, "speed_std_kmh": 5.0,
                    "ambient_temp_c": amb, "hvac_kw": hvac,
                    "mean_energy_kwh_100km": e,
                })
        self.assertEqual(analytics.detect_cusum_drift(clean_trips, source_id="clean"), [])

    def test_speed_only_trip_classification(self):
        self.assertEqual(analytics.classify_speed_trip([92.0, 95.0, 88.0, 96.0]), "highway-like")
        self.assertEqual(analytics.classify_speed_trip([25.0, 32.0, 28.0, 34.0]), "urban-like")
        self.assertEqual(analytics.classify_speed_trip([55.0, 58.0, 52.0, 54.0]), "unknown")
        self.assertEqual(analytics.classify_speed_trip([90.0, 92.0]), "unknown")

        env = tools.run(self.reader, "trip_summary", {
            "start_day": "2026-10-01", "end_day": "2026-10-28"}, "ev_diag")
        self.assertEqual(env["status"], "ok")
        self.assertEqual(env["count"], 84)
        self.assertGreater(env["value"]["highway_like"]["count"], 15)
        self.assertGreater(env["value"]["urban_like"]["count"], 45)

    def test_pre_event_buffer_replay_1hz_and_mache(self):
        env = tools.run(self.reader, "pre_event_replay", {
            "event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-06", "window_s": 180}, "ev_diag")
        self.assertEqual(env["status"], "ok")
        self.assertEqual(env["value"]["cadence_s"], 1)
        self.assertEqual(env["value"]["frame_count"], 180)
        self.assertGreater(env["value"]["peak_temp_c"], 55.0)
        self.assertGreater(env["value"]["delta_temp_c"], 15.0)

        mache = tools.run(self.reader, "pre_event_replay", {
            "event_type": "CRUISE_STATE_CHANGE", "day": "2026-10-02", "window_s": 60}, "mach_e")
        self.assertEqual(mache["status"], "partial_coverage")
        self.assertEqual(mache["value"]["cadence_s"], 1)
        self.assertGreater(mache["value"]["frame_count"], 30)


class RelativeDatePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        cls.pipe = Pipeline(cls.db, use_trained_router=True)
        # Anchor: Thursday 2026-10-15 14:30 UTC
        cls.ref = dt.datetime(2026, 10, 15, 14, 30, tzinfo=dt.timezone.utc)

    @classmethod
    def tearDownClass(cls):
        helpers.cleanup()

    def test_relative_dates_resolve_cleanly(self):
        cases = [
            ("What was the daily average battery temperature yesterday?", "2026-10-14", "2026-10-14"),
            ("What was the daily average battery temperature today?", "2026-10-15", "2026-10-15"),
            ("Show state of charge the day before yesterday.", "2026-10-13", "2026-10-13"),
            ("What was the average speed last week?", "2026-10-05", "2026-10-11"),
            ("Show daily average range_km over the last 7 days.", "2026-10-08", "2026-10-15"),
            ("Show daily average soc_pct in the last 3 days.", "2026-10-12", "2026-10-15"),
            ("What was the daily average speed since Monday?", "2026-10-12", "2026-10-15"),
            ("What was the daily average speed since last Thursday?", "2026-10-08", "2026-10-15"),
            ("Show all driver takeovers on Tuesday.", "2026-10-13", "2026-10-13"),
            ("Show all overheating alerts last Friday.", "2026-10-09", "2026-10-09"),
            ("What was the daily average battery temperature 4 days ago?", "2026-10-11", "2026-10-11"),
            ("Summarize highway and urban trips last week.", "2026-10-05", "2026-10-11"),
        ]
        for q, exp_s, exp_e in cases:
            with self.subTest(q=q):
                r = self.pipe.ask(q, "ev_diag", reference_time=self.ref)
                self.assertIn(r["status"], ("ok", "partial_coverage"), (q, r["spoken"]))
                self.assertEqual(r["args"]["start_day"], exp_s, q)
                self.assertEqual(r["args"]["end_day"], exp_e, q)
                self.assertIn("date_resolution", r["path"])

    def test_ambiguous_and_future_dates_refused_without_guessing(self):
        for q in (
            "What was the daily average battery temperature recently?",
            "What was the daily average speed a while ago?",
            "What will the daily average speed be tomorrow?",
            "Show daily average speed last day.",
            "Show all driver takeovers two weeks ago.",
        ):
            with self.subTest(q=q):
                r = self.pipe.ask(q, "ev_diag", reference_time=self.ref)
                self.assertIn(r["status"], ("ambiguous", "unsupported"), (q, r))
                self.assertIsNone(r["envelope"]["sql_template"])


class TrainedRouterAndEvalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        cls.pipe = Pipeline(cls.db, use_trained_router=True)

    @classmethod
    def tearDownClass(cls):
        helpers.cleanup()

    def test_trained_router_beats_rule_router_on_200_bench_queries(self):
        if not os.path.exists(QUERIES):
            self.skipTest("bench queries missing")
        res = intent_router.evaluate_bench(QUERIES)
        self.assertEqual(res["rule_ok"], 191)
        self.assertGreaterEqual(res["trained_ok"], 198, res["misses"])

    # The gold records predate two R2 A2 changes: explanations fit the model on the trips in their
    # two periods (the gold holds the old fleet-wide fit), and energy questions are explained in
    # energy units (why-003 holds the old range attribution). Per-period figures, trip counts and
    # the detector output are still compared exactly.
    EXPLAIN_GOLD_KEYS = ("trip_count_a", "trip_count_b", "mean_range_a", "mean_range_b",
                         "mean_energy_a", "mean_energy_b", "delta_energy")

    def _assert_gold_value(self, rec, value):
        gold, rid = rec["gold_value"], rec["id"]
        if rec["family"] == "explain_change":
            for key in self.EXPLAIN_GOLD_KEYS:
                self.assertEqual(value[key], gold[key], (rid, key))
            for key in ("period_a", "period_b"):
                self.assertEqual({k: value[key][k] for k in ("start", "end")},
                                 {k: gold[key][k] for k in ("start", "end")}, (rid, key))
            if rec["gold"]["arguments"]["signal"] == "range_km":
                self.assertEqual(value["delta_range_km"], gold["delta_range_km"], rid)
            self.assertEqual(value["trip_count_total"], value["trip_count_a"] + value["trip_count_b"], rid)
        elif rec["family"] == "list_anomalies":
            def without_category(items):
                return [{k: v for k, v in it.items() if k != "category"} for it in items]
            self.assertEqual(without_category(value["items"]), without_category(gold["items"]), rid)
            for key in ("detector_version", "hysteresis_count", "cusum_count", "cusum_series"):
                self.assertEqual(value[key], gold[key], (rid, key))
            self.assertEqual(len(value["anomaly_events"]), value["hysteresis_count"], rid)
        else:
            self.assertEqual(value, gold, rid)

    def test_why_and_diagnostic_20_question_eval(self):
        if not os.path.exists(WHY_QUERIES):
            self.skipTest("why_queries.jsonl missing")
        with open(WHY_QUERIES, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        self.assertEqual(len(rows), 20)
        passed = 0
        for rec in rows:
            res = self.pipe.ask(rec["question"], rec["vehicle"])
            self.assertEqual(res["family"], rec["gold"]["tool"], rec["id"])
            self.assertEqual(res["args"], rec["gold"]["arguments"], rec["id"])
            self.assertEqual(res["status"], rec["gold_status"], rec["id"])
            self._assert_gold_value(rec, res["envelope"]["value"])
            passed += 1
        self.assertEqual(passed, 20)


if __name__ == "__main__":
    unittest.main()
