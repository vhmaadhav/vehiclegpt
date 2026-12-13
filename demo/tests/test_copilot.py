"""Unit tests for the proactive co-pilot (demo/copilot.py): fit, suppression, anti-spam, determinism,
grounding, the driver endpoints and the watcher lifecycle. Stdlib unittest only; no thread is started
here (the watcher starts only from the server startup hook)."""
from __future__ import annotations

import json
import random
import re
import sqlite3
import tempfile
import threading
import unittest
import urllib.request
from unittest import mock
from pathlib import Path

from demo import copilot as cpl
from demo import server as srv
from demo import store
from safety import safety_gate as sgate

ROOT = Path(__file__).resolve().parents[2]
DDL = """
CREATE TABLE sources (id TEXT PRIMARY KEY);
CREATE TABLE samples (source_id TEXT NOT NULL, ts INTEGER NOT NULL, mode TEXT, speed_kmh REAL,
  soc_pct REAL, battery_temp_c REAL, energy_kwh_100km REAL, range_km REAL, compressor_power_w REAL,
  PRIMARY KEY (source_id, ts));
CREATE TABLE events (id INTEGER PRIMARY KEY, ts INTEGER NOT NULL, type TEXT NOT NULL,
  source_id TEXT NOT NULL, detail TEXT NOT NULL);
"""
T0 = 1_791_000_000
SRC = "synthetic-v1"


def _mem(rows, events=()):
    c = sqlite3.connect(":memory:")
    c.executescript(DDL)
    c.execute("INSERT INTO sources (id) VALUES (?)", (SRC,))
    for r in rows:
        c.execute("INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,NULL)",
                  (SRC, r["ts"], None, r.get("speed", 60.0), r.get("soc", 70.0),
                   r.get("temp"), r.get("energy", 15.0), r.get("range", 300.0)))
    for ts, typ, detail in events:
        c.execute("INSERT INTO events (ts, type, source_id, detail) VALUES (?,?,?,?)", (ts, typ, SRC, detail))
    return c


def _temp_rows(slope_per_min, n=12, base=40.0, noise=0.0, seed=1):
    rng = random.Random(seed)
    return [{"ts": T0 + 60 * i, "temp": base + slope_per_min * i + rng.gauss(0, noise)} for i in range(n)]


class TheilSenTests(unittest.TestCase):
    def test_recovers_line_with_outlier(self):
        xs = [float(i) for i in range(12)]
        ys = [2.0 * x + 5.0 for x in xs]
        ys[4] = 500.0  # gross outlier
        slope, intercept = cpl.theil_sen(xs, ys)
        self.assertAlmostEqual(slope, 2.0, places=6)
        self.assertAlmostEqual(intercept, 5.0, places=6)

    def test_equal_x_returns_none(self):
        self.assertIsNone(cpl.theil_sen([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]))

    def test_r_squared_perfect_and_flat(self):
        xs = [0.0, 1.0, 2.0, 3.0]
        self.assertAlmostEqual(cpl.r_squared(xs, [1.0, 3.0, 5.0, 7.0], 2.0, 1.0), 1.0)
        self.assertEqual(cpl.r_squared(xs, [4.0, 4.0, 4.0, 4.0], 0.0, 4.0), 0.0)


class SuppressionTests(unittest.TestCase):
    def _pts(self, slope, n=10, noise=0.0, seed=3):
        rng = random.Random(seed)
        return [((i - (n - 1)), 40.0 + slope * (i - (n - 1)) + rng.gauss(0, noise)) for i in range(n)]

    def test_fewer_than_k_samples_suppressed(self):
        pts = [(-5.0 + i, 40.0 + i) for i in range(cpl.MIN_SAMPLES - 1)]
        self.assertIsNone(cpl.trend_forecast(pts, 50.0, 0.0, "up"))

    def test_low_r2_suppressed(self):
        rng = random.Random(7)
        pts = [(float(-i), rng.uniform(30.0, 60.0)) for i in range(10)]
        self.assertIsNone(cpl.trend_forecast(pts, 90.0, 0.0, "up"))

    def test_horizon_over_30_min_suppressed(self):
        pts = self._pts(0.05)  # 40 C + 0.05/min: reaching 50 takes ~200 min
        self.assertIsNone(cpl.trend_forecast(pts, 50.0, 0.0, "up"))

    def test_falling_trend_not_used_for_up(self):
        pts = self._pts(-0.5)
        self.assertIsNone(cpl.trend_forecast(pts, 50.0, 0.0, "up"))

    def test_clean_rising_trend_gives_eta(self):
        pts = self._pts(0.5)  # value 40 at t=0 (last point is t=0 at 40 + 0), slope 0.5
        fc = cpl.trend_forecast(pts, 50.0, 0.0, "up")
        self.assertIsNotNone(fc)
        self.assertAlmostEqual(fc["slope"], 0.5, places=6)
        self.assertAlmostEqual(fc["eta_min"], 20.0, places=6)
        self.assertGreaterEqual(fc["r2"], cpl.MIN_R2)


class EvaluateFamilyTests(unittest.TestCase):
    def test_battery_trend_alert_has_fit_quality_and_label(self):
        rows = _temp_rows(0.6, n=12, base=36.0, noise=0.05)
        alerts = cpl.evaluate(_mem(rows), rows[-1]["ts"])
        bt = [a for a in alerts if a.family == "battery_temp"]
        self.assertEqual(len(bt), 1)
        a = bt[0]
        self.assertIn("(trend extrapolation)", a.text)
        self.assertIn("Fit: R² ", a.text)
        self.assertIn("n=", a.text)
        self.assertTrue(a.verified)
        self.assertTrue(a.trend["n"] >= cpl.MIN_SAMPLES)

    def test_wording_never_predicts_or_asserts_future(self):
        for slope in (0.4, 0.6, 0.9):
            rows = _temp_rows(slope, n=12, base=36.0, noise=0.05)
            for a in cpl.evaluate(_mem(rows), rows[-1]["ts"]):
                self.assertIsNone(re.search(r"\b(predict\w*|will|forecast\w*)\b", a.text, re.I), a.text)

    def test_state_alert_matches_safety_gate_tiers(self):
        for thr, sev, tier in cpl.BATTERY_TIERS:
            gate = sgate.evaluate_safety_gate(battery_temp_c=thr).severity
            self.assertEqual(gate, sev)
            just_below = sgate.evaluate_safety_gate(battery_temp_c=thr - 0.01).severity
            self.assertNotEqual(just_below, sev)

    def test_nominal_store_has_no_alerts(self):
        rows = [{"ts": T0 + 60 * i, "temp": 34.0 + 0.3 * ((i % 3) - 1)} for i in range(12)]
        self.assertEqual(cpl.evaluate(_mem(rows), rows[-1]["ts"]), [])

    def test_dtc_new_code_alert_and_old_code_suppressed(self):
        now = T0 + 3600
        new_detail = json.dumps({"value": "P0A7F", "raw_ref": "status=0x01 testFailed,confirmedDTC"})
        old_detail = json.dumps({"value": "P0113", "raw_ref": "status=0x01 confirmedDTC"})
        rows = [{"ts": now - 60 * i, "temp": 34.0} for i in range(12)]
        events = [(now - 600, "DTC_CONFIRMED", new_detail), (now - 7200, "DTC_CONFIRMED", old_detail),
                  (now - 300, "DTC_CONFIRMED", old_detail)]
        alerts = cpl.evaluate(_mem(rows, events), now)
        codes = [a.key for a in alerts if a.family == "dtc"]
        self.assertEqual(codes, ["dtc:P0A7F"])
        self.assertEqual([a.tier for a in alerts if a.family == "dtc"], ["amber"])

    def test_consumption_changepoint_alert(self):
        rows = []
        for i in range(40):
            e = 14.0 if i < 30 else 18.0
            rows.append({"ts": T0 + 60 * i, "temp": 34.0, "energy": e + 0.05 * ((i * 7) % 3 - 1)})
        alerts = cpl.evaluate(_mem(rows), rows[-1]["ts"])
        cons = [a for a in alerts if a.family == "consumption"]
        self.assertEqual(len(cons), 1)
        self.assertIn("kWh/100 km", cons[0].text)
        self.assertTrue(cons[0].verified)

    def test_range_family_off_without_planned_distance(self):
        rows = [{"ts": T0 + 60 * i, "temp": 34.0, "range": 90.0 - i} for i in range(12)]
        self.assertFalse([a for a in cpl.evaluate(_mem(rows), rows[-1]["ts"]) if a.family == "range"])
        self.assertTrue([a for a in cpl.evaluate(_mem(rows), rows[-1]["ts"], planned_km=120.0)
                         if a.family == "range"])


class GroundingTests(unittest.TestCase):
    def test_injected_untraceable_number_fails_verification(self):
        rows = _temp_rows(0.6, n=12, base=36.0, noise=0.05)
        a = [x for x in cpl.evaluate(_mem(rows), rows[-1]["ts"]) if x.family == "battery_temp"][0]
        a.text = a.text + " Also 987.65 kWh."
        bad = cpl.verify_alert(a)
        self.assertFalse(bad.verified)
        self.assertTrue(bad.verification["violations"])


class DeterminismTests(unittest.TestCase):
    def test_evaluate_is_deterministic(self):
        rows = _temp_rows(0.6, n=12, base=36.0, noise=0.05)
        conn = _mem(rows)
        a = [x.to_dict() for x in cpl.evaluate(conn, rows[-1]["ts"])]
        b = [x.to_dict() for x in cpl.evaluate(conn, rows[-1]["ts"])]
        self.assertEqual(a, b)
        self.assertTrue(a)


class FilterTests(unittest.TestCase):
    def _alert(self, key, tier="amber", family=None):
        return cpl.Alert(key=key, family=family or key.split(":")[0], tier=tier, text="t", why=[],
                         what_to_do="x", figures={}, trend=None, ts=0, source="s", verified=True)

    def test_hysteresis_arms_after_consecutive_evaluations(self):
        f = cpl.AlertFilter()
        a = self._alert("battery_temp:amber")
        self.assertEqual(f.step([a], 0, False), [])
        self.assertEqual(len(f.step([self._alert("battery_temp:amber")], 60, False)), 1)

    def test_dedup_while_active(self):
        f = cpl.AlertFilter()
        for t in (0, 60):
            f.step([self._alert("battery_temp:amber")], t, False)
        self.assertEqual(f.step([self._alert("battery_temp:amber")], 120, False), [])

    def test_cooldown_after_clear(self):
        f = cpl.AlertFilter()
        for t in (0, 60):  # armed and emitted at t=60
            f.step([self._alert("range:amber")], t, False)
        for t in (120, 180, 240):  # absent for CLEAR_N evaluations, so cleared at t=240
            f.step([], t, False)
        for t in (250, 260):  # re-armed, but only 200 s after the last emission
            out = f.step([self._alert("range:amber")], t, False)
        self.assertEqual(out, [])
        for t in (300, 360):  # re-armed at 360: 300 s after the last emission, so the cooldown has passed
            out = f.step([self._alert("range:amber")], t, False)
        self.assertEqual(len(out), 1)

    def test_red_bypasses_arming_and_cooldown(self):
        f = cpl.AlertFilter()
        self.assertEqual(len(f.step([self._alert("battery_temp:red", tier="red")], 0, True)), 1)
        for t in (10, 20, 30):
            f.step([], t, True)
        self.assertEqual(len(f.step([self._alert("battery_temp:red", tier="red")], 40, True)), 1)

    def test_driving_mode_one_spoken_per_two_minutes(self):
        f = cpl.AlertFilter()
        a = self._alert("range:caution", tier="caution")
        b = self._alert("dtc:P0113", tier="caution", family="dtc")
        c = self._alert("consumption:caution", tier="caution", family="consumption")
        d = self._alert("battery_temp:caution", tier="caution", family="battery_temp")
        for t in (0, 60):  # a and b both arm at t=60
            out = f.step([a, b], t, True)
        spoken = {x.key: x.spoken for x in out}
        self.assertEqual(spoken, {"dtc:P0113": True, "range:caution": False})  # same tier: sorted by key, one spoken
        f.step([a, b, c], 118, True)
        out = f.step([a, b, c], 119, True)  # c arms at 119 but is inside the 120 s gap from t=60
        self.assertEqual([(x.key, x.spoken) for x in out], [("consumption:caution", False)])
        f.step([a, b, c, d], 179, True)
        out = f.step([a, b, c, d], 180, True)  # d arms at 180, exactly 120 s after the spoken alert
        self.assertEqual([(x.key, x.spoken) for x in out], [("battery_temp:caution", True)])

    def test_driving_mode_not_limited_when_parked(self):
        f = cpl.AlertFilter()
        a = self._alert("range:caution", tier="caution")
        b = self._alert("dtc:P0113", tier="caution", family="dtc")
        for t in (0, 60):
            out = f.step([a, b], t, False)
        self.assertTrue(all(x.spoken for x in out))

    def test_lower_tier_suppressed_while_higher_active(self):
        f = cpl.AlertFilter()
        amber = self._alert("battery_temp:amber", tier="amber")
        caution = self._alert("battery_temp:caution", tier="caution")
        for t in (0, 60):
            f.step([amber], t, False)
        self.assertEqual(f.step([amber, caution], 120, False), [])


class LiveFeedTests(unittest.TestCase):
    """Drives a real LiveTelemetryStream by calling its tick directly. No thread is started."""

    def _injected(self, ticks=30):
        from demo import live_stream
        ls = live_stream.LiveTelemetryStream()
        ls.trigger_fault("overheat_ramp")  # also ticks once
        for _ in range(ticks):
            ls._tick_locked()
        return ls

    def test_overheat_injection_raises_battery_alert_at_crossing(self):
        ls = self._injected()
        try:
            frames = cpl.live_frames(ls)
        finally:
            ls.stop()
        temps = [f["battery_temp_c"] for f in frames]
        c45 = next(i for i, t in enumerate(temps) if t >= 45.0)
        first = None
        for k in range(1, len(frames) + 1):
            al = cpl.evaluate_live(frames[:k])
            if al:
                first = (k - 1, al[0])
                break
        self.assertIsNotNone(first, "no live alert raised after injection")
        idx, alert = first
        self.assertEqual(alert.source, "live_feed")
        self.assertTrue(alert.verified)
        self.assertLessEqual(idx, c45, "alert must not lag the 45 C crossing")
        self.assertIn(alert.tier, ("caution", "amber"))
        self.assertGreaterEqual(c45 - idx, 0)
        self.assertLessEqual(frames[idx]["battery_temp_c"], 45.0 + 4.0)
        # Once the ramp is past the 50 C takeover threshold, the amber tier is raised.
        c50 = next(i for i, t in enumerate(temps) if t >= 50.0)
        after = cpl.evaluate_live(frames[:c50 + 1])
        self.assertTrue(any(a.tier == "amber" for a in after))

    def test_normal_telemetry_raises_no_live_alert(self):
        from demo import live_stream
        ls = live_stream.LiveTelemetryStream()
        raised = 0
        try:
            for _ in range(600):
                ls._tick_locked()
                raised += bool(cpl.evaluate_live(cpl.live_frames(ls)))
        finally:
            ls.stop()
        self.assertEqual(raised, 0)

    def test_watcher_tick_caches_live_feed_alert(self):
        ls = self._injected()
        try:
            with tempfile.TemporaryDirectory() as td:
                db = Path(td) / "vehicle_demo.sqlite"
                store.build_store(str(db))
                w = cpl.CopilotWatcher(str(db), live=ls)
                w.tick()
                w.tick()
                latest = w.latest()
        finally:
            ls.stop()
        self.assertTrue(latest["alerts"], latest)
        self.assertTrue(all(a["source"] == "live_feed" for a in latest["alerts"]), latest["alerts"])
        self.assertTrue(all(a["verified"] for a in latest["alerts"]))


class WatcherLifecycleTests(unittest.TestCase):
    def test_import_and_make_server_do_not_start_watcher(self):
        names = {t.name for t in threading.enumerate()}
        self.assertNotIn("vgpt-copilot", names)
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "vehicle_demo.sqlite"
            store.build_store(str(db))
            httpd = srv.make_server(str(db), None, port=0, voice=None, enable_live=False,
                                    audit_log_path=str(Path(td) / "a.jsonl"))
            try:
                self.assertIsNone(httpd.copilot_watcher)
                self.assertNotIn("vgpt-copilot", {t.name for t in threading.enumerate()})
            finally:
                httpd.server_close()

    def test_watcher_tick_caches_shown_alerts_without_thread(self):
        with tempfile.TemporaryDirectory() as td:
            db = str(Path(td) / "copilot.sqlite")
            c = sqlite3.connect(db)
            c.executescript(DDL.replace("source_id TEXT NOT NULL, detail", "source_id TEXT NOT NULL, detail"))
            c.execute("INSERT INTO sources (id) VALUES (?)", ("synthetic-v1",))
            for i in range(12):
                c.execute("INSERT INTO samples VALUES ('synthetic-v1',?,NULL,60.0,70.0,?,15.0,300.0,NULL)",
                          (T0 + 60 * i, 36.0 + 0.6 * i))
            c.commit()
            c.close()
            w = cpl.CopilotWatcher(db)
            self.assertFalse(w.is_alive())
            w.tick()
            w.tick()
            latest = w.latest()
            self.assertEqual(latest["now"], T0 + 60 * 11)
            self.assertTrue(latest["driving"])
            keys = [a["key"] for a in latest["alerts"]]
            self.assertTrue(any(k.startswith("battery_temp:") for k in keys), keys)
            self.assertTrue(all(a["verified"] for a in latest["alerts"]))

    def test_watcher_run_logs_and_exposes_errors(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "vehicle_demo.sqlite"
            store.build_store(str(db))
            w = cpl.CopilotWatcher(str(db), period_s=0.01)

            def boom():
                w._stop_evt.set()  # run one failing tick, then exit the loop
                raise RuntimeError("boom")

            with mock.patch.object(w, "tick", side_effect=boom), self.assertLogs("vgpt.copilot", "ERROR"):
                w.run()
            self.assertEqual(w.error_count, 1)
            self.assertEqual(w.last_error, "RuntimeError: boom")
            self.assertIsNotNone(w.last_error_ts)
            self.assertIsNone(w.last_tick_ts)
            w.tick()  # a direct tick succeeds on the store; the error record stays visible
            self.assertEqual(w.health()["error_count"], 1)

    def test_watcher_error_log_is_rate_limited(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "vehicle_demo.sqlite"
            store.build_store(str(db))
            w = cpl.CopilotWatcher(str(db))
            calls = {"n": 0}

            def boom():
                calls["n"] += 1
                if calls["n"] >= 3:
                    w._stop_evt.set()
                raise RuntimeError("again")

            with mock.patch.object(w, "tick", side_effect=boom), \
                    mock.patch.object(cpl.log, "exception") as logged:
                w.run()
            self.assertEqual(w.error_count, 3)
            self.assertEqual(logged.call_count, 1)  # every error counted, one traceback per interval

    def test_battery_causes_use_store_hvac_power(self):
        rows = [{"ts": i, "battery_temp_c": 30.0, "energy_kwh_100km": 15.0, "soc_pct": 80.0,
                 "compressor_power_w": 500.0 if i < 10 else 2000.0} for i in range(40)]
        why = cpl._battery_causes(rows, 40, {"slope": 0.0})
        factors = [w["factor"] for w in why]
        self.assertIn("hvac load surge", factors, why)
        flat = [dict(r, compressor_power_w=500.0) for r in rows]
        self.assertNotIn("hvac load surge", [w["factor"] for w in cpl._battery_causes(flat, 40, {"slope": 0.0})])

    def test_watcher_can_be_stopped(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "vehicle_demo.sqlite"
            store.build_store(str(db))
            w = cpl.CopilotWatcher(str(db), period_s=0.05)
            w.start()
            w.stop(timeout=2.0)
            self.assertFalse(w.is_alive())


class EndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.db = str(Path(cls._tmp.name) / "vehicle_demo.sqlite")
        store.build_store(cls.db)
        cls.httpd = srv.make_server(cls.db, None, port=0, voice=None, enable_live=False,
                                    audit_log_path=str(Path(cls._tmp.name) / "a.jsonl"))
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=2)
        cls._tmp.cleanup()

    def _get(self, path):
        try:
            with urllib.request.urlopen(f"{self.base}{path}", timeout=10) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8") or "{}")

    def test_alerts_endpoint_shape(self):
        code, body = self._get("/api/driver/alerts?vehicle=synthetic")
        self.assertEqual(code, 200)
        self.assertIn("alerts", body)
        self.assertEqual(body["watcher"], "off")
        for a in body["alerts"]:
            self.assertTrue(a["verified"])

    def test_alerts_endpoint_rejects_unknown_vehicle(self):
        code, _ = self._get("/api/driver/alerts?vehicle=nope")
        self.assertEqual(code, 400)

    def test_insights_labels_eco_score_as_demo_constant(self):
        code, body = self._get("/api/driver/insights?vehicle=synthetic&distance_km=100")
        self.assertEqual(code, 200, body)
        self.assertEqual(body["f17_eco_score"]["source"], "demo_constant")

    def test_insights_marks_each_input_source(self):
        code, body = self._get("/api/driver/insights?vehicle=synthetic&distance_km=100")
        self.assertEqual(code, 200, body)
        inputs = body["inputs"]
        self.assertEqual(inputs["active_dtcs"]["source"], "store_events")
        self.assertEqual(inputs["rms_jerk_ms3"]["source"], "demo_constant")
        self.assertEqual(inputs["regen_share_fraction"]["source"], "demo_constant")
        self.assertIsInstance(inputs["active_dtcs"]["value"], list)


if __name__ == "__main__":
    unittest.main()
