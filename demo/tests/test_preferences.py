"""Unit tests for driver preferences (demo/preferences.py) and proactive suggestions (copilot.py).

Covers storage, validation, deterministic NL parsing, forget/export, suggestion gating (parked,
driving, quiet, rate limit), CEL grounding of every suggestion, and the /api/driver/preferences
endpoints. Stdlib unittest only. Every store lives in a temp folder; no test writes demo/data.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from cel.ledger import EvidenceRecord
from cel.verifier import verify_claim
from demo import copilot as cpl
from demo import preferences as P
from demo import server as srv
from demo import store


class _TempPrefs(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.path = str(Path(self._td.name) / "preferences.sqlite")
        self._old_env = os.environ.get("VGPT_PREFERENCES_PATH")
        os.environ["VGPT_PREFERENCES_PATH"] = self.path

    def tearDown(self):
        if self._old_env is None:
            os.environ.pop("VGPT_PREFERENCES_PATH", None)
        else:
            os.environ["VGPT_PREFERENCES_PATH"] = self._old_env
        self._td.cleanup()


class ValidationTests(unittest.TestCase):
    def test_float_ranges(self):
        self.assertEqual(P.validate("reserve_pct", "20"), 20.0)
        self.assertEqual(P.validate("reserve_pct", 5), 5.0)
        self.assertEqual(P.validate("reserve_pct", 50), 50.0)
        for bad in (4.9, 50.1, -1, float("nan"), float("inf"), "abc", None):
            with self.assertRaises(P.PreferenceError, msg=repr(bad)):
                P.validate("reserve_pct", bad)

    def test_bool_rejects_numbers_and_accepts_words(self):
        self.assertIs(P.validate("eco_preference", True), True)
        self.assertIs(P.validate("eco_preference", "yes"), True)
        self.assertIs(P.validate("eco_preference", "off"), False)
        with self.assertRaises(P.PreferenceError):
            P.validate("eco_preference", 2)
        with self.assertRaises(P.PreferenceError):
            P.validate("eco_preference", [1])

    def test_choices_and_unknown_field(self):
        self.assertEqual(P.validate("alert_verbosity", "Quiet"), "quiet")
        self.assertEqual(P.validate("units", "mi"), "mi")
        with self.assertRaises(P.PreferenceError):
            P.validate("alert_verbosity", "loud")
        with self.assertRaises(P.PreferenceError):
            P.validate("location", "somewhere")  # no location field exists

    def test_profile_id_format(self):
        for bad in ("", "a b", "../x", "x" * 65, None):
            with self.assertRaises(P.PreferenceError, msg=repr(bad)):
                P._check_profile(bad)
        self.assertEqual(P._check_profile("driver-1_A"), "driver-1_A")

    def test_daily_distance_and_comfort_bounds(self):
        self.assertEqual(P.validate("typical_daily_km", 1000), 1000.0)
        with self.assertRaises(P.PreferenceError):
            P.validate("typical_daily_km", 1001)
        with self.assertRaises(P.PreferenceError):
            P.validate("comfort_temp_c", 15.9)


class StorageTests(_TempPrefs):
    def test_roundtrip_and_overwrite(self):
        P.set_value("default", "reserve_pct", 20, path=self.path, now=100)
        P.set_value("default", "reserve_pct", 25, path=self.path, now=200)
        self.assertEqual(P.get("default", path=self.path), {"reserve_pct": 25.0})
        exp = P.export("default", path=self.path)
        self.assertEqual(exp["updated_ts"], {"reserve_pct": 200})
        self.assertEqual(exp["stored"], "on this device only")

    def test_invalid_value_is_not_written(self):
        with self.assertRaises(P.PreferenceError):
            P.set_value("default", "reserve_pct", 90, path=self.path)
        self.assertEqual(P.get("default", path=self.path), {})

    def test_missing_file_reads_empty_and_is_not_created(self):
        self.assertEqual(P.get("default", path=self.path), {})
        self.assertEqual(P.export("default", path=self.path)["preferences"], {})
        self.assertFalse(os.path.exists(self.path))

    def test_profiles_are_isolated(self):
        P.set_value("alice", "reserve_pct", 30, path=self.path)
        P.set_value("bob", "reserve_pct", 12, path=self.path)
        self.assertEqual(P.get("alice", path=self.path)["reserve_pct"], 30.0)
        self.assertEqual(P.get("bob", path=self.path)["reserve_pct"], 12.0)

    def test_forget_wipes_every_field_of_the_profile_only(self):
        for f, v in (("reserve_pct", 20), ("typical_daily_km", 45), ("eco_preference", True),
                     ("alert_verbosity", "quiet"), ("comfort_temp_c", 22), ("units", "km")):
            P.set_value("default", f, v, path=self.path)
        P.set_value("other", "reserve_pct", 30, path=self.path)
        res = P.forget("default", path=self.path)
        self.assertEqual(res["deleted"], 6)
        self.assertEqual(res["remaining"], 0)
        self.assertIn("Forgot all 6 saved preferences", res["message"])
        self.assertEqual(P.get("default", path=self.path), {})
        self.assertEqual(P.export("default", path=self.path)["preferences"], {})
        self.assertEqual(P.get("other", path=self.path), {"reserve_pct": 30.0})

    def test_forget_without_file_says_so(self):
        res = P.forget("default", path=self.path)
        self.assertEqual(res["deleted"], 0)
        self.assertEqual(res["message"], "There were no saved preferences to forget.")

    def test_export_has_no_location_fields(self):
        P.set_value("default", "reserve_pct", 20, path=self.path)
        keys = set(P.export("default", path=self.path)["preferences"])
        self.assertTrue(keys <= set(P.FIELDS))
        self.assertFalse({"lat", "lon", "gps", "location"} & keys)


class ParseTests(unittest.TestCase):
    def cmd(self, text):
        return P.parse_command(text)

    def test_set_commands(self):
        c = self.cmd("remember my reserve is 20%")
        self.assertEqual((c.kind, c.field, c.value), ("set", "reserve_pct", 20.0))
        c = self.cmd("I usually drive 45 km a day")
        self.assertEqual((c.kind, c.field, c.value), ("set", "typical_daily_km", 45.0))
        c = self.cmd("remember my comfort temperature is 22 degrees")
        self.assertEqual((c.field, c.value), ("comfort_temp_c", 22.0))
        c = self.cmd("remember quiet alerts")
        self.assertEqual((c.field, c.value), ("alert_verbosity", "quiet"))

    def test_hinglish_variants(self):
        self.assertEqual(self.cmd("mujhe yaad rakho mera reserve 25%").value, 25.0)
        c = self.cmd("main roz 45 km chalata hoon")
        self.assertEqual((c.field, c.value), ("typical_daily_km", 45.0))
        self.assertEqual(self.cmd("yaad rakho mera reserve 18 percent").field, "reserve_pct")

    def test_recall_and_forget(self):
        self.assertEqual(self.cmd("what do you remember about me").kind, "recall")
        self.assertEqual(self.cmd("what do you know about me?").kind, "recall")
        self.assertEqual(self.cmd("forget my preferences").kind, "forget")
        self.assertEqual(self.cmd("forget everything about me").kind, "forget")
        self.assertEqual(self.cmd("mere preferences bhool jao").kind, "forget")

    def test_forget_of_a_single_field_is_not_a_wipe(self):
        c = self.cmd("forget my reserve")
        self.assertFalse(c is not None and c.kind == "forget")

    def test_questions_never_write(self):
        self.assertIsNone(self.cmd("How much charge do I need for 45 km a day?"))
        c = self.cmd("I usually drive 45 km a day, can I arrive with 20%?")
        self.assertIsNone(c)
        self.assertIsNone(self.cmd("can I keep 20% reserve for 180 km?"))

    def test_telemetry_questions_fall_through(self):
        for q in ("what is my range", "delete old trips", "what was the daily average battery temperature "
                  "between 2026-10-03 and 2026-10-07?", "list anomalies this week"):
            self.assertIsNone(self.cmd(q), q)

    def test_unrecognised_remember_is_explained(self):
        self.assertEqual(self.cmd("remember my fuel is 5").kind, "unrecognised")

    def test_out_of_range_value_parses_then_is_rejected(self):
        c = self.cmd("remember my reserve is 90%")
        self.assertEqual(c.value, 90.0)
        # Validation runs before any file is opened, so the path is never touched.
        reply = P.handle(c, path="unused-because-validation-fails-first.sqlite")
        self.assertEqual(reply["status"], "rejected")
        self.assertIn("Nothing was saved", reply["spoken"])
        self.assertTrue(reply["spoken"].startswith("Reserve must be"))


class HandleTests(_TempPrefs):
    def test_set_recall_forget_flow(self):
        r = P.handle(P.parse_command("remember my reserve is 20%"), path=self.path, now=1)
        self.assertEqual(r["status"], "saved")
        self.assertEqual(r["spoken"], "Saved: your reserve is 20%.")
        r = P.handle(P.parse_command("I usually drive 45 km a day"), path=self.path, now=2)
        self.assertEqual(r["status"], "saved")
        rec = P.handle(P.parse_command("what do you remember about me"), path=self.path)
        self.assertEqual(rec["status"], "recall")
        self.assertIn("reserve 20%", rec["spoken"])
        self.assertIn("usual daily distance 45 km a day", rec["spoken"])
        fg = P.handle(P.parse_command("forget my preferences"), path=self.path)
        self.assertEqual(fg["status"], "forgotten")
        self.assertIn("Forgot all 2 saved preferences", fg["spoken"])
        empty = P.handle(P.parse_command("what do you remember about me"), path=self.path)
        self.assertEqual(empty["status"], "empty")

    def test_pipeline_shape(self):
        import time
        reply = P.handle(P.parse_command("what do you remember about me"), path=self.path)
        out = P.to_pipeline_result(reply, question="q", vehicle="synthetic", t0=time.perf_counter())
        for k in ("spoken", "card", "status", "envelope", "path", "timings", "trace"):
            self.assertIn(k, out)
        self.assertFalse(out["path"]["model_called"])


class SuggestionGatingTests(unittest.TestCase):
    """Gating on synthetic Alert objects, so the rules are tested without a store."""

    def _sugg(self, family, tier="info", key=None):
        return cpl._mk(key=key or f"suggest:{family}", family=family, tier=tier, text="t", why=[],
                       figures={}, trend=None, now=0, source="s", signals=("soc_pct",),
                       method="suggestion_logged_consumption", n=10)

    def test_parked_shows_and_driving_shows_nothing(self):
        f = cpl.SuggestionFilter()
        self.assertEqual([a.family for a in f.step([self._sugg("reserve_watch")], 0, driving=False)],
                         ["reserve_watch"])
        self.assertEqual(cpl.SuggestionFilter().step([self._sugg("reserve_watch")], 0, driving=True), [])

    def test_driving_does_not_start_the_rate_limit(self):
        f = cpl.SuggestionFilter()
        f.step([self._sugg("reserve_watch")], 0, driving=True)
        self.assertEqual(len(f.step([self._sugg("reserve_watch")], 1, driving=False)), 1)

    def test_quiet_suppresses_info_but_keeps_caution(self):
        f = cpl.SuggestionFilter()
        self.assertEqual(f.step([self._sugg("daily_distance")], 0, driving=False, quiet=True), [])
        self.assertEqual(len(f.step([self._sugg("reserve_watch", tier="caution")], 0, driving=False, quiet=True)), 1)

    def _show(self, f, t, cands, driving=False, quiet=False):
        return [a.family for a in f.step(cands, t, driving=driving, quiet=quiet)]

    def test_sticky_visible_on_three_consecutive_parked_ticks(self):
        f = cpl.SuggestionFilter()
        for t in (0, 5, 10):
            self.assertEqual(self._show(f, t, [self._sugg("reserve_watch")]), ["reserve_watch"], t)

    def test_hidden_immediately_on_driving(self):
        f = cpl.SuggestionFilter()
        self._show(f, 0, [self._sugg("reserve_watch")])
        self.assertEqual(self._show(f, 5, [self._sugg("reserve_watch")], driving=True), [])
        # still inside the rate window from the first show: not re-shown at once
        self.assertEqual(self._show(f, 10, [self._sugg("reserve_watch")]), [])

    def test_display_ends_then_rate_window_from_first_show(self):
        f = cpl.SuggestionFilter()
        cands = [self._sugg("reserve_watch")]
        shown_at = []
        for t in range(0, 3600, 5):
            if self._show(f, t, cands):
                shown_at.append(t)
        self.assertEqual(cpl.SUGGESTION_DISPLAY_S, 600)
        # visible from 0 for DISPLAY_S (dropped at 600), not again until the RATE window from first show
        self.assertEqual(shown_at[0], 0)
        visible_run = [t for t in shown_at if t < 600]
        self.assertEqual(visible_run[-1], 595)
        self.assertEqual(shown_at[len(visible_run)], cpl.SUGGESTION_RATE_S)  # 1800, not earlier
        self.assertEqual(shown_at, list(range(0, 600, 5)) + list(range(1800, 2400, 5)))

    def test_does_not_return_before_rate_time_and_returns_after(self):
        f = cpl.SuggestionFilter()
        cands = [self._sugg("reserve_watch")]
        self._show(f, 0, cands)
        for t in range(600, 1800, 60):
            self.assertEqual(self._show(f, t, cands), [], t)  # dropped after 600 s, blocked by rate
        self.assertEqual(self._show(f, 1800, cands), ["reserve_watch"])

    def test_numbers_refresh_while_shown(self):
        f = cpl.SuggestionFilter()
        old = self._sugg("reserve_watch")
        old.text = "At your logged consumption you have about 300 km before your 20% reserve."
        new = self._sugg("reserve_watch")
        new.text = "At your logged consumption you have about 290 km before your 20% reserve."
        self.assertIn("300 km", f.step([old], 0, driving=False)[0].text)
        self.assertIn("290 km", f.step([new], 5, driving=False)[0].text)

    def test_candidate_disappearing_drops_it(self):
        f = cpl.SuggestionFilter()
        self._show(f, 0, [self._sugg("reserve_watch")])
        self.assertEqual(self._show(f, 5, []), [])

    def test_families_are_limited_independently(self):
        f = cpl.SuggestionFilter()
        both = [self._sugg("reserve_watch"), self._sugg("daily_distance")]
        self.assertEqual(sorted(self._show(f, 0, both)), ["daily_distance", "reserve_watch"])
        self.assertEqual(self._show(f, 700, [self._sugg("daily_distance")]), [])  # both dropped/blocked
        self.assertEqual(self._show(f, 1800, both), ["daily_distance", "reserve_watch"])


class SuggestionStoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.db = str(Path(cls._td.name) / "vehicle_demo.sqlite")
        store.build_store(cls.db)
        cls.now = cpl.latest_ts(cls.db, "synthetic")

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def test_prefs_produce_verified_suggestions_with_numbers(self):
        out = cpl.suggestions_for(self.db, self.now, prefs={"reserve_pct": 20.0, "typical_daily_km": 45.0})
        fams = {a.family for a in out}
        self.assertEqual(fams, {"reserve_watch", "daily_distance"})
        for a in out:
            self.assertTrue(a.verified, a.verification)
            self.assertIn("logged consumption", a.text)
            self.assertNotIn("will", a.text.lower())

    def test_no_prefs_no_suggestions(self):
        self.assertEqual(cpl.suggestions_for(self.db, self.now, prefs={}), [])

    def test_driving_yields_nothing(self):
        self.assertEqual(cpl.suggestions_for(self.db, self.now, prefs={"reserve_pct": 20.0}, driving=True), [])

    def test_eco_tip_needs_the_flag(self):
        self.assertEqual([a for a in cpl.suggestions_for(self.db, self.now, prefs={"reserve_pct": 20.0})
                          if a.family == "eco_tip"], [])

    def test_cel_recheck_passes_and_a_wrong_number_fails(self):
        out = cpl.suggestions_for(self.db, self.now, prefs={"reserve_pct": 20.0, "typical_daily_km": 45.0,
                                                           "eco_preference": True})
        for a in out:
            rec = EvidenceRecord(
                claim_id=f"t:{a.key}", vehicle_id=None, time_interval={"end_ts": a.ts},
                supporting_signals=tuple(a.verification.get("signals", ())),
                source_dataset=({"source": a.source, "kind": "store_samples"},), units=None,
                calculation_method=a.verification.get("method"),
                result={"figures": a.figures, "trend": {}, "why": []},
                assumptions=("logged consumption",),
                uncertainty={"sample_count": int(a.verification.get("n", 0)), "r2": None},
                verification_status="verified")
            self.assertTrue(verify_claim(rec, a.text, None).passed, a.key)
        bad = cpl._mk(key="suggest:x", family="reserve_watch", tier="info",
                      text="You have about 999 km before your 20% reserve.", why=[],
                      figures={"reserve_pct": 20, "usable_range_km": 269}, trend=None, now=self.now,
                      source="s", signals=("soc_pct",), method="suggestion_logged_consumption", n=10)
        self.assertFalse(cpl.verify_alert(bad).verified)


class EndpointTests(_TempPrefs):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.db = str(Path(cls._td.name) / "vehicle_demo.sqlite")
        store.build_store(cls.db)

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def setUp(self):
        super().setUp()
        self.httpd = srv.make_server(self.db, None, port=0, voice=None, enable_live=False,
                                     audit_log_path=str(Path(self._td.name) / "a.jsonl"))
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)
        super().tearDown()

    def _req(self, method, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def test_post_get_delete(self):
        code, body = self._req("POST", "/api/driver/preferences",
                               {"profile": "default", "field": "reserve_pct", "value": 20})
        self.assertEqual(code, 200)
        code, body = self._req("POST", "/api/driver/preferences",
                               {"profile": "default", "field": "reserve_pct", "value": 99})
        self.assertEqual(code, 400)
        code, body = self._req("GET", "/api/driver/preferences?profile=default")
        self.assertEqual(body["preferences"], {"reserve_pct": 20.0})
        code, body = self._req("GET", "/api/driver/alerts?vehicle=synthetic&distance_km=120")
        self.assertIn("suggestions", body)
        code, body = self._req("DELETE", "/api/driver/preferences?profile=default")
        self.assertEqual(code, 200)
        self.assertEqual(body["deleted"], 1)
        code, body = self._req("GET", "/api/driver/preferences?profile=default")
        self.assertEqual(body["preferences"], {})


if __name__ == "__main__":
    unittest.main()


class ModeGateTests(_TempPrefs):
    """Suggestions follow the UI mode (parked = show, driving = none); alert speech stays strict."""

    @classmethod
    def setUpClass(cls):
        cls._td2 = tempfile.TemporaryDirectory()
        cls.db = str(Path(cls._td2.name) / "vehicle_demo.sqlite")
        store.build_store(cls.db)

    @classmethod
    def tearDownClass(cls):
        cls._td2.cleanup()

    def setUp(self):
        super().setUp()
        cpl._ONCE_FILTER = cpl.SuggestionFilter()
        P.set_value("default", "reserve_pct", 20, path=self.path)

    def test_suggest_once_parked_shows_and_driving_does_not(self):
        now = cpl.latest_ts(self.db, "synthetic")
        parked = cpl.suggest_once(self.db, "synthetic", now, prefs_path=self.path, mode="parked")
        self.assertEqual([s["family"] for s in parked], ["reserve_watch"])
        cpl._ONCE_FILTER = cpl.SuggestionFilter()
        driving = cpl.suggest_once(self.db, "synthetic", now, prefs_path=self.path, mode="driving")
        self.assertEqual(driving, [])

    def test_watcher_mode_parked_gives_suggestions_driving_gives_none(self):
        now_store = cpl.latest_ts(self.db, "synthetic")
        self.assertIsNotNone(now_store)
        w = cpl.CopilotWatcher(self.db, vehicle_key="synthetic", prefs_path=self.path, profile="default")
        w.note_mode("parked")
        w.tick()
        self.assertTrue(w.latest()["suggestions"], "parked mode must show the saved-reserve suggestion")
        cpl._ONCE_FILTER = cpl.SuggestionFilter()
        w._sfilter = cpl.SuggestionFilter()
        w.note_mode("driving")
        w.tick()
        self.assertEqual(w.latest()["suggestions"], [])

    def test_note_mode_rejects_unknown_values(self):
        w = cpl.CopilotWatcher(self.db, vehicle_key="synthetic", prefs_path=self.path)
        w.note_mode("sideways")
        self.assertIsNone(w._mode)
        w.note_mode("parked")
        self.assertEqual(w._mode, "parked")
