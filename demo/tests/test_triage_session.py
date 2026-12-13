"""Technician triage with follow-up turns: start, follow-up, back, skip, end, TTL, limits, RBAC,
driving mode, deterministic ranking, CEL on every reply, never-claims wording, pipeline routing."""
from __future__ import annotations

import re
import unittest
from unittest import mock

from demo import triage_session as ts
from demo.tests import helpers

VEH = "veh-test"
COOLING = "Traction battery thermal-management / cooling-loop under-performance"
HV = "High-voltage DC bus isolation / insulation leakage to chassis ground"

# Two candidates: HV isolation (0.96) ranks above cooling (0.94, pump below 500 rpm).
FF_TWO = {"battery_temp_c": 55.0, "coolant_pump_rpm": 300, "ambient_c": 30.0,
          "hv_isolation_kohm": 300.0, "source": "provided_freeze_frame"}
FF_ONE = {"speed_kmh": 0.0, "soc_pct": 60.0, "source": "provided_freeze_frame"}

FORBIDDEN = re.compile(r"\b(?:certain(?:ly)?|definitely|guarantee[ds]?|will fix|repair confirmed|"
                       r"confirmed repair|100 ?%|proven|no doubt)\b", re.I)


class _Base(unittest.TestCase):
    def setUp(self):
        ts.reset_store()
        ts.set_request_context(role="technician", driving_mode=False, session_id="t1")

    def tearDown(self):
        ts.reset_store()
        ts.clear_request_context()

    def start(self, ff=FF_TWO, now=0.0):
        return ts.route("triage P0A80", vehicle="synthetic", now=now) if ff is None else \
            ts.start_session("P0A80", ff, vehicle_id=VEH, sid="t1", now=now)

    def reply(self, text, now=1.0):
        return ts.route(text, vehicle="synthetic", now=now)


class StartAndFollowUpTests(_Base):
    def test_start_names_top_cause_evidence_and_one_next_check(self):
        r = self.start()
        self.assertEqual(r["status"], "triage_started")
        self.assertIn(HV, r["spoken"])
        self.assertIn("hv_isolation_kohm = 300.0 kOhm", r["spoken"])
        self.assertIn("Next check:", r["spoken"])
        self.assertEqual(r["turn"], 0)
        self.assertTrue(r["cel_verification"]["passed"])

    def test_start_from_text_routes_and_reads_store_free_frame(self):
        r = self.reply("technician: start triage for P0A80")
        self.assertEqual(r["status"], "triage_started")
        self.assertEqual(r["dtc"], "P0A80")

    def test_pass_on_named_cause_rules_it_out_and_next_check_moves(self):
        self.start()
        r = self.reply("pump RPM normal")
        self.assertEqual(r["status"], "triage_step")
        self.assertEqual(r["audit"][-1]["effect"], "ruled out")
        self.assertIn(COOLING, r["audit"][-1]["cause"])
        self.assertIn(HV, r["spoken"])  # HV is still the top open cause
        self.assertEqual(r["turn"], 1)

    def test_fail_concludes_with_most_likely_wording(self):
        self.start()
        r = self.reply("coolant level low")
        self.assertEqual(r["status"], "triage_concluded")
        self.assertTrue(r["concluded"])
        self.assertIn("Most likely:", r["spoken"])
        self.assertIn("not a repair confirmation", r["spoken"])

    def test_unknown_defers_then_untested_ends_without_support(self):
        self.start()
        r = None
        for text in ("not sure", "I don't know", "not sure", "no idea", "not sure", "no idea"):
            r = self.reply(text)
            if r["concluded"]:
                break
        self.assertTrue(r["concluded"])
        self.assertIn("No check supported a cause", r["spoken"])
        efforts = [a["effect"] for a in r["audit"]]
        self.assertEqual(efforts.count("deferred"), 2)
        self.assertEqual(efforts.count("untested after repeat"), 2)

    def test_skip_moves_on_and_is_audited(self):
        self.start()
        r = self.reply("skip")
        self.assertEqual(r["status"], "triage_step")
        self.assertEqual(r["audit"][-1]["outcome"], "skip")
        self.assertEqual(r["turn"], 1)

    def test_back_restores_previous_state_and_back_with_no_history_is_safe(self):
        self.start()
        self.reply("pump RPM normal")
        r = self.reply("back")
        self.assertEqual(r["turn"], 0)
        self.assertEqual(r["audit"], [])
        self.assertIn(HV, r["spoken"])
        self.assertEqual(ts._SESSIONS["t1"].candidates[1].status, "open")
        r2 = self.reply("back")
        self.assertIn("Nothing to go back to", r2["spoken"])

    def test_back_undoes_a_concluding_fail(self):
        self.start()
        self.reply("coolant level low")
        r = self.reply("back")
        self.assertFalse(r["concluded"])
        self.assertEqual(r["turn"], 0)

    def test_end_triage_closes_session(self):
        self.start()
        r = self.reply("end triage")
        self.assertEqual(r["status"], "triage_ended")
        self.assertNotIn("t1", ts._SESSIONS)
        self.assertIsNone(self.reply("pump RPM normal"))  # no session: normal pipeline

    def test_end_without_session_is_noop(self):
        r = self.reply("end triage")
        self.assertEqual(r["status"], "triage_noop")

    def test_outcome_on_already_decided_cause_changes_nothing(self):
        self.start()
        self.reply("pump RPM normal")
        r = self.reply("coolant level low")
        self.assertIn("already ruled out", r["spoken"])
        self.assertEqual(r["turn"], 1)

    def test_unclear_short_reply_keeps_state(self):
        self.start()
        r = self.reply("hmm")
        self.assertIn("did not get a result", r["spoken"])
        self.assertEqual(r["turn"], 0)

    def test_long_unrelated_question_during_session_falls_through(self):
        self.start()
        self.assertIsNone(self.reply("what was the daily average battery temperature between 2026-10-03 and 2026-10-07 on the bench?"))

    def test_hinglish_replies_map_to_outcomes(self):
        self.start()
        r = self.reply("pump theek hai")
        self.assertEqual(r["audit"][-1]["outcome"], "pass")


class ClassifierTests(unittest.TestCase):
    def test_lexicon(self):
        cases = {
            "pump RPM normal": "pass",
            "done, fan works": "pass",
            "coolant level low": "fail",
            "fan doesn't work": "fail",
            "coolant level not low": "pass",
            "no leak": "pass",
            "it is faulty": "fail",
            "skip": "skip",
            "back": "back",
            "not sure": "unknown",
            "pata nahi": "unknown",
            "pump theek hai": "pass",
            "kharab hai": "fail",
            "the weather is nice today": None,
        }
        for text, want in cases.items():
            with self.subTest(text=text):
                self.assertEqual(ts.classify_reply(text), want)


class LimitsAndRbacTests(_Base):
    def test_ttl_expiry_refuses_follow_up(self):
        self.start(now=0.0)
        r = ts.route("pump RPM normal", vehicle="synthetic", now=ts.TTL_S + 1.0)
        self.assertEqual(r["status"], "triage_refused")
        self.assertIn("timed out", r["spoken"])

    def test_session_within_ttl_is_kept_alive_by_activity(self):
        self.start(now=0.0)
        r = ts.route("pump RPM normal", vehicle="synthetic", now=ts.TTL_S - 1.0)
        self.assertEqual(r["status"], "triage_step")

    def test_max_sessions_refuses_new_start(self):
        with mock.patch.object(ts, "MAX_SESSIONS", 2):
            for sid in ("a", "b"):
                ts.start_session("P0A80", FF_ONE, vehicle_id=VEH, sid=sid, now=0.0)
            r = ts.start_session("P0A80", FF_ONE, vehicle_id=VEH, sid="c", now=0.0)
        self.assertEqual(r["status"], "triage_refused")
        self.assertNotIn("c", ts._SESSIONS)

    def test_driver_role_gets_polite_refusal(self):
        ts.set_request_context(role="driver", session_id="t1")
        r = self.reply("triage P0A80")
        self.assertEqual(r["status"], "triage_refused")
        self.assertIn("service technician", r["spoken"])
        self.assertEqual(ts._SESSIONS, {})

    def test_no_role_context_fails_closed(self):
        ts.clear_request_context()
        r = self.reply("triage P0A80")
        self.assertEqual(r["status"], "triage_refused")
        self.assertEqual(ts._SESSIONS, {})

    def test_engineer_is_the_workshop_role_and_fleet_is_refused(self):
        ts.set_request_context(role="engineer", session_id="t1")
        self.assertEqual(self.reply("triage P0A80")["status"], "triage_started")
        ts.reset_store()
        ts.set_request_context(role="fleet", session_id="t1")
        self.assertEqual(self.reply("triage P0A80")["status"], "triage_refused")

    def test_driving_mode_blocks_start_and_active_follow_up(self):
        ts.set_request_context(role="technician", driving_mode=True, session_id="t1")
        self.assertEqual(self.reply("triage P0A80")["status"], "triage_refused")
        ts.set_request_context(role="technician", driving_mode=False, session_id="t1")
        self.start()
        ts.set_request_context(role="technician", driving_mode=True, session_id="t1")
        r = self.reply("pump RPM normal")
        self.assertEqual(r["status"], "triage_refused")
        self.assertIn("driving mode", r["spoken"])
        self.assertEqual(ts._SESSIONS["t1"].turn, 0)

    def test_start_without_code_asks_for_one(self):
        r = self.reply("start triage please")
        self.assertEqual(r["status"], "triage_prompt")


class RankingTests(_Base):
    def test_ranking_updates_are_deterministic(self):
        def run():
            sess = ts.build_session("P0A80", FF_TWO, vehicle_id=VEH, sid="d", now=0.0)
            ts.apply_outcome(sess, "pass", now=0.0, text="pump RPM normal")
            ts.apply_outcome(sess, "unknown", now=0.0)
            return [(c.key, c.status) for c in ts._ranked(sess)], [dict(a) for a in sess.audit]
        first = run()
        self.assertEqual(first, run())
        ranking, audit = first
        self.assertEqual(ranking[0][1], "deferred")  # HV deferred, cooling ruled out last
        self.assertEqual(ranking[-1], ("cooling_loop", "ruled_out"))
        self.assertEqual([a["outcome"] for a in audit], ["pass", "unknown"])

    def test_fail_supports_and_sorts_first(self):
        sess = ts.build_session("P0A80", FF_TWO, vehicle_id=VEH, sid="d", now=0.0)
        ts.apply_outcome(sess, "fail", now=0.0)
        self.assertEqual(ts._ranked(sess)[0].status, "supported")
        self.assertTrue(sess.concluded)


class CelAndWordingTests(_Base):
    def test_cel_passes_on_every_reply_of_a_full_session(self):
        replies = [self.start()]
        replies.append(self.reply("pump RPM normal"))
        replies.append(self.reply("skip"))
        replies.append(self.reply("back"))
        replies.append(self.reply("isolation fine"))
        replies.append(self.reply("hmm"))
        replies.append(self.reply("end triage"))
        for r in replies:
            self.assertIsNotNone(r["cel_verification"], r["status"])
            self.assertTrue(r["cel_verification"]["passed"], (r["status"], r["spoken"]))

    def test_never_claims_wording_in_every_reply(self):
        texts = []
        self.start()
        texts.append(self.reply("pump RPM normal")["spoken"])
        self.start(ff=FF_TWO)
        texts.append(self.reply("coolant level low")["spoken"])
        ts.set_request_context(role="driver")
        texts.append(self.reply("triage P0A80")["spoken"])
        for text in texts:
            self.assertIsNone(FORBIDDEN.search(text), text)
        self.assertIsNone(FORBIDDEN.search(ts._refusal("x")["spoken"]))


class PipelineRoutingTests(unittest.TestCase):
    def setUp(self):
        ts.reset_store()
        ts.set_request_context(role="technician", session_id="p1")
        from demo.pipeline import Pipeline
        self.pipe = Pipeline(helpers.demo_db())

    def tearDown(self):
        ts.reset_store()
        ts.clear_request_context()

    def test_triage_is_routed_and_telemetry_still_answers(self):
        r = self.pipe.ask("triage P0A80", "synthetic")
        self.assertEqual(r["status"], "triage_started")
        self.assertEqual(r["path"]["kind"], "triage_rules")
        self.assertFalse(r["path"]["model_called"])
        t = self.pipe.ask("what was the daily average battery temperature between 2026-10-03 and 2026-10-07?",
                          "synthetic")
        self.assertEqual(t["family"], "signal_daily_mean")

    def test_pipeline_block_fails_closed_without_context(self):
        ts.clear_request_context()
        r = self.pipe.ask("triage P0A80", "synthetic")
        self.assertEqual(r["status"], "triage_refused")


if __name__ == "__main__":
    unittest.main()


class ForeignComponentTests(_Base):
    """A reply naming a component outside the current check is asked about, never recorded against it."""

    def _sess(self):
        return ts._SESSIONS["t1"]

    def test_foreign_component_is_asked_and_not_recorded(self):
        self.start()
        sess = self._sess()
        # Current check is the HV isolation test; no cooling candidate is active.
        sess.candidates = [c for c in sess.candidates if c.key != "cooling_loop"]
        before = (sess.turn, len(sess.audit), [(c.key, c.status) for c in sess.candidates])
        r = self.reply("pump RPM normal")
        self.assertEqual(r["status"], "triage_step")
        self.assertIn("That sounds like the pump", r["spoken"])
        self.assertIn("Result of that check?", r["spoken"])
        self.assertNotIn("Recorded", r["spoken"])
        after = (sess.turn, len(sess.audit), [(c.key, c.status) for c in sess.candidates])
        self.assertEqual(before, after)
        self.assertFalse(sess.concluded)
        self.assertNotIn("ruled out", r["spoken"].lower())

    def test_named_active_cause_is_still_recorded_against_that_cause(self):
        self.start()  # cooling is an active candidate, so "pump" names it
        r = self.reply("pump RPM normal")
        self.assertIn("Recorded pass", r["spoken"])
        self.assertEqual(self._sess().audit[-1]["cause"], COOLING)

    def test_neutral_reply_still_records_against_the_current_check(self):
        self.start()
        sess = self._sess()
        sess.candidates = [c for c in sess.candidates if c.key != "cooling_loop"]
        r = self.reply("normal")
        self.assertIn("Recorded pass", r["spoken"])
        self.assertEqual(sess.audit[-1]["outcome"], "pass")


class CurrentCheckWordingTests(_Base):
    """A reply that uses the current check's own wording is recorded, even when the candidate has no topic regex."""

    def _sess(self):
        return ts._SESSIONS["t1"]

    def test_current_check_wording_is_recorded(self):
        self.start()
        sess = self._sess()
        cur = ts._next_candidate(sess)
        cur.key = "pack_degradation"  # no _TOPIC_RE entry for this key; the check is the HV isolation test
        r = self.reply("HV isolation fine")
        self.assertIn("Recorded pass", r["spoken"])
        self.assertNotIn("That sounds like", r["spoken"])
