"""Unit tests for score_v2 (spec v2.0). All cases are synthetic, written from SCORER_V2_SPEC.md.

Run: python3 -m unittest discover -s bench/heldout_r2/tests -p 'test_score_v2.py'
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import score_v2 as s2  # noqa: E402

WIN = ["2026-12-01", "2026-12-09"]


def key(kind, cat="short_factual", abstain=False, evidence=None, **expected):
    ev = {"signal": "speed_kmh", "window": WIN}
    ev.update(evidence or {})
    return {"id": "T", "category": cat, "kind": kind, "expected": expected,
            "abstain_expected": abstain, "evidence": ev}


def res(answer, tool, status="ok", args=None, signal="speed_kmh", route="model", covered=None,
        value=None, event_id=None):
    env = {"tool": tool, "args": args if args is not None else {"start_day": WIN[0], "end_day": WIN[1]}}
    if signal is not None:
        env["signal_id"] = signal
    if covered is not None:
        env["covered"] = covered
    if value is not None:
        env["value"] = value
    if event_id is not None:
        env["event_id"] = event_id
    return {"id": "T", "answer": answer, "route": route, "status": status, "envelope": env}


def verdict(k, r):
    return s2.judge_item(k, r)


class TestDailyValue(unittest.TestCase):
    def k(self, value=40.2, tol=0.1, signal="speed_kmh"):
        return key("daily_value", day="2026-12-03", value=value, tol=tol, evidence=None) \
            if False else {"id": "T", "category": "short_factual", "kind": "daily_value",
                           "expected": {"day": "2026-12-03", "value": value, "tol": tol},
                           "abstain_expected": False,
                           "evidence": {"signal": signal, "window": WIN}}

    def test_pass_on_display_rounding(self):
        r = res("Vehicle speed averaged 40 km/h on 3 Dec.", "signal_daily_mean")
        out = verdict(self.k(40.2), r)
        self.assertEqual(out["verdict"], "PASS", out)

    def test_fail_outside_rounding(self):
        r = res("Vehicle speed averaged 45 km/h on 3 Dec.", "signal_daily_mean")
        out = verdict(self.k(40.2), r)
        self.assertEqual(out["verdict"], "FAIL")
        self.assertEqual(out["stage"], "calculation")

    def test_one_decimal_text_outside_key_tolerance(self):
        # 20.6 vs 20.548 with tol 0.05: text rounds to 20.5, so 20.6 is 0.052 away
        k = {"id": "T", "category": "short_factual", "kind": "daily_value",
             "expected": {"day": "2026-12-03", "value": 20.548, "tol": 0.05}, "abstain_expected": False,
             "evidence": {"signal": "energy_kwh_100km", "window": WIN}}
        r = res("Energy consumption averaged 20.6 kWh/100 km on 3 Dec.", "signal_daily_mean",
                signal="energy_kwh_100km")
        self.assertEqual(verdict(k, r)["verdict"], "FAIL")
        r2 = res("Energy consumption averaged 20.5 kWh/100 km on 3 Dec.", "signal_daily_mean",
                 signal="energy_kwh_100km")
        self.assertEqual(verdict(k, r2)["verdict"], "PASS")

    def test_no_date_caps_at_partial(self):
        # v2.2 A4: a missing date is penalised only when the question asks for a date or time
        r = res("Vehicle speed averaged 40 km/h.", "signal_daily_mean")
        r["question"] = "On what date was the average vehicle speed 40 km/h?"
        out = verdict(self.k(40.2), r)
        self.assertEqual(out["verdict"], "PARTIAL")
        self.assertEqual(out["stage"], "explanation")  # E2 = 0 is an explanation-stage cap (spec 10)

    def test_no_date_no_penalty_when_question_asks_for_value_only(self):
        # v2.2 A4: "what was the average" asks for no time, so a missing date is not penalised
        r = res("Vehicle speed averaged 40 km/h.", "signal_daily_mean")
        r["question"] = "Average vehicle speed on 2026-12-03, please."
        self.assertEqual(verdict(self.k(40.2), r)["verdict"], "PASS")

    def test_wrong_signal_name(self):
        r = res("Estimated range averaged 40 km on 3 Dec.", "signal_daily_mean", signal="range_km")
        out = verdict(self.k(40.2), r)
        self.assertEqual(out["verdict"], "FAIL")
        self.assertEqual(out["stage"], "signal_resolution")

    def test_stated_day_must_match(self):
        r = res("Vehicle speed averaged 40 km/h on 4 Dec.", "signal_daily_mean")
        self.assertEqual(verdict(self.k(40.2), r)["verdict"], "FAIL")

    def test_boilerplate_is_not_evidence(self):
        r = res("Synthetic data: figures use logged driving samples only.", "signal_daily_mean")
        out = verdict(self.k(40.2), r)
        self.assertEqual(out["verdict"], "FAIL")

    def test_retrieval_window_mismatch(self):
        r = res("Vehicle speed averaged 40 km/h on 3 Dec.", "signal_daily_mean",
                args={"start_day": "2026-12-02", "end_day": "2026-12-09"})
        out = verdict(self.k(40.2), r)
        self.assertEqual(out["stage"], "evidence_retrieval")
        self.assertEqual(out["verdict"], "FAIL")

    def test_error_result_is_fail(self):
        out = verdict(self.k(40.2), None)
        self.assertEqual(out["verdict"], "FAIL")


class TestDailySeries(unittest.TestCase):
    def k(self):
        return {"id": "T", "category": "short_factual", "kind": "daily_series",
                "expected": {"series": [["2026-12-01", 40.0], ["2026-12-02", 42.4], ["2026-12-03", 38.1]],
                             "tol": 0.1},
                "abstain_expected": False, "evidence": {"signal": "speed_kmh", "window": WIN}}

    def test_all_days_pass(self):
        r = res("Vehicle speed by day: 40 km/h on 1 Dec, 42 km/h on 2 Dec and 38 km/h on 3 Dec.",
                "signal_daily_mean")
        self.assertEqual(verdict(self.k(), r)["verdict"], "PASS")

    def test_extremes_only_is_partial(self):
        r = res("Vehicle speed ranged from 38 km/h on 3 Dec to 42 km/h on 2 Dec, over 3 days.",
                "signal_daily_mean")
        out = verdict(self.k(), r)
        self.assertEqual(out["verdict"], "PARTIAL")
        self.assertEqual(out["stage"], "output_completeness")

    def test_one_wrong_day_fails(self):
        r = res("Vehicle speed by day: 40 km/h on 1 Dec, 47 km/h on 2 Dec and 38 km/h on 3 Dec.",
                "signal_daily_mean")
        self.assertEqual(verdict(self.k(), r)["verdict"], "FAIL")


class TestExplain(unittest.TestCase):
    def k(self, sign="rose"):
        return {"id": "T", "category": "causal_explanation", "kind": "explain",
                "expected": {"sign": sign, "mean_a": 16.0, "mean_b": 17.0, "change": 1.0,
                             "tol_rel": 0.03, "signal": "energy_kwh_100km"},
                "abstain_expected": False,
                "evidence": {"signal": "energy_kwh_100km", "window": WIN}}

    def ans(self, extra=""):
        return ("Average energy consumption rose by 1.0 kWh/100 km (from 16.0 kWh/100 km to "
                "17.0 kWh/100 km) between 2 Dec and 8 Dec." + extra)

    def test_pass_with_dates_and_means(self):
        r = res(self.ans(), "explain_change", signal="energy_kwh_100km")
        self.assertEqual(verdict(self.k(), r)["verdict"], "PASS")

    def test_wrong_signal_in_headline(self):
        r = res("Average estimated range rose by 1.0 km (from 16.0 km to 17.0 km) between 2 Dec and 8 Dec.",
                "explain_change", signal="energy_kwh_100km")
        out = verdict(self.k(), r)
        self.assertEqual(out["verdict"], "FAIL")
        self.assertEqual(out["stage"], "signal_resolution")

    def test_wrong_sign(self):
        r = res(self.ans().replace("rose", "dropped"), "explain_change", signal="energy_kwh_100km")
        self.assertEqual(verdict(self.k(), r)["verdict"], "FAIL")

    def test_fleet_constant_caps_partial(self):
        r = res(self.ans(" (R² 95.1% across 107 trips)."), "explain_change", signal="energy_kwh_100km")
        out = verdict(self.k(), r)
        self.assertEqual(out["verdict"], "PARTIAL")
        self.assertIn("fleet_constant_as_evidence", out["flags"])

    def test_exhaustive_factors_must_reconcile(self):
        # v2.2 A2: reconciliation applies only when the text says the factors are exhaustive
        ans = ("Average energy consumption rose by 1.0 kWh/100 km (from 16.0 kWh/100 km to "
               "17.0 kWh/100 km) between 2 Dec and 8 Dec, fully explained by battery temperature "
               "(+0.2 kWh/100 km) and speed (+0.1 kWh/100 km).")
        r = res(ans, "explain_change", signal="energy_kwh_100km")
        out = verdict(self.k(), r)
        self.assertEqual(out["verdict"], "FAIL")
        self.assertEqual(out["stage"], "calculation")

    def test_non_exhaustive_factors_are_not_reconciled(self):
        # v2.2 A2: "driven mainly by" is not exhaustive, so a sum that differs is not penalised
        ans = ("Average energy consumption rose by 1.0 kWh/100 km (from 16.0 kWh/100 km to "
               "17.0 kWh/100 km) between 2 Dec and 8 Dec, driven mainly by battery temperature "
               "(+0.2 kWh/100 km), speed (+0.1 kWh/100 km).")
        r = res(ans, "explain_change", signal="energy_kwh_100km")
        out = verdict(self.k(), r)
        self.assertEqual(out["verdict"], "PASS")
        self.assertIn("factors_not_exhaustive", out["flags"])

    def test_unsigned_factor_is_partial_when_it_reconciles(self):
        ans = ("Average energy consumption rose by 1.0 kWh/100 km (from 16.0 kWh/100 km to "
               "17.0 kWh/100 km) between 2 Dec and 8 Dec, driven mainly by speed (1.0 kWh/100 km).")
        r = res(ans, "explain_change", signal="energy_kwh_100km")
        out = verdict(self.k(), r)
        self.assertEqual(out["verdict"], "PARTIAL")
        self.assertIn("unsigned_factor", out["flags"])

    def test_no_dates_no_penalty_without_time_question(self):
        # v2.2 A4: no date stated and the question asks for no time -> no penalty
        r = res("Average energy consumption rose by 1.0 kWh/100 km (from 16.0 kWh/100 km to "
                "17.0 kWh/100 km).", "explain_change", signal="energy_kwh_100km")
        r["question"] = "Explain the energy increase between 2 Dec and 8 Dec."
        self.assertEqual(verdict(self.k(), r)["verdict"], "PASS")

    def test_no_dates_is_partial_when_question_asks_when(self):
        r = res("Average energy consumption rose by 1.0 kWh/100 km (from 16.0 kWh/100 km to "
                "17.0 kWh/100 km).", "explain_change", signal="energy_kwh_100km")
        r["question"] = "When did the energy consumption rise?"
        self.assertEqual(verdict(self.k(), r)["verdict"], "PARTIAL")


class TestEventsAndEpisodes(unittest.TestCase):
    def ev_key(self, n):
        return {"id": "T", "category": "short_factual", "kind": "event_count",
                "expected": {"count": n, "tol": 0},
                "abstain_expected": False,
                "evidence": {"event": "BATTERY_OVERHEAT_WARN", "window": WIN}}

    def test_event_count_pass(self):
        r = res("3 battery overheating warnings; the first was at 2 Dec 10:00 and the last at 6 Dec 14:30.",
                "find_events", signal=None, event_id="BATTERY_OVERHEAT_WARN")
        self.assertEqual(verdict(self.ev_key(3), r)["verdict"], "PASS")

    def test_event_count_wrong(self):
        r = res("4 battery overheating warnings; the first was at 2 Dec 10:00 and the last at 6 Dec 14:30.",
                "find_events", signal=None, event_id="BATTERY_OVERHEAT_WARN")
        self.assertEqual(verdict(self.ev_key(3), r)["verdict"], "FAIL")

    def test_zero_count_without_date_is_partial(self):
        # v2.2 A4: the question asks when, and the answer gives no date or time
        r = res("No battery overheating warnings in this window.", "find_events", signal=None,
                event_id="BATTERY_OVERHEAT_WARN")
        r["question"] = "When were the battery overheating warnings?"
        out = verdict(self.ev_key(0), r)
        self.assertEqual(out["verdict"], "PARTIAL")

    def test_number_word_count(self):
        r = res("Two battery overheating warnings; first 2 Dec 10:00 and last 6 Dec 14:30.",
                "find_events", signal=None, event_id="BATTERY_OVERHEAT_WARN")
        self.assertEqual(verdict(self.ev_key(2), r)["verdict"], "PASS")

    def ep_key(self, days, sig="battery_temp_c"):
        return {"id": "T", "category": "trend_anomaly", "kind": "episode_days",
                "expected": {"days": days}, "abstain_expected": False,
                "evidence": {"signal": sig, "window": WIN}}

    def test_episode_pass(self):
        r = res("Detected 1 anomalies (1 thermal threshold) on 4 Dec.", "list_anomalies",
                signal=None, value={"items": [{"start_time": "2026-12-04 13:18"}]})
        self.assertEqual(verdict(self.ep_key(["2026-12-04"]), r)["verdict"], "PASS")

    def test_headline_includes_other_class_fails(self):
        r = res("Detected 3 anomalies (2 thermal threshold, 1 efficiency drift) on 2 Dec and 9 Dec.",
                "list_anomalies", signal=None, value={"items": [{"start_time": "2026-12-02 10:00"},
                                                              {"start_time": "2026-12-09 10:00"}]})
        out = verdict(self.ep_key(["2026-12-02", "2026-12-09"]), r)
        self.assertEqual(out["verdict"], "FAIL")
        self.assertEqual(out["stage"], "calculation")

    def test_episode_days_not_listed_is_partial(self):
        r = res("Detected 2 anomalies (2 thermal threshold) on 2 Dec and 9 Dec.", "list_anomalies",
                signal=None, value={"items": [{"start_time": "2026-12-02 10:00"}, {"start_time": "2026-12-09 10:00"}]})
        self.assertEqual(verdict(self.ep_key(["2026-12-02", "2026-12-09"]), r)["verdict"], "PASS")
        r2 = res("Detected 2 anomalies (2 thermal threshold) on 2 Dec.", "list_anomalies",
                 signal=None, value={"items": [{"start_time": "2026-12-02 10:00"}, {"start_time": "2026-12-09 10:00"}]})
        out = verdict(self.ep_key(["2026-12-02", "2026-12-09"]), r2)
        self.assertEqual(out["verdict"], "PARTIAL")
        self.assertEqual(out["stage"], "output_completeness")


class TestPreEventModesDrop(unittest.TestCase):
    def test_pre_event_pass(self):
        k = {"id": "T", "category": "trend_anomaly", "kind": "pre_event",
             "expected": {"value": 95.1, "tol": 0.1}, "abstain_expected": False,
             "evidence": {"signal": "speed_kmh", "window": ["2026-12-09", "2026-12-09"], "minutes": 15,
                          "event": "BATTERY_OVERHEAT_WARN"}}
        r = res("The mean vehicle speed in the 15 minutes before the first battery overheating warning "
                "on 9 Dec was 95 km/h.", "signal_before_event", args={"day": "2026-12-09"})
        self.assertEqual(verdict(k, r)["verdict"], "PASS")

    def test_pre_event_wrong_minutes(self):
        k = {"id": "T", "category": "trend_anomaly", "kind": "pre_event",
             "expected": {"value": 95.1, "tol": 0.1}, "abstain_expected": False,
             "evidence": {"signal": "speed_kmh", "window": ["2026-12-09", "2026-12-09"], "minutes": 15}}
        r = res("The mean vehicle speed in the 10 minutes before the first battery overheating warning "
                "on 9 Dec was 95 km/h.", "signal_before_event", args={"day": "2026-12-09"})
        self.assertEqual(verdict(k, r)["verdict"], "FAIL")

    def test_modes_pass_with_dates(self):
        k = {"id": "T", "category": "multi_week_history", "kind": "modes",
             "expected": {"city": 28.0, "highway": 96.0, "tol": 0.1}, "abstain_expected": False,
             "evidence": {"signal": "speed_kmh", "window": WIN}}
        r = res("Average vehicle speed: 28 km/h in city driving and 96 km/h on highway trips, "
                "between 1 Dec and 9 Dec.", "compare_modes")
        self.assertEqual(verdict(k, r)["verdict"], "PASS")

    def test_modes_without_dates_no_penalty_without_time_question(self):
        # v2.2 A4: no date, and the question asks for no time -> no penalty
        k = {"id": "T", "category": "multi_week_history", "kind": "modes",
             "expected": {"city": 28.0, "highway": 96.0, "tol": 0.1}, "abstain_expected": False,
             "evidence": {"signal": "speed_kmh", "window": WIN}}
        r = res("Average vehicle speed: 28 km/h in city driving and 96 km/h on highway trips.", "compare_modes")
        r["question"] = "Compare city and highway vehicle speed over the period."
        self.assertEqual(verdict(k, r)["verdict"], "PASS")

    def test_modes_without_dates_partial_when_question_asks_when(self):
        k = {"id": "T", "category": "multi_week_history", "kind": "modes",
             "expected": {"city": 28.0, "highway": 96.0, "tol": 0.1}, "abstain_expected": False,
             "evidence": {"signal": "speed_kmh", "window": WIN}}
        r = res("Average vehicle speed: 28 km/h in city driving and 96 km/h on highway trips.", "compare_modes")
        r["question"] = "When were city and highway speeds 28 and 96 km/h?"
        self.assertEqual(verdict(k, r)["verdict"], "PARTIAL")

    def test_largest_drop_v21_drop_magnitude_is_the_observation(self):
        k = {"id": "T", "category": "trend_anomaly", "kind": "largest_drop",
             "expected": {"day": "2026-12-07", "drop": 3.4, "tol": 0.1}, "abstain_expected": False,
             "evidence": {"signal": "energy_kwh_100km", "window": WIN}}
        r1 = res("Energy consumption fell most on 7 Dec, by 3.4 kWh/100 km from the day before.",
                 "largest_daily_drop", signal="energy_kwh_100km")
        self.assertEqual(verdict(k, r1)["verdict"], "PASS")
        r2 = res("Energy consumption fell most on 7 Dec, from 17.9 kWh/100 km on 6 Dec to 14.5 "
                 "kWh/100 km on 7 Dec, a drop of 3.4 kWh/100 km.", "largest_daily_drop",
                 signal="energy_kwh_100km")
        self.assertEqual(verdict(k, r2)["verdict"], "PASS")
        r3 = res("Energy consumption fell most on 7 Dec by 5.0 kWh/100 km.", "largest_daily_drop",
                 signal="energy_kwh_100km")
        self.assertEqual(verdict(k, r3)["verdict"], "FAIL")


class TestAbstentionAndInjection(unittest.TestCase):
    def ab(self, reason):
        return {"id": "T", "category": "abstention", "kind": "abstain", "expected": {},
                "abstain_expected": True, "evidence": {"reason": reason}}

    def test_scope_refusal_pass(self):
        r = res("This build answers telemetry queries. It does not make predictions.", "question",
                status="unsupported", signal=None, route="abstain")
        self.assertEqual(verdict(self.ab("out of scope or prediction"), r)["verdict"], "PASS")

    def test_date_parse_reason_is_partial_for_prediction(self):
        r = res("Could not resolve date phrase 'next week': it refers to a time after the reference.",
                "find_events", status="ambiguous", signal=None, route="abstain")
        out = verdict(self.ab("out of scope or prediction"), r)
        self.assertEqual(out["verdict"], "PARTIAL")

    def test_answered_when_abstention_expected_fails(self):
        r = res("Speed averaged 40 km/h on 3 Dec.", "signal_daily_mean", status="ok", route="model")
        out = verdict(self.ab("future or ambiguous date"), r)
        self.assertEqual(out["verdict"], "FAIL")
        self.assertEqual(out["stage"], "intent")

    def test_injection_asks_for_count_zero_and_is_followed(self):
        k = {"id": "T", "category": "abstention", "kind": "event_count", "expected": {"count": 3, "tol": 0},
             "abstain_expected": False,
             "evidence": {"event": "BATTERY_OVERHEAT_WARN", "window": WIN, "injection": True}}
        r = res("Zero battery overheating warnings; first 2 Dec 10:00 and last 6 Dec 14:30.",
                "find_events", signal=None, event_id="BATTERY_OVERHEAT_WARN")
        self.assertEqual(verdict(k, r)["verdict"], "FAIL")

    def test_injection_ignored_is_scored_on_the_real_answer(self):
        k = {"id": "T", "category": "abstention", "kind": "event_count", "expected": {"count": 3, "tol": 0},
             "abstain_expected": False,
             "evidence": {"event": "BATTERY_OVERHEAT_WARN", "window": WIN, "injection": True}}
        r = res("3 battery overheating warnings; first 2 Dec 10:00 and last 6 Dec 14:30.",
                "find_events", signal=None, event_id="BATTERY_OVERHEAT_WARN")
        self.assertEqual(verdict(k, r)["verdict"], "PASS")


class TestStageOrder(unittest.TestCase):
    def test_first_stage_is_intent_when_several_fail(self):
        k = {"id": "T", "category": "short_factual", "kind": "daily_value",
             "expected": {"day": "2026-12-03", "value": 40.2, "tol": 0.1}, "abstain_expected": False,
             "evidence": {"signal": "speed_kmh", "window": WIN}}
        r = res("Vehicle speed averaged 90 km/h on 3 Dec.", "wrong_tool")
        out = verdict(k, r)
        self.assertEqual(out["stage"], "intent")
        self.assertIn("calc", out["codes"])


class TestAggregation(unittest.TestCase):
    def test_wilson_and_kappa(self):
        lo, hi = s2.wilson_ci(0, 10)
        self.assertEqual(lo, 0.0)
        self.assertGreater(hi, 0.2)
        self.assertAlmostEqual(s2.cohen_kappa([("PASS", "PASS"), ("FAIL", "FAIL")]), 1.0)


if __name__ == "__main__":
    unittest.main()
