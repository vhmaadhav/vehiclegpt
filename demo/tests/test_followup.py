"""Deterministic follow-up resolver (demo/agent/followup.py): carry-over, rebinding, comparison, swap, and
the never-guess rules (ambiguity and missing context are Clarify, not a guessed call)."""
from __future__ import annotations

import datetime as dt
import unittest

from demo.agent import followup as F
from demo.agent.followup import Clarify, NotFollowup, PreviousCall, Resolved

# 2026-10-08 is a Thursday. 2026-10-06 is the Tuesday before it.
REF = dt.date(2026, 10, 8)
assert REF.weekday() == 3


def _day_prev(tool="signal_daily_mean", day="2026-10-06", **extra):
    if tool == "signal_daily_mean":
        args = {"signal": "battery_temp_c", "start_day": day, "end_day": day}
    else:
        args = {"start_day": day, "end_day": day}
    args.update(extra)
    return PreviousCall(tool=tool, args=args)


def _window_prev(start="2026-10-05", end="2026-10-07", signal="speed_kmh"):
    return PreviousCall(tool="signal_daily_mean",
                        args={"signal": signal, "start_day": start, "end_day": end})


class RelativeDayTests(unittest.TestCase):
    def test_yesterday_is_anchored_to_the_reference_day(self):
        r = F.resolve_followup("What about yesterday?", _day_prev(), REF)
        self.assertIsInstance(r, Resolved)
        self.assertEqual(r.rule, "relative_day")
        self.assertEqual(r.args["start_day"], "2026-10-07")
        self.assertEqual(r.args["end_day"], "2026-10-07")
        self.assertEqual(r.args["signal"], "battery_temp_c")      # the rest of the previous args carry over
        self.assertEqual(r.tool, "signal_daily_mean")

    def test_yesterday_ignores_a_multi_day_previous_window(self):
        r = F.resolve_followup("and yesterday?", _window_prev(), REF)
        self.assertEqual((r.args["start_day"], r.args["end_day"]), ("2026-10-07", "2026-10-07"))

    def test_the_day_before_chains_from_the_previous_day(self):
        r = F.resolve_followup("and the day before?", _day_prev(day="2026-10-06"), REF)
        self.assertEqual(r.args["start_day"], "2026-10-05")
        self.assertEqual(r.args["end_day"], "2026-10-05")

    def test_the_day_before_a_window_is_the_day_before_its_first_day(self):
        r = F.resolve_followup("the day before", _window_prev("2026-10-05", "2026-10-07"), REF)
        self.assertEqual((r.args["start_day"], r.args["end_day"]), ("2026-10-04", "2026-10-04"))

    def test_the_day_before_yesterday_is_anchored(self):
        r = F.resolve_followup("the day before yesterday", _day_prev(day="2026-10-02"), REF)
        self.assertEqual((r.args["start_day"], r.args["end_day"]), ("2026-10-06", "2026-10-06"))

    def test_the_day_after_moves_forward_but_never_past_the_reference(self):
        r = F.resolve_followup("and the day after?", _day_prev(day="2026-10-06"), REF)
        self.assertEqual(r.args["start_day"], "2026-10-07")
        clar = F.resolve_followup("and the day after?", _day_prev(day="2026-10-08"), REF)
        self.assertIsInstance(clar, Clarify)
        self.assertEqual(clar.reason, "future_day")

    def test_later_and_earlier_keep_the_window_length(self):
        r = F.resolve_followup("earlier", _window_prev("2026-10-05", "2026-10-07"), REF)
        self.assertEqual((r.args["start_day"], r.args["end_day"]), ("2026-10-02", "2026-10-04"))
        self.assertEqual(r.rule, "shift")
        clar = F.resolve_followup("and later?", _window_prev("2026-10-06", "2026-10-08"), REF)
        self.assertIsInstance(clar, Clarify)
        self.assertEqual(clar.reason, "future_day")

    def test_a_week_earlier_shifts_seven_days(self):
        r = F.resolve_followup("a week earlier", _window_prev("2026-10-05", "2026-10-07"), REF)
        self.assertEqual((r.args["start_day"], r.args["end_day"]), ("2026-09-28", "2026-09-30"))


class WeekdayTests(unittest.TestCase):
    def test_weekday_rebinds_to_the_most_recent_earlier_occurrence(self):
        r = F.resolve_followup("and on Tuesday?", _day_prev(), REF)   # Tuesday before Thursday 2026-10-08
        self.assertEqual(r.rule, "weekday")
        self.assertEqual((r.args["start_day"], r.args["end_day"]), ("2026-10-06", "2026-10-06"))

    def test_weekday_keeps_the_previous_window_length(self):
        r = F.resolve_followup("what about wednesday", _window_prev("2026-10-05", "2026-10-07"), REF)
        # most recent Wednesday before the reference whose 3-day window ends before 2026-10-08
        self.assertEqual((r.args["start_day"], r.args["end_day"]), ("2026-09-30", "2026-10-02"))

    def test_bare_weekday_question_with_a_previous_turn(self):
        r = F.resolve_followup("Monday?", _day_prev(), REF)
        self.assertEqual(r.args["start_day"], "2026-10-05")

    def test_the_reference_weekday_is_a_clarify_not_a_guess(self):
        clar = F.resolve_followup("and on Thursday?", _day_prev(), REF)
        self.assertIsInstance(clar, Clarify)
        self.assertEqual(clar.reason, "weekday_is_today")

    def test_abbreviated_weekday_names_are_accepted(self):
        r = F.resolve_followup("and on tues?", _day_prev(), REF)
        self.assertEqual(r.args["start_day"], "2026-10-06")

    def test_explicit_iso_day_rebinding(self):
        r = F.resolve_followup("what about 2026-10-02?", _day_prev(), REF)
        self.assertEqual(r.rule, "explicit_day")
        self.assertEqual((r.args["start_day"], r.args["end_day"]), ("2026-10-02", "2026-10-02"))


class ComparisonTests(unittest.TestCase):
    def test_compare_with_weekday_gives_two_calls_on_the_same_tool(self):
        prev = _day_prev(day="2026-10-07")                       # Wednesday
        r = F.resolve_followup("compare that with Tuesday", prev, REF)
        self.assertIsInstance(r, Resolved)
        self.assertEqual(r.rule, "comparison")
        self.assertEqual(len(r.calls), 2)
        self.assertEqual({c.tool for c in r.calls}, {"signal_daily_mean"})
        windows = [(c.args["start_day"], c.args["end_day"]) for c in r.calls]
        self.assertEqual(windows, [("2026-10-07", "2026-10-07"), ("2026-10-06", "2026-10-06")])
        self.assertEqual({c.args["signal"] for c in r.calls}, {"battery_temp_c"})

    def test_compare_with_yesterday_and_the_day_before(self):
        r = F.resolve_followup("compare that with yesterday", _day_prev(day="2026-10-05"), REF)
        self.assertEqual([c.args["start_day"] for c in r.calls], ["2026-10-05", "2026-10-07"])
        r2 = F.resolve_followup("compare that with the day before", _day_prev(day="2026-10-05"), REF)
        self.assertEqual([c.args["start_day"] for c in r2.calls], ["2026-10-05", "2026-10-04"])

    def test_how_does_that_compare_and_versus_forms(self):
        a = F.resolve_followup("how does that compare with yesterday?", _day_prev(day="2026-10-05"), REF)
        b = F.resolve_followup("that versus yesterday", _day_prev(day="2026-10-05"), REF)
        self.assertIsInstance(a, Resolved)
        self.assertIsInstance(b, Resolved)

    def test_comparing_a_window_uses_the_previous_window_length_for_weekdays(self):
        r = F.resolve_followup("compare that with Tuesday", _window_prev("2026-10-07", "2026-10-09"), REF)
        second = r.calls[1].args
        self.assertEqual((second["start_day"], second["end_day"]), ("2026-09-29", "2026-10-01"))

    def test_comparison_needs_a_previous_turn(self):
        clar = F.resolve_followup("compare that with Tuesday", None, REF)
        self.assertIsInstance(clar, Clarify)
        self.assertEqual(clar.reason, "no_previous_turn")

    def test_comparison_target_that_is_not_a_window_is_a_clarify(self):
        clar = F.resolve_followup("compare battery with speed", _day_prev(), REF)
        self.assertIsInstance(clar, Clarify)
        self.assertEqual(clar.reason, "comparison_target")

    def test_single_day_tool_keeps_single_day_windows_when_compared(self):
        # window phrases keep the previous window's length, so a one-day tool stays on one day
        prev = PreviousCall("pre_event_replay", {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-06", "window_s": 300})
        r = F.resolve_followup("compare that with the week before", prev, REF)
        self.assertIsInstance(r, Resolved)
        self.assertEqual([c.args["day"] for c in r.calls], ["2026-10-06", "2026-09-29"])

    def test_single_day_tool_refuses_a_multi_day_window(self):
        # the guard for a day-only tool when a multi-day window reaches it
        with self.assertRaises(F._Clarify) as ctx:
            F._with_window("pre_event_replay", {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-06",
                                                "window_s": 300}, (dt.date(2026, 10, 5), dt.date(2026, 10, 7)))
        self.assertEqual(ctx.exception.reason, "single_day_tool")

    def test_comparison_of_a_tool_with_no_window_is_a_clarify(self):
        prev = PreviousCall("list_dtcs", {"start_day": "2026-10-06", "end_day": "2026-10-06"})
        r = F.resolve_followup("compare that with Tuesday", prev, REF)
        self.assertIsInstance(r, Resolved)                       # list_dtcs has a window, so this is allowed
        prev2 = PreviousCall("list_dtcs", {})
        self.assertEqual(F.resolve_followup("compare that with Tuesday", prev2, REF).reason, "no_previous_window")


class SignalAndEventSwapTests(unittest.TestCase):
    def test_same_for_battery_temperature_keeps_window_and_tool(self):
        prev = _window_prev("2026-10-05", "2026-10-07", "soc_pct")
        r = F.resolve_followup("same for battery temperature", prev, REF)
        self.assertEqual(r.rule, "signal_swap")
        self.assertEqual(r.args["signal"], "battery_temp_c")
        self.assertEqual((r.args["start_day"], r.args["end_day"]), ("2026-10-05", "2026-10-07"))
        self.assertIn("from soc_pct to battery_temp_c", r.explanation)

    def test_what_about_range_and_speed_and_suffixes(self):
        self.assertEqual(F.resolve_followup("what about range?", _day_prev(), REF).args["signal"], "range_km")
        self.assertEqual(F.resolve_followup("and speed too", _day_prev(), REF).args["signal"], "speed_kmh")
        self.assertEqual(F.resolve_followup("same for the state of charge", _day_prev(), REF).args["signal"],
                         "soc_pct")

    def test_event_swap_for_an_event_tool(self):
        prev = PreviousCall("find_events", {"event_type": "ADAS_DISENGAGE", "start_day": "2026-10-01", "end_day": "2026-10-07"})
        r = F.resolve_followup("same for overheating", prev, REF)
        self.assertEqual(r.rule, "event_swap")
        self.assertEqual(r.args["event_type"], "BATTERY_OVERHEAT_WARN")

    def test_swap_on_a_tool_without_that_slot_is_a_clarify(self):
        prev = PreviousCall("list_dtcs", {"start_day": "2026-10-06", "end_day": "2026-10-06"})
        clar = F.resolve_followup("same for battery temperature", prev, REF)
        self.assertIsInstance(clar, Clarify)
        self.assertEqual(clar.reason, "slot_not_applicable")

    def test_swap_with_no_previous_turn_is_not_guessed(self):
        r = F.resolve_followup("same for battery temperature", None, REF)
        self.assertIsInstance(r, Clarify)
        self.assertEqual(r.reason, "no_previous_turn")

    def test_mixed_window_and_signal_change_is_a_clarify(self):
        clar = F.resolve_followup("and yesterday for the speed", _day_prev(), REF)
        self.assertIsInstance(clar, Clarify)
        self.assertEqual(clar.reason, "combined_change")


class NeverGuessTests(unittest.TestCase):
    def test_a_fresh_question_is_not_a_followup(self):
        for q in ("Show me battery temperature for 2026-10-03",
                  "what were the ADAS takeovers last week",
                  "what about the weekend?"):
            with self.subTest(q=q):
                self.assertIsInstance(F.resolve_followup(q, _day_prev(), REF), NotFollowup)

    def test_empty_question_is_not_a_followup(self):
        self.assertEqual(F.resolve_followup("   ", _day_prev(), REF).reason, "empty_question")

    def test_relative_phrase_with_no_previous_turn_asks(self):
        clar = F.resolve_followup("what about yesterday?", None, REF)
        self.assertIsInstance(clar, Clarify)
        self.assertEqual(clar.reason, "no_previous_turn")
        self.assertIsInstance(F.resolve_followup("yesterday", None, REF), NotFollowup)

    def test_a_previous_window_that_is_missing_is_a_clarify(self):
        prev = PreviousCall("list_dtcs", {})
        clar = F.resolve_followup("what about yesterday?", prev, REF)
        self.assertIsInstance(clar, Clarify)
        self.assertEqual(clar.reason, "no_previous_window")

    def test_ambiguous_signal_phrase_is_a_clarify(self):
        # a phrase is only swapped when it names exactly one catalogue entry
        orig = F._ENTITIES["signal"].get("speed")
        try:
            F._ENTITIES["signal"]["speed"] = {"speed_kmh", "range_km"}
            clar = F.resolve_followup("same for speed", _day_prev(), REF)
            self.assertIsInstance(clar, Clarify)
            self.assertEqual(clar.reason, "signal_ambiguous")
        finally:
            F._ENTITIES["signal"]["speed"] = orig

    def test_the_resolver_is_deterministic(self):
        prev = _day_prev()
        a = F.resolve_followup("and the day before?", prev, REF)
        b = F.resolve_followup("and the day before?", prev, REF)
        self.assertEqual(a, b)

    def test_resolved_args_always_pass_the_tool_validator(self):
        from demo import tools as T
        cases = [
            ("what about yesterday?", _day_prev()),
            ("and on Tuesday?", _window_prev("2026-10-05", "2026-10-07")),
            ("same for range", _day_prev()),
            ("a week earlier", _window_prev("2026-10-05", "2026-10-07")),
        ]
        for q, prev in cases:
            r = F.resolve_followup(q, prev, REF)
            self.assertIsInstance(r, Resolved, q)
            for call in r.calls:
                T.validate_args(call.tool, call.args)

    def test_a_date_before_the_store_is_passed_on_not_clamped(self):
        # the store's own precheck returns outside_retention; the resolver must not invent a clamp
        r = F.resolve_followup("a week earlier", _window_prev("2026-10-02", "2026-10-03"), dt.date(2026, 10, 4))
        self.assertEqual(r.args["start_day"], "2026-09-25")


if __name__ == "__main__":
    unittest.main()
