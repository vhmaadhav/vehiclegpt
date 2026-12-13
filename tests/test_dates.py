"""Unit tests for demo.dates: relative phrases resolve to explicit windows, or are refused.

Expected windows below were derived by hand from the reference, not from the code.
Reference: 2026-11-22 09:00 Asia/Kolkata (+05:30), a Sunday.

Run: python3 -m unittest discover -s tests -v   (also works with pytest -q tests/test_dates.py)
"""
from __future__ import annotations

import os
import sys
import unittest
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from demo import dates  # noqa: E402
from demo.dates import DateRefusal, resolve  # noqa: E402

TZ = "Asia/Kolkata"
REF = datetime(2026, 11, 22, 9, 0, tzinfo=ZoneInfo(TZ))


def T(s: str) -> datetime:
    """Timestamp with explicit offset, e.g. T('2026-11-21T18:00+05:30')."""
    return datetime.fromisoformat(s)


# (phrase, expected start, expected end) for REF.
TABLE = [
    ("today", "2026-11-22T00:00+05:30", "2026-11-22T09:00+05:30"),
    ("Yesterday", "2026-11-21T00:00+05:30", "2026-11-22T00:00+05:30"),
    ("yesterday.", "2026-11-21T00:00+05:30", "2026-11-22T00:00+05:30"),
    ("the day before yesterday", "2026-11-20T00:00+05:30", "2026-11-21T00:00+05:30"),
    ("this morning", "2026-11-22T00:00+05:30", "2026-11-22T09:00+05:30"),
    ("last night", "2026-11-21T18:00+05:30", "2026-11-22T06:00+05:30"),
    ("last 3 days", "2026-11-19T09:00+05:30", "2026-11-22T09:00+05:30"),
    ("last two weeks", "2026-11-08T09:00+05:30", "2026-11-22T09:00+05:30"),
    ("last 14 days", "2026-11-08T09:00+05:30", "2026-11-22T09:00+05:30"),
    ("last 30 days", "2026-10-23T09:00+05:30", "2026-11-22T09:00+05:30"),
    ("last 1 week", "2026-11-15T09:00+05:30", "2026-11-22T09:00+05:30"),
    ("past 2 days", "2026-11-20T09:00+05:30", "2026-11-22T09:00+05:30"),
    ("last 24 hours", "2026-11-21T09:00+05:30", "2026-11-22T09:00+05:30"),
    ("last 2 hours", "2026-11-22T07:00+05:30", "2026-11-22T09:00+05:30"),
    ("last hour", "2026-11-22T08:00+05:30", "2026-11-22T09:00+05:30"),
    ("last week", "2026-11-09T00:00+05:30", "2026-11-16T00:00+05:30"),
    ("last month", "2026-10-01T00:00+05:30", "2026-11-01T00:00+05:30"),
    ("since Monday", "2026-11-16T00:00+05:30", "2026-11-22T09:00+05:30"),
    ("since Wednesday", "2026-11-18T00:00+05:30", "2026-11-22T09:00+05:30"),
    ("since last Monday", "2026-11-16T00:00+05:30", "2026-11-22T09:00+05:30"),
    ("since last Friday", "2026-11-20T00:00+05:30", "2026-11-22T09:00+05:30"),
    ("on Friday", "2026-11-20T00:00+05:30", "2026-11-21T00:00+05:30"),
    ("on monday", "2026-11-16T00:00+05:30", "2026-11-17T00:00+05:30"),
    ("on Sunday", "2026-11-22T00:00+05:30", "2026-11-22T09:00+05:30"),
    ("last Monday", "2026-11-16T00:00+05:30", "2026-11-17T00:00+05:30"),
    ("3 days ago", "2026-11-19T00:00+05:30", "2026-11-20T00:00+05:30"),
    ("one day ago", "2026-11-21T00:00+05:30", "2026-11-22T00:00+05:30"),
    ("14 days ago", "2026-11-08T00:00+05:30", "2026-11-09T00:00+05:30"),
    ("7 days ago", "2026-11-15T00:00+05:30", "2026-11-16T00:00+05:30"),
    ("0 days ago", "2026-11-22T00:00+05:30", "2026-11-22T09:00+05:30"),
    ("between 2026-11-01 and 2026-11-10", "2026-11-01T00:00+05:30", "2026-11-11T00:00+05:30"),
    ("between 2026-11-15 and 2026-11-22", "2026-11-15T00:00+05:30", "2026-11-22T09:00+05:30"),
    ("2026-11-05", "2026-11-05T00:00+05:30", "2026-11-06T00:00+05:30"),
    ("2026-11-22", "2026-11-22T00:00+05:30", "2026-11-22T09:00+05:30"),
]

# Ambiguous or unsupported phrases that must be refused. The first six are the
# required ambiguous ones; the rest cover future, vague and out-of-scope forms.
REFUSALS = [
    "recently",
    "a while ago",
    "the other day",
    "last one",
    "a few days ago",
    "last few days",
    "two weeks ago",
    "last day",
    "since Sunday",
    "monday",
    "tomorrow",
    "tonight",
    "next week",
    "this week",
    "soon",
    "earlier",
    "on the weekend",
    "last year",
    "last 0 days",
    "last 90 minutes",
    "2026-13-01",
    "between 2026-11-10 and 2026-11-01",
    "between 2026-11-25 and 2026-11-30",
    "2026-11-22T09:00",
    "",
]


class ResolveTable(unittest.TestCase):
    def test_table_has_at_least_30_phrasings(self):
        self.assertGreaterEqual(len(TABLE), 30)

    def test_phrasings_resolve_to_expected_windows(self):
        for phrase, start, end in TABLE:
            with self.subTest(phrase=phrase):
                w = resolve(phrase, REF, TZ)
                self.assertEqual(w.start, T(start))
                self.assertEqual(w.end, T(end))
                self.assertEqual(w.start.utcoffset(), T(start).utcoffset())
                self.assertLessEqual(w.end, REF)

    def test_ambiguous_or_unsupported_phrases_are_refused_with_reason(self):
        self.assertGreaterEqual(len(REFUSALS), 6)
        for phrase in REFUSALS:
            with self.subTest(phrase=phrase):
                with self.assertRaises(DateRefusal) as cm:
                    resolve(phrase, REF, TZ)
                self.assertTrue(cm.exception.reason)
                self.assertIsInstance(cm.exception, ValueError)

    def test_refusal_reason_names_the_problem(self):
        with self.assertRaises(DateRefusal) as cm:
            resolve("recently", REF, TZ)
        self.assertIn("vague", cm.exception.reason)
        with self.assertRaises(DateRefusal) as cm:
            resolve("tomorrow", REF, TZ)
        self.assertIn("after the reference", cm.exception.reason)
        with self.assertRaises(DateRefusal) as cm:
            resolve("two weeks ago", REF, TZ)
        self.assertIn("ambiguous", cm.exception.reason)

    def test_rule_names_are_reported(self):
        self.assertEqual(resolve("yesterday", REF, TZ).rule, "yesterday")
        self.assertEqual(resolve("last 3 days", REF, TZ).rule, "rolling_days")
        self.assertEqual(resolve("last 24 hours", REF, TZ).rule, "rolling_hours")
        self.assertEqual(resolve("2026-11-05", REF, TZ).rule, "iso_date")

    def test_iso_date_is_taken_literally_not_relative_to_reference(self):
        w = resolve("2026-01-02", REF, TZ)
        self.assertEqual(w.start, T("2026-01-02T00:00+05:30"))
        self.assertEqual(w.end, T("2026-01-03T00:00+05:30"))


class ReferenceAndZone(unittest.TestCase):
    def test_reference_in_utc_is_converted_to_zone(self):
        # 2026-11-21 20:30 UTC is 2026-11-22 02:00 in Asia/Kolkata.
        ref = datetime(2026, 11, 21, 20, 30, tzinfo=timezone.utc)
        w = resolve("today", ref, TZ)
        self.assertEqual(w.start, T("2026-11-22T00:00+05:30"))
        self.assertEqual(w.end, T("2026-11-22T02:00+05:30"))

    def test_same_phrase_different_reference_gives_different_window(self):
        a = resolve("yesterday", REF, TZ)
        b = resolve("yesterday", datetime(2026, 11, 25, 9, 0, tzinfo=ZoneInfo(TZ)), TZ)
        self.assertNotEqual(a.start, b.start)

    def test_naive_reference_is_a_caller_error(self):
        with self.assertRaises(ValueError) as cm:
            resolve("yesterday", datetime(2026, 11, 22, 9, 0), TZ)
        self.assertNotIsInstance(cm.exception, DateRefusal)

    def test_unknown_timezone_is_a_caller_error(self):
        with self.assertRaises(ValueError) as cm:
            resolve("yesterday", REF, "Mars/Olympus")
        self.assertNotIsInstance(cm.exception, DateRefusal)

    def test_dst_last_24_hours_is_exact_elapsed_time(self):
        # New York springs forward on 2026-03-08. 24 elapsed hours before
        # 2026-03-08 12:00 EDT (16:00 UTC) is 2026-03-07 16:00 UTC = 11:00 EST.
        ref = datetime(2026, 3, 8, 12, 0, tzinfo=ZoneInfo("America/New_York"))
        w = resolve("last 24 hours", ref, "America/New_York")
        self.assertEqual(w.start, T("2026-03-07T11:00-05:00"))
        self.assertEqual(w.end, ref)

    def test_dst_last_2_days_keeps_local_clock_time(self):
        ref = datetime(2026, 3, 9, 12, 0, tzinfo=ZoneInfo("America/New_York"))
        w = resolve("last 2 days", ref, "America/New_York")
        self.assertEqual(w.start, T("2026-03-07T12:00-05:00"))

    def test_yesterday_across_dst_day_starts_at_local_midnight(self):
        ref = datetime(2026, 3, 8, 12, 0, tzinfo=ZoneInfo("America/New_York"))
        w = resolve("yesterday", ref, "America/New_York")
        self.assertEqual(w.start, T("2026-03-07T00:00-05:00"))
        self.assertEqual(w.end, T("2026-03-08T00:00-05:00"))


class Normalisation(unittest.TestCase):
    def test_case_whitespace_and_punctuation_are_ignored(self):
        a = resolve("  Last   THREE days?  ", REF, TZ)
        b = resolve("last 3 days", REF, TZ)
        self.assertEqual((a.start, a.end), (b.start, b.end))
        self.assertEqual(a.phrase, "last three days")

    def test_curly_apostrophe_accepted(self):
        self.assertEqual(resolve("since last Friday", REF, TZ).start, T("2026-11-20T00:00+05:30"))

    def test_weekday_abbreviations(self):
        w = resolve("on Fri", REF, TZ)
        self.assertEqual(w.start, T("2026-11-20T00:00+05:30"))


class Constants(unittest.TestCase):
    def test_module_exposes_supported_forms(self):
        self.assertIn("yesterday", dates.SUPPORTED_FORMS)


class CalendarDates(unittest.TestCase):
    def test_spoken_and_written_calendar_dates_resolve(self):
        cases = [
            ("October 3, 2026", "2026-10-03T00:00+05:30", "2026-10-04T00:00+05:30"),
            ("3 Oct 2026", "2026-10-03T00:00+05:30", "2026-10-04T00:00+05:30"),
            ("Oct 3rd", "2026-10-03T00:00+05:30", "2026-10-04T00:00+05:30"),
            ("between October 3 and October 7", "2026-10-03T00:00+05:30", "2026-10-08T00:00+05:30"),
            ("from Oct 3, 2026 to Oct 7, 2026", "2026-10-03T00:00+05:30", "2026-10-08T00:00+05:30"),
            ("between 3rd October and 7th October", "2026-10-03T00:00+05:30", "2026-10-08T00:00+05:30"),
        ]
        for phrase, s, e in cases:
            with self.subTest(phrase=phrase):
                w = resolve(phrase, REF, TZ)
                self.assertEqual(w.start, T(s))
                self.assertEqual(w.end, T(e))

    def test_extract_calendar_dates_handles_asr_and_refuses_future(self):
        found = dates.extract_calendar_dates(
            "What was speed between October 32026 and October 7, 2026?", REF, TZ)
        self.assertEqual([d.isoformat() for d, _ in found], ["2026-10-03", "2026-10-07"])
        with self.assertRaises(DateRefusal):
            dates.extract_calendar_dates("Show range on December 25", REF, TZ)


if __name__ == "__main__":
    unittest.main()
