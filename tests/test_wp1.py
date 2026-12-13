"""WP1 regression & correctness tests: router calibration, sub-day windows, future-date refusals."""
from __future__ import annotations

import datetime as dt
import os
import unittest
from unittest import mock

from demo import intent_router, pipeline
from demo.tests import helpers


_RULES_MODE = mock.patch.dict(os.environ, {"VGPT_MODE": "rules"})


def setUpModule():
    """These tests pin the rules-mode pipeline (the A/B path); model-first is covered in demo/tests."""
    _RULES_MODE.start()


def tearDownModule():
    _RULES_MODE.stop()


class WP1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        cls.pipe = pipeline.Pipeline(cls.db, use_trained_router=True, use_vss_retriever=True)
        cls.ref = dt.datetime(2026, 10, 15, 14, 30, tzinfo=dt.timezone.utc)

    @classmethod
    def tearDownClass(cls):
        helpers.cleanup()

    def test_router_abstention_threshold_is_reachable_on_ood_text(self):
        tr = intent_router.get_router()
        _pred, src, conf, margin, raw = tr.route_with_diagnostics(
            "asdf qwerty banana xylophone", allowed=pipeline.BENCH_FAMILIES
        )
        self.assertEqual(src, "rules_fallback")
        self.assertLess(conf, 0.35)
        self.assertLess(margin, 0.08)
        self.assertLess(raw, 0.15)

    def test_short_show_signal_query_routes_to_signal_daily_mean(self):
        r = self.pipe.ask("Show speed from 2026-10-10 to 2026-10-14.", "ev_diag", reference_time=self.ref)
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["family"], "signal_daily_mean")
        self.assertEqual(r["args"]["signal"], "speed_kmh")
        self.assertEqual(helpers.unexplained_numbers(r["spoken"], r), [])

    def test_subday_relative_windows_query_exact_timestamps(self):
        r_2h = self.pipe.ask("Average speed in the last 2 hours.", "ev_diag", reference_time=self.ref)
        self.assertEqual(r_2h["status"], "ok")
        self.assertEqual(r_2h["envelope"]["aggregation"], "window_mean")
        self.assertEqual(r_2h["envelope"]["requested"], {"start": "2026-10-15 12:30", "end": "2026-10-15 14:30"})
        self.assertEqual(helpers.unexplained_numbers(r_2h["spoken"], r_2h), [])

        r_am = self.pipe.ask("Average speed this morning.", "ev_diag", reference_time=self.ref)
        self.assertEqual(r_am["status"], "ok")
        self.assertEqual(r_am["envelope"]["aggregation"], "window_mean")
        self.assertEqual(r_am["envelope"]["requested"], {"start": "2026-10-15 00:00", "end": "2026-10-15 12:00"})
        self.assertEqual(helpers.unexplained_numbers(r_am["spoken"], r_am), [])

        r_pm = self.pipe.ask("Average speed last night.", "ev_diag", reference_time=self.ref)
        self.assertEqual(r_pm["status"], "ok")
        self.assertEqual(r_pm["envelope"]["aggregation"], "window_mean")
        self.assertEqual(r_pm["envelope"]["requested"], {"start": "2026-10-14 18:00", "end": "2026-10-15 06:00"})
        self.assertEqual(helpers.unexplained_numbers(r_pm["spoken"], r_pm), [])

    def test_largest_daily_drop_refuses_subday_window_honestly(self):
        r = self.pipe.ask("What was the largest daily drop in speed in the last 2 hours?", "ev_diag", reference_time=self.ref)
        self.assertEqual(r["status"], "unsupported")
        self.assertIsNone(r["envelope"]["value"])

    def test_future_iso_and_calendar_dates_refused_consistently(self):
        r_iso = self.pipe.ask("Show speed on 2026-12-25.", "ev_diag", reference_time=self.ref)
        self.assertEqual(r_iso["status"], "unsupported")
        self.assertIn("future", r_iso["spoken"].lower())

        r_iso_range = self.pipe.ask("Show speed from 2026-10-20 to 2026-10-25.", "ev_diag", reference_time=self.ref)
        self.assertEqual(r_iso_range["status"], "unsupported")
        self.assertIn("future", r_iso_range["spoken"].lower())

        r_cal = self.pipe.ask("Show speed on December 25.", "ev_diag", reference_time=self.ref)
        self.assertEqual(r_cal["status"], "unsupported")
        self.assertIn("future", r_cal["spoken"].lower())

    def test_empty_signal_refused_before_live_llm_and_handoff_routes_to_events(self):
        class _DummyLLM:
            def healthy(self):
                return True

            def chat(self, *args, **kwargs):
                raise AssertionError("LLM must not be called when no signal concept is present")

        pipe_live = pipeline.Pipeline(
            self.db, llm=_DummyLLM(), use_trained_router=True, use_vss_retriever=True
        )
        r_empty = pipe_live.ask("Show me the trend from 2026-10-03 to 2026-10-05.", "synthetic")
        self.assertEqual(r_empty["status"], "unsupported")

        tr = intent_router.get_router()
        fam, src, _conf = tr.route(
            "When did the car hand control back to the driver from 2026-10-01 to 2026-10-10?",
            allowed=pipeline.BENCH_FAMILIES,
        )
        self.assertEqual(fam, "find_events")
        self.assertEqual(src, "trained_ridge")


if __name__ == "__main__":
    unittest.main()
