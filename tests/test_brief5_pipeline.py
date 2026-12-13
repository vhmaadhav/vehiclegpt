"""Brief 5 pipeline changes: rules-first service routing (paraphrases), the store's own default
window, the most recent warning for pre-event questions, and efficiency wording."""
from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import brief5_fixture as FX  # noqa: E402
from demo.pipeline import Pipeline  # noqa: E402


class ServiceRoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe = Pipeline(FX.replay_db()["db"], llm=None, use_trained_router=True, use_vss_retriever=True)

    @classmethod
    def tearDownClass(cls):
        FX.cleanup()

    def route(self, q):
        return self.pipe._route_family(q)

    def test_fault_code_paraphrases_route_to_dtcs(self):
        for q in ("Any warning lights?", "Any trouble codes?", "Which fault codes are active and what do they mean?",
                  "Are there any active DTCs?", "Show the diagnostic trouble codes."):
            with self.subTest(q=q):
                fam, meta = self.route(q)
                self.assertEqual(fam, "list_dtcs")
                self.assertEqual(meta["route_source"], "service_rule")

    def test_service_outage_paraphrases_route_to_availability(self):
        for q in ("Did any ECU service drop out?", "Were there any SOME/IP service outages today?",
                  "Was any service down today?", "Did a service go offline on 2026-10-21?"):
            with self.subTest(q=q):
                self.assertEqual(self.route(q)[0], "service_availability")

    def test_system_log_paraphrases_route_to_log_errors(self):
        for q in ("Any system log errors before the overheat warning?",
                  "Were there errors in the system logs before the warning?",
                  "Show the QNX log lines from today."):
            with self.subTest(q=q):
                self.assertEqual(self.route(q)[0], "system_log_errors")

    def test_signal_question_with_a_dtc_word_keeps_its_signal_route(self):
        fam, meta = self.route("Why has my driving range reduced over the last two weeks? DTC P0A80 text: note it.")
        self.assertEqual(fam, "explain_change")
        self.assertNotEqual(meta.get("route_source"), "service_rule")

    def test_service_rules_answer_without_a_model(self):
        res = self.pipe.ask("Were there any SOME/IP service outages today?", "brief5",
                            reference_time=None)
        self.assertEqual(res["family"], "service_availability")
        self.assertEqual(res["status"], "ok")
        from demo import server
        self.assertIn("someip", server.protocols_for(res))


class PipelineDefaultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = FX.replay_db()["db"]
        cls.pipe = Pipeline(cls.db, llm=None, use_trained_router=True, use_vss_retriever=True)

    @classmethod
    def tearDownClass(cls):
        FX.cleanup()

    def test_full_window_comes_from_the_store(self):
        self.assertEqual(self.pipe._full_window("brief5"), ("2026-10-01", "2026-10-21"))

    def test_largest_drop_without_dates_uses_the_whole_period(self):
        res = self.pipe.ask("When did energy efficiency show the largest drop?", "brief5")
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["args"]["start_day"], "2026-10-01")
        self.assertEqual(res["args"]["end_day"], "2026-10-21")
        self.assertEqual(res["args"].get("direction"), "rise")
        self.assertIn("rose most", res["spoken"])
        self.assertEqual(res["envelope"]["value"]["day"], "2026-10-21")

    def test_pre_event_without_a_day_uses_the_most_recent_warning(self):
        res = self.pipe.ask("What happened before the battery overheating warning?", "brief5")
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["args"]["day"], "2026-10-21")
        self.assertTrue(res["spoken"].startswith("The most recent battery overheating warning, on 21 Oct 2026."))

    def test_unknown_vehicle_has_no_default_window(self):
        self.assertIsNone(self.pipe._full_window("no_such_vehicle"))


if __name__ == "__main__":
    unittest.main()
