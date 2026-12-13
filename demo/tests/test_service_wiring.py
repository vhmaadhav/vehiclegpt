"""Pipeline and render wiring for the service-engineer families and the pre-event chain.

The store is the service fixture from test_service_tools (DTCs, SOME/IP outages, QNX log lines).
Rules only: these families take day windows and need no model slot."""
from __future__ import annotations

import datetime as dt
import unittest

from demo import render
from demo.catalogue import BASE_TS, DAY_S
from demo.pipeline import Pipeline, SERVICE_FAMILIES
from demo import catalogue as cat
from demo.tests.test_service_tools import KEY, ServiceFixture


def cat_bench():
    from demo.pipeline import BENCH_FAMILIES
    return BENCH_FAMILIES


def _day(offset: int) -> str:
    return (dt.datetime.fromtimestamp(BASE_TS, dt.timezone.utc) + dt.timedelta(days=offset)).date().isoformat()


class ServiceWiringTests(ServiceFixture):
    def setUp(self):
        cat.VEHICLES[KEY] = {"vehicle_id": "SVC-TEST", "label": "Service fixture", "sources": ("svc-test",)}

    def tearDown(self):
        cat.VEHICLES.pop(KEY, None)

    def _ask(self, q):
        return Pipeline(self.db, llm=None, use_trained_router=True, use_vss_retriever=False).ask(q, KEY)

    def test_families_are_listed_for_routing(self):
        self.assertEqual(set(SERVICE_FAMILIES), {"list_dtcs", "service_availability", "system_log_errors"})

    def test_bench_questions_keep_their_bench_route(self):
        # Widening the router's allowed set once moved 8 held-out bench questions. Bench questions must keep
        # the bench-only winner: a service family wins only when it also wins over all families.
        from demo import intent_router
        pipe = Pipeline(self.db, llm=None, use_trained_router=True, use_vss_retriever=False)
        tr = intent_router.get_router()
        for q in ("On what date did battery temperature fall the most from one day to the next between "
                  "2026-11-01 and 2026-11-08?",
                  "Quick one: energy consumption the day before yesterday, average?"):
            bench_only = tr.route(q, allowed=cat_bench())[0]
            self.assertEqual(pipe._route_family(q)[0], bench_only, q)

    def test_list_dtcs_question_renders_codes_and_counts(self):
        r = self._ask(f"List the diagnostic trouble codes set between {_day(0)} and {_day(1)}.")
        self.assertEqual(r["family"], "list_dtcs")
        self.assertEqual(r["status"], "ok")
        self.assertIn("diagnostic trouble codes", r["spoken"])
        self.assertIn("confirmed", r["spoken"])

    def test_service_availability_renders_outages(self):
        env = self._ask(f"Which SOME/IP services went down between {_day(0)} and {_day(1)}?")
        self.assertEqual(env["family"], "service_availability")
        self.assertIn("SOME/IP", env["spoken"])

    def test_system_log_errors_renders_counts(self):
        r = self._ask(f"How many QNX errors were logged between {_day(0)} and {_day(1)}?")
        self.assertEqual(r["family"], "system_log_errors")
        self.assertIn("QNX log lines", r["spoken"])

    def test_render_handles_empty_service_windows(self):
        env = {"tool": "list_dtcs", "status": "ok", "value": {"dtcs": [], "active_count": 0,
               "confirmed_count": 0}, "sources": [], "args": {}}
        self.assertEqual(render._fact(env, {}), "No diagnostic trouble codes were set in this window.")

    def test_pre_event_chain_is_rendered_when_present(self):
        env = {"tool": "pre_event_replay", "status": "ok", "event_id": "ADAS_DISENGAGE",
               "value": {"event_time": "2026-10-02 12:27", "window_s": 300, "cadence_s": 60,
                         "frame_count": 6, "start_temp_c": 31.0, "peak_temp_c": 31.2, "delta_temp_c": 0.2,
                         "event_time_fmt": None},
               "chain": [{"time": "2026-10-02 12:20", "kind": "dtc", "text": "P0A80 set: battery"}],
               "sources": [], "args": {}}
        text = render._fact(env, {})
        self.assertIn("Before it: 2026-10-02 12:20 P0A80 set: battery.", text)
        env["chain"] = []
        self.assertNotIn("Before it", render._fact(env, {}))


if __name__ == "__main__":
    unittest.main()
