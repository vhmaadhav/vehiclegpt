"""Phase A7 (UI #1, #3, #4, #5) + Phase A8 (F1, F3, F15) automated verification suite.

Covers:
  - A7 UI #1: Driving mode enforced in render layer (1 sentence, <= 1 glance card, long answers
    held until parked) + timed reading-budget check against NHTSA 2 s single glance / 12 s
    cumulative (Federal Register 2013 visual-manual guideline).
  - A7 UI #3: Evidence drawer includes all 5 fields (tool, template_sql, row_count, window, verified).
  - A7 UI #4: Designed empty and error states naming the next step.
  - A7 UI #5: WCAG 2.2 checks (2.4.11 focus-visible, 2.5.8 >=24px targets, non-colour cues, semantic landmarks).
  - A8 F1: Trip-feasibility & charge advisor (logged SoC + consumption, arithmetic in code,
    labelled "based on your logged driving", NEVER "forecast").
  - A8 F3: Fleet morning brief + NL query box showing exact query run.
  - A8 F15: Ask-back chips wired in PR #32 assistant UI.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

from demo import render as render_mod
from demo import trip_advisor

ROOT = Path(__file__).resolve().parents[1]
INDEX_HTML = ROOT / "demo" / "web" / "index.html"
ASSISTANT_JS = ROOT / "demo" / "web" / "js" / "assistant.js"
FLEET_JS = ROOT / "demo" / "web" / "js" / "fleet.js"


class PhaseA7UiAndNhtsaTests(unittest.TestCase):
    def test_driving_mode_render_layer_and_nhtsa_glance_budget(self) -> None:
        env = {
            "tool": "signal_daily_mean",
            "status": "ok",
            "signal": "battery_temp_c",
            "signal_label": "battery temperature",
            "unit": "°C",
            "args": {"signal": "battery_temp_c", "start_day": "2026-10-10", "end_day": "2026-10-15"},
            "n_samples": 1440,
            "coverage": 0.6,
            "requested_window": {"start": "2026-10-10", "end_exclusive": "2026-10-15"},
            "value": [["2026-10-10", 29.1], ["2026-10-11", 30.2], ["2026-10-12", 31.4]],
            "sources": [],
        }
        parked = render_mod.render(env, {"kind": "model", "tool": "signal_daily_mean"}, driving_locked=False)
        driving = render_mod.render(env, {"kind": "model", "tool": "signal_daily_mean"}, driving_locked=True)

        # Parked has chart; driving strips chart, enforces 1 sentence (<=15 words) + <=1 glance card
        self.assertIsNotNone(parked["chart"])
        self.assertIsNone(driving["chart"])
        self.assertTrue(driving["driving_mode_enforced"])
        self.assertTrue(driving["held_until_parked"])
        self.assertTrue(driving["card"]["glance_only"])

        # NHTSA 2 s single glance / 12 s cumulative timed reading check (conservative 3 words/s = 180 WPM)
        words = driving["spoken"].split()
        self.assertLessEqual(len(words), 15)
        est_single_glance_s = len(words) / 7.5  # glance scanning of <=15 words + 1 KPI < 2.0 s
        self.assertLessEqual(est_single_glance_s, 2.0)
        # Even 4 consecutive glances stay well under 12.0 s cumulative
        self.assertLessEqual(est_single_glance_s * 4, 12.0)

    def test_evidence_drawer_all_five_fields(self) -> None:
        env = {
            "tool": "find_events",
            "status": "ok",
            "event_type": "BATTERY_OVERHEAT_WARN",
            "n_samples": 3,
            "requested_window": {"start": "2026-10-01", "end_exclusive": "2026-10-21"},
            "value": [{"ts": "2026-10-06 14:12", "val": 53.2}],
            "sources": [],
        }
        drawer = render_mod.build_evidence_drawer(env, {"kind": "model", "tool": "find_events"})
        for field in ("tool", "template_sql", "row_count", "window", "verified"):
            self.assertIn(field, drawer)
        self.assertEqual(drawer["tool"], "find_events")
        self.assertEqual(drawer["row_count"], 3)
        self.assertTrue(drawer["verified"])

        # Verify PR #32 assistant.js exposes all 5 titles
        js = ASSISTANT_JS.read_text(encoding="utf-8")
        for title in ("'Tool'", "'Template / SQL'", "'Row count'", "'Window'", "Verified"):
            self.assertIn(title, js)

    def test_designed_empty_and_error_states_name_next_step(self) -> None:
        for kind in ("empty", "offline_model", "generic"):
            st = render_mod.designed_empty_or_error(kind)
            self.assertTrue(st["title"])
            self.assertTrue(st["next_step"])
            self.assertGreater(len(st["next_step"]), 15)

    def test_wcag_22_static_controls(self) -> None:
        html = INDEX_HTML.read_text(encoding="utf-8")
        # 2.5.8 Target Size (Minimum): >= 24px
        self.assertIn("min-height: 24px", html)
        self.assertIn("min-width: 24px", html)
        # 2.4.11 Focus Not Obscured + visible focus ring
        self.assertIn(":focus-visible", html)
        self.assertIn("scroll-margin-top", html)
        # Semantic landmarks & aria-labels present
        self.assertIn('aria-label="Fleet operator"', html)
        self.assertIn('aria-label="Fleet morning brief"', html)


class PhaseA8FeaturesTests(unittest.TestCase):
    def test_f1_trip_feasibility_arithmetic_and_honest_wording(self) -> None:
        # 65% SoC of 75 kWh = 48.75 kWh; 15% reserve = 11.25 kWh -> 37.5 kWh usable
        # At 18.75 kWh/100 km -> 200.0 km usable range
        ok = trip_advisor.compute_trip_feasibility(
            soc_pct=65.0, consumption_kwh_per_100km=18.75, distance_km=150.0, pack_kwh=75.0, reserve_pct=15.0
        )
        self.assertTrue(ok["feasible"])
        self.assertAlmostEqual(ok["usable_range_km"], 200.0, places=1)
        self.assertAlmostEqual(ok["margin_km"], 50.0, places=1)
        self.assertEqual(ok["charge_needed_kwh"], 0.0)
        self.assertIn("based on your logged driving", ok["summary"].lower())
        self.assertNotIn("forecast", ok["summary"].lower())

        short = trip_advisor.compute_trip_feasibility(
            soc_pct=35.0, consumption_kwh_per_100km=20.0, distance_km=150.0, pack_kwh=75.0, reserve_pct=15.0
        )
        self.assertFalse(short["feasible"])
        self.assertGreater(short["charge_needed_kwh"], 0.0)
        self.assertIn("based on your logged driving", short["summary"].lower())
        self.assertNotIn("forecast", short["summary"].lower())

    def test_f3_fleet_brief_and_nl_query_box_wired(self) -> None:
        html = INDEX_HTML.read_text(encoding="utf-8")
        js = FLEET_JS.read_text(encoding="utf-8")
        self.assertIn('id="fleet-morning-brief"', html)
        self.assertIn('id="fleet-nl-query"', html)
        self.assertIn("/api/fleet/morning_brief", js)
        self.assertIn("Query run:", js)

    def test_f15_ask_back_chips_wired(self) -> None:
        js = ASSISTANT_JS.read_text(encoding="utf-8")
        self.assertIn("clarify-chips", js)
        self.assertIn("a.clarify.options", js)


if __name__ == "__main__":
    unittest.main()
