"""Renderer: one formatter, refusal wording, and the number audit (every number in the rendered
text must come from the result object)."""
from __future__ import annotations

import json
import os
import unittest

from demo import render
from demo.pipeline import Pipeline
from demo.tests import helpers

ROOT = helpers.ROOT
QUERIES = os.path.join(ROOT, "data", "queries.jsonl")


class FormatterTests(unittest.TestCase):
    def test_rounding_by_unit(self):
        self.assertEqual(render.fmt_value(75.8123, "%"), "75.8 %")
        self.assertEqual(render.fmt_value(53.69, "km/h"), "54 km/h")
        self.assertEqual(render.fmt_value(313.66, "km"), "313.7 km")
        self.assertEqual(render.fmt_value(-750.0, "W"), "-750 W")
        self.assertEqual(render.fmt_value(30.75, "°C"), "30.8 °C")

    def test_thousands_and_counts(self):
        self.assertEqual(render.fmt_num(1440), "1,440")
        self.assertEqual(render.fmt_num(0), "0")
        self.assertEqual(render.fmt_num(-0.2, "W"), "0")

    def test_pct_formatting(self):
        self.assertEqual(render.fmt_pct(1.0), "100 %")
        self.assertEqual(render.fmt_pct(0.00071), "0.07 %")
        self.assertEqual(render.fmt_pct(0.0), "0 %")
        self.assertEqual(render.fmt_pct(0.5), "50 %")

    def test_short_dates(self):
        self.assertEqual(render.short_day("2026-10-03"), "3 Oct")
        self.assertEqual(render.short_ts("2026-10-05 18:25"), "5 Oct 18:25")


class SpokenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        cls.pipe = Pipeline(cls.db)

    @classmethod
    def tearDownClass(cls):
        helpers.cleanup()

    def ask(self, q, veh="synthetic"):
        return self.pipe.ask(q, veh)

    def test_refusal_wording_for_outside_retention(self):
        r = self.ask("What was the battery temperature from 2026-09-20 to 2026-09-25?", "mach_e")
        self.assertEqual(r["status"], "outside_retention")
        self.assertEqual(r["spoken"],
                         "Battery temperature records start on 1 Oct. I can summarise 1 Oct to 2 Oct 2026.")

    def test_refusal_wording_for_unavailable_energy(self):
        r = self.ask("Show the energy consumption from 2026-10-01 to 2026-10-02.", "mach_e")
        self.assertEqual(r["status"], "signal_unavailable")
        self.assertTrue(r["spoken"].startswith("Energy consumption is not recorded for Mach-E"))
        self.assertIn("Pack current reads a constant -750 A", r["spoken"])

    def test_partial_says_how_little_is_logged(self):
        r = self.ask("What was the daily average battery temperature from 2026-10-01 to 2026-10-07?",
                     "mach_e")
        self.assertEqual(r["status"], "partial_coverage")
        self.assertIn("Only 123 seconds of your window are logged", r["spoken"])
        self.assertIn("Recorded drives only", r["spoken"])

    def test_ok_sentence_has_one_fact_and_one_limit(self):
        r = self.ask("What was the daily average battery temperature between 2026-10-03 and 2026-10-07?")
        self.assertEqual(r["status"], "ok")
        self.assertIn("daily average battery temperature ranged from", r["spoken"])
        self.assertIn("Synthetic data: figures use logged driving samples only.", r["spoken"])

    def test_card_shows_provenance_and_kind(self):
        r = self.ask("Show the state of charge from 2026-10-01 to 2026-10-02.", "mach_e")
        card = {row["k"]: row for row in r["card"]}
        srcs = card["Sources"]["items"]
        self.assertEqual({s["kind"] for s in srcs}, {"recorded"})
        text = " ".join(s["text"] for s in srcs)
        self.assertIn("MIT", text)
        self.assertIn("7c67e94a0cd0", text)
        self.assertIn("79ddcc7", text)
        self.assertEqual(card["SQL template"]["v"], "rollup_daily_mean")
        self.assertIn("Coverage", card)

    def test_card_reports_rules_only_path(self):
        r = self.ask("What was the daily average battery temperature between 2026-10-03 and 2026-10-07?")
        card = {row["k"]: row for row in r["card"]}
        self.assertEqual(card["Answer path"]["v"], "rules only (no model server)")


def _rendered_texts(pipe, questions):
    for q, veh in questions:
        res = pipe.ask(q, veh)
        yield res, res["spoken"] + "\n" + "\n".join(
            (row["v"] if "v" in row else " ".join(
                (s["text"] for s in row.get("items", [])))) for row in res["card"])


class NumberAuditTests(unittest.TestCase):
    """Every digit run in the spoken line and the card is explained by the result object."""

    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        cls.pipe = Pipeline(cls.db)

    @classmethod
    def tearDownClass(cls):
        helpers.cleanup()

    def audit_questions(self):
        qs = []
        if os.path.exists(QUERIES):
            with open(QUERIES, encoding="utf-8") as fh:
                for i, line in enumerate(fh):
                    if i >= 40:
                        break
                    qs.append((json.loads(line)["question"], "synthetic"))
        qs += [
            ("What was the daily average battery temperature between 2026-10-03 and 2026-10-07?", "synthetic"),
            ("When did range show the largest drop between 2026-10-01 and 2026-10-08?", "synthetic"),
            ("Show all battery overheating warnings between 2026-10-01 and 2026-10-07.", "synthetic"),
            ("What was the average state of charge in the 15 minutes before the first ADAS driver takeover on 2026-10-05?", "synthetic"),
            ("What was the average state of charge in the 15 minutes before the first overheating alert on 2026-10-04?", "synthetic"),
            ("Compare speed between city and highway driving from 2026-10-03 to 2026-10-07.", "synthetic"),
            ("Compare speed between city and highway driving from 2026-10-03 to 2026-10-07.", "mach_e"),
            ("Show the energy consumption from 2026-10-01 to 2026-10-02.", "mach_e"),
            ("What was the battery temperature from 2026-09-20 to 2026-09-25?", "mach_e"),
            ("What was the daily average battery temperature from 2026-10-01 to 2026-10-07?", "mach_e"),
            ("What was the daily average speed from 2026-10-01 to 2026-10-02?", "mach_e"),
            ("Show the cruise state changes from 2026-10-01 to 2026-10-02.", "mach_e"),
            ("What was the average state of charge in the 2 minutes before the first cruise state change on 2026-10-02?", "mach_e"),
            ("Why did my range drop between 2026-10-01 and 2026-10-28?", "ev_diag"),
            ("What happened in the 180 seconds before the battery overheating warning on 2026-10-06?", "ev_diag"),
            ("Show detected anomalies from 2026-10-01 to 2026-10-28.", "ev_diag"),
            ("Summarize highway and urban trips from 2026-10-01 to 2026-10-28.", "ev_diag"),
            ("What was the daily average battery temperature last week?", "ev_diag"),
            ("Why is the sky blue?", "synthetic"),
            ("Compare battery temperature and state of charge from 2026-10-03 to 2026-10-07.", "synthetic"),
            ("Show the daily average battery temperature from 2026-10-03.", "synthetic"),
            ("What was the mean compressor power from 2026-10-03 to 2026-10-07?", "synthetic"),
        ]
        return qs

    def test_every_number_in_text_comes_from_the_result(self):
        seen_statuses = set()
        checked = 0
        for q, veh in self.audit_questions():
            res = self.pipe.ask(q, veh)
            seen_statuses.add(res["status"])
            texts = [res["spoken"]] + [row.get("v", "") for row in res["card"]]
            for row in res["card"]:
                for s in row.get("items", []):
                    texts.append(s["text"])
            for text in texts:
                bad = helpers.unexplained_numbers(text, res)
                self.assertEqual(bad, [], f"{q!r} [{veh}] -> {bad} in {text!r}")
                checked += 1
        self.assertGreater(checked, 50)
        # the audit must exercise the refusal and partial paths too
        for need in ("ok", "partial_coverage", "outside_retention", "signal_unavailable",
                     "unsupported", "ambiguous", "no_data_in_window"):
            self.assertIn(need, seen_statuses, need)

    def test_checker_catches_an_invented_number(self):
        res = self.pipe.ask("What was the daily average battery temperature between 2026-10-03 and 2026-10-07?")
        fake = res["spoken"] + " The peak was 42.7 °C."
        self.assertIn("42.7", helpers.unexplained_numbers(fake, res))

    def test_checker_catches_a_wrong_date(self):
        res = self.pipe.ask("What was the daily average battery temperature between 2026-10-03 and 2026-10-07?")
        self.assertIn("17", helpers.unexplained_numbers(res["spoken"] + " on 17 Oct", res))


if __name__ == "__main__":
    unittest.main()
