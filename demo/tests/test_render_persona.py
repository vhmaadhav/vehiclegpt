"""The optional spoken-line persona toggle (clinical default / jarvis), demo/render.py only.

Proves: (1) the grounded clinical sentence is embedded verbatim in the jarvis line - every
number, unit and date is byte-identical; (2) the strict safety auto-override - DTCs,
faults/warnings, ABSTAIN and CLARIFY answers always render clinical with zero flavor,
whatever persona was requested; (3) the card and evidence drawer are never touched; (4) the
toggle is deterministic and the default leaves today's behaviour unchanged.
"""
from __future__ import annotations

import os
import re
import unittest

from demo import render
from demo.pipeline import Pipeline
from demo.tests import helpers

ROOT = helpers.ROOT
QUERIES = os.path.join(ROOT, "data", "queries.jsonl")

_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?: ?[°%]?[A-Za-z°/%]+)?")


class PersonaUnitTests(unittest.TestCase):
    """Pure-function behaviour with synthetic envelopes."""

    def test_unknown_or_missing_persona_is_clinical(self):
        line = "Daily average battery temperature was 33.1 °C over 1 Oct to 14 Oct 2026."
        env = {"status": "ok", "signal_label": "battery temperature"}
        for bad in ("", "YODA", "jarvis-x", None):
            self.assertEqual(render.apply_persona(line, env, bad), line)

    def test_jarvis_embeds_the_grounded_sentence_verbatim(self):
        line = "Daily average battery temperature was 33.1 °C over 1 Oct to 14 Oct 2026."
        env = {"status": "ok", "signal_label": "battery temperature"}
        got = render.apply_persona(line, env, render.PERSONA_JARVIS)
        self.assertTrue(got.startswith("At your service - "))
        self.assertTrue(got.endswith(line))  # the grounded sentence, byte-for-byte
        # every numeric token of the clinical line appears unchanged in the jarvis line
        for tok in _NUM_RE.findall(line):
            self.assertIn(tok, got)
        # deterministic
        self.assertEqual(got, render.apply_persona(line, env, render.PERSONA_JARVIS))

    def test_safety_override_bans_flavor_even_when_jarvis_is_requested(self):
        clean = "Battery temperature peaked at 41.2 °C on 3 Oct 2026."
        cases = [
            ("dtc tool", {"status": "ok", "tool": "list_dtcs"}, clean),
            ("fault label", {"status": "ok", "signal_label": "fault counter"}, clean),
            ("warning event", {"status": "ok", "event_label": "battery overheating warning"}, clean),
            ("anomaly kind", {"status": "ok", "kind": "anomaly"}, clean),
            ("abstain status", {"status": "signal_unreliable"}, clean),
            ("clarify status", {"status": "ambiguous"}, clean),
            ("outside retention (ABSTAIN class)", {"status": "outside_retention"}, clean),
            ("banned term in the line itself",
             {"status": "ok", "signal_label": "battery temperature"},
             "CLARIFY which window: 1 Oct to 2 Oct 2026?"),
        ]
        for name, env, line in cases:
            with self.subTest(case=name):
                self.assertEqual(render.apply_persona(line, env, render.PERSONA_JARVIS), line)
                self.assertFalse(render.flavor_allowed(env, line))

    def test_flavor_only_for_answer_statuses(self):
        line = "Speed averaged 44 km/h."
        for status in ("outside_retention", "no_data_in_window", "signal_unavailable",
                       "unsupported", "ambiguous", "signal_unreliable"):
            with self.subTest(status=status):
                self.assertFalse(render.flavor_allowed({"status": status}, line))


class PersonaEndToEndTests(unittest.TestCase):
    """Real envelopes through the pipeline: numeric fidelity and auto-override on live queries."""

    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        cls.pipe = Pipeline(cls.db)

    @classmethod
    def tearDownClass(cls):
        helpers.cleanup()

    def ask(self, q, veh="synthetic"):
        return self.pipe.ask(q, veh)

    def test_clean_answer_numbers_are_verbatim_under_jarvis(self):
        r = self.ask("What was the daily average battery temperature from 2026-10-01 to 2026-10-07?")
        self.assertEqual(r["status"], "ok")
        clinical = r["spoken"]
        env, path = r["envelope"], r["path"]
        self.assertIn("°C", clinical)
        jarvis = render.apply_persona(clinical, env, render.PERSONA_JARVIS)
        self.assertTrue(jarvis.startswith("At your service - "))
        self.assertTrue(jarvis.endswith(clinical))
        # every number, unit and date token of the grounded line survives byte-identical
        for tok in _NUM_RE.findall(clinical):
            self.assertIn(tok, jarvis)

    def test_dtcs_and_refusals_stay_clinical_under_jarvis(self):
        qs = [
            "List the diagnostic trouble codes logged for this vehicle.",
            "What was the battery temperature from 2026-09-20 to 2026-09-25?",  # outside retention
        ]
        for q in qs:
            r = self.ask(q)
            with self.subTest(question=q, status=r["status"]):
                jarvis = render.apply_persona(r["spoken"], r["envelope"], render.PERSONA_JARVIS)
                self.assertEqual(jarvis, r["spoken"])  # zero flavor, clinical verbatim

    def test_render_persona_touches_only_the_spoken_line(self):
        r = self.ask("What was the daily average battery temperature from 2026-10-01 to 2026-10-07?")
        env, path = r["envelope"], r["path"]
        base = render.render(env, path)
        flav = render.render(env, path, persona=render.PERSONA_JARVIS)
        self.assertEqual(flav["card"], base["card"])
        self.assertEqual(flav["evidence_drawer"], base["evidence_drawer"])
        self.assertEqual(flav["status"], base["status"])
        self.assertNotEqual(flav["spoken"], base["spoken"])  # allowed here: clean ok answer
        self.assertTrue(flav["spoken"].endswith(base["spoken"]))

    def test_default_render_is_unchanged(self):
        r = self.ask("What was the daily average battery temperature from 2026-10-01 to 2026-10-07?")
        env, path = r["envelope"], r["path"]
        # the default persona is clinical: render() output equals the pipeline's own spoken line
        self.assertEqual(render.render(env, path)["spoken"], r["spoken"])


class PersonaWiringTests(unittest.TestCase):
    """The persona is wired end to end: /api/ask body -> pipeline -> render (no UI needed)."""

    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        cls.pipe = Pipeline(cls.db)

    @classmethod
    def tearDownClass(cls):
        helpers.cleanup()

    def test_pipeline_ask_accepts_persona_and_flavors_clean_answers(self):
        q = "What was the daily average battery temperature from 2026-10-01 to 2026-10-07?"
        clinical = self.pipe.ask(q)
        jarvis = self.pipe.ask(q, persona="jarvis")
        self.assertTrue(jarvis["spoken"].startswith("At your service - "))
        self.assertTrue(jarvis["spoken"].endswith(clinical["spoken"]))
        # an unknown persona falls back to clinical
        self.assertEqual(self.pipe.ask(q, persona="yoda")["spoken"], clinical["spoken"])
        # the contextvar resets after the call: a later default ask stays clinical
        self.assertEqual(self.pipe.ask(q)["spoken"], clinical["spoken"])

    def test_pipeline_persona_leaves_safety_answers_clinical(self):
        q = "Hey there! The sun is really bright. Can you partially close the sunshade for me?"
        clinical = self.pipe.ask(q)
        jarvis = self.pipe.ask(q, persona="jarvis")
        self.assertEqual(jarvis["spoken"], clinical["spoken"])  # auto-override via the pipeline too

    def test_server_parse_persona_validates(self):
        from demo import server as srv
        self.assertEqual(srv.parse_persona({}), (None, None))
        self.assertEqual(srv.parse_persona({"persona": "jarvis"}), ("jarvis", None))
        self.assertEqual(srv.parse_persona({"persona": "clinical"}), ("clinical", None))
        self.assertEqual(srv.parse_persona({"persona": "YODA"})[1],
                         "persona must be one of clinical, jarvis")


if __name__ == "__main__":
    unittest.main()
