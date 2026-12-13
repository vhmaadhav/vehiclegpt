"""Verifier gap (live UI, brief5): FACTS with rows must not be answered "I don't have data".

Also: FACTS with no data must not be answered with numbers. A failed check triggers the rules
template answer (the fallback), never a silent "verified" model answer.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from demo.agent import verify as V


def _make_temp_brief5_db() -> tuple[str, str]:
    """Build a lightweight self-contained brief5 SQLite DB in a temp folder."""
    from demo import catalogue as cat
    from demo import store as S

    tmp = tempfile.mkdtemp(prefix="vgpt-nodata-b5-")
    db = os.path.join(tmp, "brief5_demo.sqlite")
    src = "replay-brief5_demo"
    base_ts = int(cat.BASE_TS)
    end_ts = base_ts + 21 * 86400
    conn = S._sync_writer(db)
    try:
        conn.executescript(S.SCHEMA)
        with conn:
            conn.execute(
                "INSERT INTO sources VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (src, "BRIEF5-TEST", "synthetic", "brief5 nodata fixture", "test",
                 "t", "0", "test", 60, base_ts, end_ts, 0, "fixture"),
            )
            conn.executemany("INSERT INTO event_types VALUES (?,?,?)", S._event_rows())
            for etype in ("DTC_CONFIRMED", "DTC_REPORTED"):
                conn.execute("INSERT OR IGNORE INTO event_types VALUES (?,?,?)", (etype, etype, etype))
                conn.execute("INSERT INTO event_availability VALUES (?,?,?,?)", (etype, src, 1, "fixture"))
            ev_ts = base_ts + 18 * 86400 + 3600
            for code, status_str in (
                ("P0A80", "status=0x09 testFailed,confirmedDTC"),
                ("P0A7F", "status=0x08 confirmedDTC"),
                ("U0100", "status=0x09 testFailed,confirmedDTC"),
            ):
                detail = json.dumps({"value": code, "unit": "", "raw_ref": status_str, "ts": ev_ts})
                conn.execute(
                    "INSERT INTO events (source_id, ts, type, detail) VALUES (?,?,?,?)",
                    (src, ev_ts, "DTC_CONFIRMED", detail),
                )
    finally:
        conn.close()
    return tmp, db

FACTS_WITH_ROWS = (
    "FACTS\nF0 now=2026-10-21T23:59\n"
    "F1 tool=list_dtcs status=ok window=2026-10-01..2026-10-21\n"
    "F2 rows=7\n"
    "F3 P0A80 Replace the hybrid battery pack; P0A7F; U0100 ...\n"
)
FACTS_NO_DATA = "FACTS\nF0 now=2026-10-21T23:59\nF1 tool=list_dtcs status=no_data_in_window window=2026-10-01..2026-10-21\n"


class HasDataRefusalTests(unittest.TestCase):
    def test_no_data_claim_with_rows_fails(self):
        v = V.verify_answer("I don't have data for that. (window 2026-10-01 to 2026-10-21)",
                            FACTS_WITH_ROWS, has_data=True)
        self.assertFalse(v.passed)
        self.assertTrue(any("says there is none or refuses" in r for r in v.reasons), v.reasons)

    def test_refusal_with_rows_fails(self):
        v = V.verify_answer("I can't answer that from the data (window 2026-10-01 to 2026-10-21).",
                            FACTS_WITH_ROWS, has_data=True)
        self.assertFalse(v.passed)

    def test_no_faults_claim_with_rows_fails(self):
        v = V.verify_answer("There are no active faults (window 2026-10-01 to 2026-10-21).",
                            FACTS_WITH_ROWS, has_data=True)
        self.assertFalse(v.passed)

    def test_a_correct_answer_with_rows_passes(self):
        v = V.verify_answer("Seven fault codes are active, including P0A80 (window 2026-10-01 to 2026-10-21).",
                            FACTS_WITH_ROWS, has_data=True)
        self.assertTrue(v.passed, v.reasons)


class NoDataNumbersTests(unittest.TestCase):
    def test_numbers_without_data_fail(self):
        v = V.verify_answer("The mean range was 323.6 km.", FACTS_NO_DATA, has_data=False)
        self.assertFalse(v.passed)
        self.assertTrue(any("contains numbers" in r for r in v.reasons), v.reasons)

    def test_saying_no_data_without_numbers_passes(self):
        v = V.verify_answer("I don't have data for that window.", FACTS_NO_DATA, has_data=False)
        self.assertTrue(v.passed, v.reasons)


class FallbackOnFailedCheckTests(unittest.TestCase):
    """The loop: a verifier failure on FACTS with rows answers from the rules template, not the model."""

    @classmethod
    def setUpClass(cls):
        from demo.tests.test_agent_brief5_model_first import RulesEchoModel
        from demo import pipeline as pl

        cls._tmp, cls.db = _make_temp_brief5_db()
        cls.rules = pl.Pipeline(cls.db, llm=None)

        class FixedAnswer(RulesEchoModel):
            def stream(self, messages, max_tokens):
                yield "I don't have data for that. "

        cls.model_cls = FixedAnswer
        cls.stub_cls = None

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def test_no_data_answer_with_fault_rows_falls_back_to_the_template(self):
        from demo import pipeline as pl
        from demo.tests.test_agent_brief5_model_first import REF, _Stub

        model = self.model_cls(self.rules)
        with mock.patch("demo.agent.backend.LlamaAgentModel", lambda llm: model), \
                mock.patch.dict(os.environ, {"VGPT_MODE": "model", "VGPT_CALL_GUARD": "on", "VGPT_FAST_CALL": "0"}):
            pipe = pl.Pipeline(self.db, llm=_Stub())
            out = pipe.ask("Which fault codes are active and what do they mean?", "brief5", reference_time=REF)
        self.assertNotEqual(out["mode"], "model", "an unverified 'no data' answer must not be shown as verified")
        self.assertEqual(out["mode"], "rules_fallback")
        self.assertIn("model_reason", out)
        self.assertIn("verifier", out["model_reason"])
        self.assertTrue(any("verifier" in s and "FAILED" in s for s in out["path_taken"]), out["path_taken"])


class WarmupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp, cls.db = _make_temp_brief5_db()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def test_model_first_warms_the_static_agent_prefix_at_startup(self):
        from demo import pipeline as pl
        from demo.agent import prompt as prompt_mod

        class Recorder:
            base = "http://stub"
            timeout = 1.0

            def __init__(self):
                self.completions = []

            def healthy(self, ttl=5.0):
                return True

            def apply_template(self, messages):
                return "\n".join(m["content"] for m in messages)

            def complete(self, prompt, grammar, n_predict):
                self.completions.append((prompt, grammar, n_predict))
                return "", {}

        rec = Recorder()
        with mock.patch.dict(os.environ, {"VGPT_MODE": "model", "VGPT_WARM": "1", "VGPT_FAST_CALL": "0"}):
            pl.Pipeline(self.db, llm=rec)
        self.assertEqual(len(rec.completions), 1, "the static prefix must be prefilled once at startup")
        prompt, grammar, n_predict = rec.completions[0]
        self.assertIn(prompt_mod.system_text().split("\n")[0], prompt)
        self.assertEqual((grammar, n_predict), ("", 1))

    def test_warm_off_sends_nothing(self):
        from demo import pipeline as pl

        class Null:
            base = "http://stub"
            timeout = 1.0
            calls = 0

            def healthy(self, ttl=5.0):
                return True

            def complete(self, *a):
                Null.calls += 1
                return "", {}

        with mock.patch.dict(os.environ, {"VGPT_MODE": "model", "VGPT_WARM": "0"}):
            pl.Pipeline(self.db, llm=Null())
        self.assertEqual(Null.calls, 0)


if __name__ == "__main__":
    unittest.main()
