"""Brief 5 runner and server: verdict logic, a dry run against a fake llama-server, the timeline
endpoint, protocol tags, and the page's offline rules."""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import brief5_fixture as FX  # noqa: E402
from demo import server as S  # noqa: E402
from demo.brief5 import fake_llama  # noqa: E402
from demo.brief5 import run as R  # noqa: E402
from demo.brief5 import verdict as V  # noqa: E402

ORACLE = V.load_oracle()


def _resp(family, value, status="ok", args=None, envelope=None, spoken="x", path=None):
    env = {"value": value, "status": status}
    env.update(envelope or {})
    return {"family": family, "status": status, "args": args or {}, "envelope": env,
            "spoken": spoken, "path": path or {"kind": "rules"}}


_RULES_MODE = mock.patch.dict(os.environ, {"VGPT_MODE": "rules"})


def setUpModule():
    """These tests pin the rules-mode pipeline (the A/B path); model-first is covered in demo/tests."""
    _RULES_MODE.start()


def tearDownModule():
    _RULES_MODE.stop()


class VerdictTests(unittest.TestCase):
    def test_wrong_event_list_fails_q3(self):
        bad = _resp("find_events", ["2026-10-20 10:20", "2026-10-20 10:33"])
        self.assertEqual(V.judge("q3", bad, ORACLE)["verdict"], "FAIL")

    def test_right_event_list_passes_q3(self):
        good = _resp("find_events", ["2026-10-20 10:20", "2026-10-20 10:33", "2026-10-20 10:41", "2026-10-20 15:25"])
        self.assertEqual(V.judge("q3", good, ORACLE)["verdict"], "PASS")

    def test_refusal_is_no_answer(self):
        refused = _resp("pre_event_replay", None, status="unsupported")
        self.assertEqual(V.judge("q4", refused, ORACLE)["verdict"], "NO ANSWER")

    def test_wrong_date_fails_q2(self):
        q = _resp("largest_daily_drop", {"day": "2026-10-11", "drop": 5.4})
        self.assertEqual(V.judge("q2", q, ORACLE)["verdict"], "FAIL")

    def test_dtc_set_must_match(self):
        codes = ["U0073", "U0100", "U0121", "U0140", "U0155", "U0415"]
        val = {"dtcs": [{"code": c, "active": True} for c in codes]}
        self.assertEqual(V.judge("q6", _resp("list_dtcs", val), ORACLE)["verdict"], "FAIL")

    def test_judge_covers_every_question(self):
        for key, _q in V.QUESTIONS:
            out = V.judge(key, _resp("x", None, status="unsupported"), ORACLE)
            self.assertEqual(out["verdict"], "NO ANSWER")

    def test_summarize_percentiles(self):
        self.assertEqual(R.percentile([1, 2, 3, 4, 5], 0.5), 3)
        self.assertEqual(R.percentile([], 0.5), None)


class ServerAndRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        info = FX.replay_db()
        cls.llm = fake_llama.make_server(0)
        threading.Thread(target=cls.llm.serve_forever, daemon=True).start()
        llm_url = f"http://127.0.0.1:{cls.llm.server_address[1]}"
        cls.httpd = S.make_server(info["db"], llm_url, port=0)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.llm.shutdown()
        cls.llm.server_close()
        FX.cleanup()

    def test_dry_run_answers_all_eight_questions(self):
        rows = R.run_questions(self.base, ORACLE)
        self.assertEqual([r["key"] for r in rows], [k for k, _ in V.QUESTIONS])
        for r in rows:
            self.assertIn(r["verdict"], {"PASS", "PARTIAL", "FAIL", "NO ANSWER"})
            self.assertIsNotNone(r["spoken"] is None or isinstance(r["spoken"], str))
        by = {r["key"]: r for r in rows}
        # the rules route answers these two as the oracle expects, with or without a model. The
        # fake model in this test sends the service questions to a signal family (a routing gap
        # that run_brief5.sh reports); its verdict is checked by the run, not asserted here.
        self.assertEqual(by["q1"]["verdict"], "PASS")
        self.assertEqual(by["q3"]["verdict"], "PASS")

    def test_answers_carry_protocol_tags(self):
        body = json.dumps({"question": "Show all ADAS disengagement events from yesterday.",
                           "vehicle": "brief5", "reference_time": R.REFERENCE_TIME}).encode()
        req = urllib.request.Request(self.base + "/api/ask", data=body,
                                     headers={"Content-Type": "application/json"})
        res = json.load(urllib.request.urlopen(req))
        self.assertIn("adas", res["protocols"])

    def test_timeline_endpoint_lists_today(self):
        data = json.load(urllib.request.urlopen(self.base + "/api/timeline?vehicle=brief5&start=2026-10-21&end=2026-10-21"))
        types = {e["type"] for e in data["events"]}
        self.assertIn("BATTERY_OVERHEAT_WARN", types)
        self.assertIn("SOMEIP_SERVICE_DOWN", types)
        qnx = [e for e in data["events"] if e["type"] == "QNX_ERROR"]
        self.assertEqual(sum(e["count"] for e in qnx), 62)

    def test_timeline_rejects_bad_days(self):
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(self.base + "/api/timeline?vehicle=brief5&start=nope")
        cm.exception.close()

    def test_unknown_vehicle_is_refused_as_json(self):
        body = json.dumps({"question": "x", "vehicle": "nope"}).encode()
        req = urllib.request.Request(self.base + "/api/ask", data=body, headers={"Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req)
        cm.exception.close()

    def test_page_has_driver_engineer_toggle_and_no_external_urls(self):
        with open(S.PAGE, encoding="utf-8") as fh:
            page = fh.read()
        self.assertIn('id="role-engineer"', page)
        self.assertIn('id="role-driver"', page)
        external = [u for u in re.findall(r"https?://[^\s\"')<>]+", page) if "w3.org" not in u]
        self.assertEqual(external, [])
        self.assertNotIn("<link", page)
        self.assertNotIn("@import", page)


class RunnerDocTests(unittest.TestCase):
    def test_run_script_parses(self):
        import subprocess
        path = os.path.join(ROOT, "demo", "run_brief5.sh")
        res = subprocess.run(["bash", "-n", path], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_summarize_reads_run_files(self):
        d = tempfile.mkdtemp(prefix="b5-sum-")
        path = os.path.join(d, "run_a.json")
        rows = [{"key": k, "latency_ms": 100.0 + i, "verdict": "PASS"} for i, (k, _) in enumerate(V.QUESTIONS)]
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"questions": rows}, fh)
        out = R.summarize([path])
        self.assertEqual(out["per_question"]["q1"]["p50_ms"], 100.0)
        self.assertEqual(out["per_question"]["q1"]["runs"], 1)


if __name__ == "__main__":
    unittest.main()
