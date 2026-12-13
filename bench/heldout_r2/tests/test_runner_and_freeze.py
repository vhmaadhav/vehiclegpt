"""Runner tests on fake answers (no model, no Pi), overlap sanity, and the freeze check."""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import run_on_pi  # noqa: E402
import overlap  # noqa: E402


class FakePipe:
    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def ask(self, question, vehicle="synthetic", reference_time=None):
        self.calls.append((question, vehicle, reference_time))
        return self.answers[question]


class FakeCan:
    def replay_session(self, sid):
        return {"incidents": [] if sid == "normal_driving" else [
            {"op_incident_id": "op-1", "incident_class": "CYBER_COMPROMISE_ONLY"}]}

    def ask_about_incident(self, op_id, question):
        return {"status": "ok", "value": {"incident_class": "CYBER_COMPROMISE_ONLY"}, "answer": "forged frames"}


def _sampler():
    return {"clock_arm_hz": 1500000000, "temp_c": 60.0, "throttled": "0x0"}


def test_run_questions_routes_latency_and_errors():
    qs = [
        {"id": "q1", "category": "short_factual", "latency_class": "short", "question": "A?",
         "reference_time": "2026-12-13T09:00:00Z", "vehicle": "synthetic"},
        {"id": "q2", "category": "abstention", "latency_class": "short", "question": "B?",
         "reference_time": "2026-12-13T09:00:00Z", "vehicle": "synthetic"},
        {"id": "q3", "category": "short_factual", "latency_class": "short", "question": "C?",
         "reference_time": None, "vehicle": "synthetic"},
    ]
    pipe = FakePipe({
        "A?": {"status": "ok", "spoken": "6.7 C", "envelope": {"value": 6.7}, "path": {"kind": "model"},
               "timings": {"total_ms": 1234.5}},
        "B?": {"status": "unsupported", "spoken": "no", "envelope": {}, "path": {"kind": "none"},
               "timings": {"total_ms": 2.0}},
    })
    recs = run_on_pi.run_questions(pipe, qs, can_service=FakeCan(), sample=_sampler)
    assert recs[0]["route"] == "model" and recs[0]["latency_ms"] == 1234.5 and recs[0]["answer"] == "6.7 C"
    assert recs[1]["route"] == "abstain" and recs[1]["status"] == "unsupported"
    assert recs[2]["error"] is not None  # no answer for C? in the fake: KeyError is recorded, run goes on
    assert pipe.calls[0][2].year == 2026 and pipe.calls[0][2].tzinfo is not None
    assert recs[0]["device_before"]["temp_c"] == 60.0


def test_run_questions_can_path():
    qs = [{"id": "c1", "category": "cyber_physical_can", "latency_class": "complex", "question": "Q?",
           "replay_session": "cyber_temp_spoofing", "reference_time": None},
          {"id": "c2", "category": "cyber_physical_can", "latency_class": "complex", "question": "Q?",
           "replay_session": "normal_driving", "reference_time": None}]
    recs = run_on_pi.run_questions(FakePipe({}), qs, can_service=FakeCan(), sample=_sampler)
    assert recs[0]["can_class"] == "CYBER_COMPROMISE_ONLY" and recs[0]["route"] == "cyber_physical"
    assert recs[1]["can_class"] == "NORMAL"


def test_gate_and_device_state_tolerate_missing_vcgencmd():
    assert run_on_pi.gate_ok({"temp_c": 76.0, "throttled": "0x0"})[0] is False
    assert run_on_pi.gate_ok({"temp_c": 60.0, "throttled": "0x50005"})[0] is False
    assert run_on_pi.gate_ok({"temp_c": 60.0, "throttled": "0x0"})[0] is True
    state = run_on_pi.read_device_state()
    assert set(state) >= {"clock_arm_hz", "temp_c", "throttled"}


def test_overlap_flags_exact_and_date_masked_copies():
    corp = {"gold": ["What was the average range on 2026-10-07?"]}
    rep = overlap.check(["What was the average range on 2026-10-07?",
                         "What was the average range on 2026-12-01?",
                         "Plot the cabin humidity over the lake."], corp)
    assert rep["rows"][0]["exact_match"] is True
    assert rep["rows"][1]["max_cosine"] >= 0.99  # dates are masked, so the template match is found
    assert rep["rows"][2]["max_cosine"] < 0.3


def test_freeze_manifest_verifies():
    # Bench files that are present must match the manifest; absent private/held-back files are
    # reported, not failed; product changes since the freeze are information only.
    r = subprocess.run([sys.executable, os.path.join(HERE, "verify_freeze.py")],
                       capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(HERE)))
    out = json.loads(r.stdout)
    assert r.returncode == 0 and out["ok"] and out["problems"] == [], out
    assert out["product_commit"] == "2aa00e8" and "info" in out


def test_commit_matches_full_and_abbreviated_sha():
    full = "2aa00e8fc75f60b24333cf3c9e5b810fbc8ed98c"
    assert run_on_pi.commit_matches("2aa00e8", full) is True
    assert run_on_pi.commit_matches(full, full) is True
    assert run_on_pi.commit_matches("2aa00e9", full) is False
    assert run_on_pi.commit_matches("2aa00e8", None) is False


def test_run_on_pi_refuses_on_expect_commit_mismatch():
    import tempfile
    out = os.path.join(tempfile.mkdtemp(prefix="r2_refuse_"), "r2.jsonl")
    import contextlib
    import io
    with contextlib.redirect_stderr(io.StringIO()):
        rc = run_on_pi.main(["--out", out, "--expect-commit", "0000000"])
    assert rc == 5 and not os.path.exists(out)


# unittest adapter: the repo runs `python3 -m unittest discover`, so expose each test_* function.
import unittest as _ut


class HeldoutTests(_ut.TestCase):
    pass


for _name, _fn in list(globals().items()):
    if _name.startswith("test_") and callable(_fn):
        setattr(HeldoutTests, _name, (lambda f: lambda self: f())(_fn))


def load_tests(loader, standard_tests, pattern):
    # Python 3.14 loads the adapter class twice through loadTestsFromModule; load it once.
    return loader.loadTestsFromTestCase(HeldoutTests)
