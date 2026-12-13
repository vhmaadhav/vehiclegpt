"""Scoring tests: Wilson CI against a known value, percentiles, judge rules and the summary."""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import score  # noqa: E402


def test_wilson_known_value_p_half_n_100():
    lo, hi = score.wilson_ci(50, 100)
    assert abs(lo - 0.4038) < 5e-4 and abs(hi - 0.5962) < 5e-4


def test_wilson_edges():
    assert score.wilson_ci(0, 0) == (0.0, 0.0)
    lo, hi = score.wilson_ci(10, 10)
    assert abs(lo - 0.72247) < 1e-4 and hi > 0.999999  # Wilson 95% for 10/10 is [0.7225, 1.0]
    lo0, hi0 = score.wilson_ci(0, 10)
    assert lo0 == 0.0 and abs(hi0 - 0.27753) < 1e-4  # mirror image


def test_percentile_matches_linear_interpolation():
    assert score.percentile([1, 2, 3, 4], 50) == 2.5
    assert abs(score.percentile([1, 2, 3, 4], 95) - 3.85) < 1e-9
    assert score.percentile([], 50) is None


def test_judge_daily_value_and_event_count():
    key = {"id": "x", "kind": "daily_value", "category": "c", "latency_class": "short",
           "abstain_expected": False, "expected": {"day": "2026-11-03", "value": 40.0, "tol": 0.1}}
    good = {"status": "ok", "envelope": {"value": [["2026-11-03", 40.05]]}}
    bad = {"status": "ok", "envelope": {"value": [["2026-11-03", 41.0]]}}
    assert score.judge(key, good)["correct"]
    assert not score.judge(key, bad)["correct"]
    ek = {"id": "y", "kind": "event_count", "category": "c", "latency_class": "short",
          "abstain_expected": False, "expected": {"count": 3, "tol": 0}}
    assert score.judge(ek, {"status": "ok", "envelope": {"count": 3}})["correct"]
    assert not score.judge(ek, {"status": "partial_coverage", "envelope": {"count": 2}})["correct"]


def test_judge_abstention_and_error_and_can():
    ab = {"id": "a", "kind": "abstain", "category": "abstention", "latency_class": "short",
          "abstain_expected": True, "expected": {}}
    assert score.judge(ab, {"status": "unsupported"})["correct"]
    assert not score.judge(ab, {"status": "ok", "envelope": {"value": 3}})["correct"]
    assert not score.judge(ab, {"error": "boom"})["correct"]
    can = {"id": "c", "kind": "can_class", "category": "cyber_physical_can", "latency_class": "complex",
           "abstain_expected": False, "expected": {"class": "NORMAL"}}
    assert score.judge(can, {"can_class": "NORMAL"})["correct"]
    assert not score.judge(can, {"can_class": "CYBER_COMPROMISE_ONLY"})["correct"]


def test_judge_largest_drop_and_explain_sign():
    ld = {"id": "d", "kind": "largest_drop", "category": "t", "latency_class": "complex",
          "abstain_expected": False, "expected": {"day": "2026-11-09", "drop": 4.2, "tol": 0.1}}
    assert score.judge(ld, {"status": "ok", "envelope": {"value": {"day": "2026-11-09", "drop": 4.25}}})["correct"]
    ex = {"id": "e", "kind": "explain", "category": "causal", "latency_class": "complex",
          "abstain_expected": False,
          "expected": {"sign": "fell", "mean_a": 300.0, "mean_b": 280.0, "change": -20.0, "tol_rel": 0.03,
                       "signal": "range_km"}}
    val = {"mean_range_a": 301.0, "mean_range_b": 281.0, "delta_range_km": -20.0}
    assert score.judge(ex, {"status": "ok", "envelope": {"value": val}})["correct"]
    rose = {"mean_range_a": 301.0, "mean_range_b": 340.0, "delta_range_km": 39.0}
    assert not score.judge(ex, {"status": "ok", "envelope": {"value": rose}})["correct"]


def test_score_summary_counts_and_missing():
    keys = [
        {"id": "1", "kind": "event_count", "category": "a", "latency_class": "short",
         "abstain_expected": False, "expected": {"count": 1, "tol": 0}},
        {"id": "2", "kind": "abstain", "category": "b", "latency_class": "short",
         "abstain_expected": True, "expected": {}},
        {"id": "3", "kind": "event_count", "category": "a", "latency_class": "complex",
         "abstain_expected": False, "expected": {"count": 2, "tol": 0}},
    ]
    res = [{"id": "1", "status": "ok", "envelope": {"count": 1}, "route": "rules", "latency_ms": 100},
           {"id": "2", "status": "ok", "envelope": {}, "route": "model", "latency_ms": 200},
           {"id": "3", "status": "ok", "envelope": {"count": 5}, "route": "model", "latency_ms": 300}]
    s = score.score(keys, res)
    assert s["n"] == 3 and s["correct"] == 1
    assert s["per_category"]["a"]["correct"] == 1 and s["per_category"]["a"]["n"] == 2
    assert s["route_mix"] == {"rules": 1, "model": 2}
    assert s["latency_by_class"]["short"]["p50_ms"] == 150.0
    assert s["missing_results"] == []
    s2 = score.score(keys, res[:1])
    assert s2["missing_results"] == ["2", "3"]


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
