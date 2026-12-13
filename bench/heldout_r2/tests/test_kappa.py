"""Kappa tests against a known value (2x2 table a=20, b=5, c=10, d=15 gives kappa 0.4)."""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import kappa  # noqa: E402


def _table(a, b, c, d):
    left = ["yes"] * a + ["yes"] * b + ["no"] * c + ["no"] * d
    right = ["yes"] * a + ["no"] * b + ["yes"] * c + ["no"] * d
    return left, right


def test_cohen_kappa_known_value():
    a, b = _table(20, 5, 10, 15)
    r = kappa.cohen_kappa(a, b)
    assert r["n"] == 50
    assert r["observed_agreement"] == 0.7 and r["expected_agreement"] == 0.5
    assert abs(r["kappa"] - 0.4) < 1e-9


def test_perfect_and_chance_agreement():
    assert kappa.cohen_kappa(["a", "b"], ["a", "b"])["kappa"] == 1.0
    # all same label on both sides -> p_e = 1, defined as kappa 1
    assert kappa.cohen_kappa(["x", "x"], ["x", "x"])["kappa"] == 1.0


def test_adjudicate_uses_adjudicator_on_disagreement_only():
    final = kappa.adjudicate(["yes", "no"], ["yes", "yes"], [None, "yes"])
    assert final == ["yes", "yes"]
    try:
        kappa.adjudicate(["yes"], ["no"], [None])
    except ValueError:
        pass
    else:
        raise AssertionError("missing adjudication must fail")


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
