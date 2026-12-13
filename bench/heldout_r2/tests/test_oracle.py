"""Oracle tests: hand-checked items on a tiny fixture, plus a cross-check of the oracle on the
real held-out CSVs against the generator's ground truth (the generator injected the faults)."""
import json
import os
import sys
import calendar

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import oracle  # noqa: E402


def _ts(day, minute):
    d = day.split("-")
    return calendar.timegm((int(d[0]), int(d[1]), int(d[2]), 0, 0, 0)) + minute * 60


def _row(ts, mode="city", temp=30.0, rng=50.0, speed=20.0, soc=80.0, energy=15.0):
    return {"ts": ts, "mode": mode, "battery_temp_c": temp, "range_km": rng,
            "speed_kmh": speed, "soc_pct": soc, "energy_kwh_100km": energy}


def test_daily_mean_and_largest_drop_hand_checked():
    # day 1 temps 30, 40 -> mean 35; day 2 temp 50 -> mean 50; day 3 temp 20 -> mean 20
    rows = [_row(_ts("2026-11-01", 0), temp=30), _row(_ts("2026-11-01", 1), temp=40),
            _row(_ts("2026-11-02", 0), temp=50), _row(_ts("2026-11-03", 0), temp=20)]
    f = oracle.Fleet(rows, [])
    assert f.daily_mean("battery_temp_c", "2026-11-01") == 35.0
    assert f.daily_series("battery_temp_c", "2026-11-01", "2026-11-03") == [
        ("2026-11-01", 35.0), ("2026-11-02", 50.0), ("2026-11-03", 20.0)]
    # drops: 2->3 is 30, 1->2 is -15; the largest drop is reported on day 3
    assert f.largest_drop("battery_temp_c", "2026-11-01", "2026-11-03") == ("2026-11-03", 30.0)


def test_event_window_and_pre_event_mean_hand_checked():
    rows = [_row(_ts("2026-11-05", m), temp=40 + m) for m in range(0, 30)]
    events = [{"ts": _ts("2026-11-05", 20), "type": "BATTERY_OVERHEAT_WARN"},
              {"ts": _ts("2026-11-06", 10), "type": "BATTERY_OVERHEAT_WARN"},
              {"ts": _ts("2026-11-06", 15), "type": "ADAS_DISENGAGE"}]
    f = oracle.Fleet(rows, events)
    assert f.event_ts("BATTERY_OVERHEAT_WARN", "2026-11-05", "2026-11-05") == [_ts("2026-11-05", 20)]
    assert len(f.event_ts("BATTERY_OVERHEAT_WARN", "2026-11-01", "2026-11-30")) == 2
    # mean of temps at minutes 10..19 (window [ts-10min, ts)): values 50..59 -> 54.5
    assert f.pre_event_mean("battery_temp_c", "BATTERY_OVERHEAT_WARN", "2026-11-05", 10) == 54.5


def test_compare_modes_and_explain_change_hand_checked():
    rows = []
    # period A (2026-11-01): one city trip of 2 minutes, range 100 and 120 -> trip mean 110
    rows += [_row(_ts("2026-11-01", 0), range_=None) if False else _row(_ts("2026-11-01", 0), rng=100.0),
             _row(_ts("2026-11-01", 1), rng=120.0)]
    # period B (2026-11-02): one highway trip, range 80 -> trip mean 80; highway speed 90
    rows += [_row(_ts("2026-11-02", 0), mode="highway", rng=80.0, speed=90.0)]
    f = oracle.Fleet(rows, [])
    modes = f.compare_modes("speed_kmh", "2026-11-01", "2026-11-02")
    assert modes["city"] == 20.0 and modes["highway"] == 90.0
    ch = f.explain_change("2026-11-01", "2026-11-02")
    # span 2 days, mid = 2026-11-02, so A = day 1 only, B = day 2 only
    assert ch["mean_a"] == 110.0 and ch["mean_b"] == 80.0 and ch["change"] == -30.0


def test_overheat_episode_needs_two_consecutive_minutes():
    temps = [30, 53, 30, 53, 54, 30]  # one single hot minute, then a two-minute run
    rows = [_row(_ts("2026-11-07", i), temp=t) for i, t in enumerate(temps)]
    f = oracle.Fleet(rows, [])
    assert f.overheat_episodes("2026-11-07", "2026-11-07") == ["2026-11-07"]


def test_oracle_matches_generator_ground_truth_on_real_csvs():
    data = os.path.join(HERE, "data")
    for rel in ("samples.csv", "events.csv", "ground_truth.json"):
        if not os.path.exists(os.path.join(data, rel)):
            raise _ut.SkipTest(f"data/{rel} absent (ground truth is held back until the raters finish)")
    gt = json.load(open(os.path.join(data, "ground_truth.json"), encoding="utf-8"))
    f = oracle.Fleet.load(data)
    assert f.overheat_episodes(gt["start"], gt["end"]) == [e["day"] for e in gt["overheat_episodes"]]
    assert len(f.event_ts("ADAS_DISENGAGE", gt["start"], gt["end"])) == len(gt["adas_disengagements"])
    assert len(f.days) == gt["days"]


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
