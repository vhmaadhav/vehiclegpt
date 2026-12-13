"""Deterministic query pools for the R2 latency harness (6 common categories, 30 each).

Pools are deterministic paraphrases built from fixed templates (no held-out or gold questions). Every candidate is kept only when the
product's intent router (demo.pipeline.Pipeline._route_family) sends it to the family the
category expects, so each category measures the path it names.

Category -> tool family (router output):
  lookup      signal_daily_mean        (single-value or day average)
  event_list  find_events              (count or list of ADAS / overheat events)
  trend       largest_daily_drop, list_anomalies
  compare     compare_modes
  why         explain_change
  pre_event   pre_event_replay, signal_before_event

Writes bench/latency_r2/queries/latency_queries.jsonl. Re-running with the same seed gives
identical output. Pure stdlib plus the demo router; no model, no database.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "bench"))

from demo.pipeline import Pipeline  # noqa: E402

SEED = 20261204
PER_CATEGORY = 30
REFERENCE_TIME = "2026-12-13T09:00:00Z"
FREEFORM_CANDIDATES: list[str] = []
EXPECT = {
    "lookup": {"signal_daily_mean"},
    "event_list": {"find_events"},
    "trend": {"largest_daily_drop", "list_anomalies"},
    "compare": {"compare_modes"},
    "why": {"explain_change"},
    "pre_event": {"pre_event_replay", "signal_before_event"},
}
SIGNALS = ["battery temperature", "battery state of charge", "vehicle speed", "energy consumption",
           "estimated range"]  # signals the held-out store records (compressor power is not recorded there)
EVENT_PHRASES = ["battery overheating warnings", "ADAS driver takeovers", "ADAS disengagements"]
MODES = [("city", "highway"), ("normal", "eco"), ("city", "highway")]


def _days(rng: random.Random, n: int):
    first, last = dt.date(2026, 11, 1), dt.date(2026, 12, 12)
    out = []
    for _ in range(n):
        a = first + dt.timedelta(days=rng.randrange((last - first).days - 6))
        b = a + dt.timedelta(days=rng.randrange(2, 7))
        out.append((a.isoformat(), b.isoformat()))
    return out


def _templates(cat: str, rng: random.Random, n: int) -> list[str]:
    ds = _days(rng, n)
    out = []
    for i, (a, b) in enumerate(ds):
        sig = SIGNALS[i % len(SIGNALS)]
        ev = EVENT_PHRASES[i % len(EVENT_PHRASES)]
        if cat == "lookup":
            out.append(rng.choice([f"What was the average {sig} on {a}?", f"Average {sig} for the day {a}, please.",
                                   f"Daily mean {sig} on {a}?", f"What was the mean {sig} on {a}?"]))
        elif cat == "event_list":
            out.append(rng.choice([f"How many {ev} were recorded between {a} and {b}?",
                                   f"List the {ev} from {a} through {b}.",
                                   f"Count the {ev} logged between {a} and {b}.",
                                   f"Tell me the number of {ev} from {a} to {b}."]))
        elif cat == "trend":
            out.append(rng.choice([f"Where was the biggest one-day drop in {sig} from {a} to {b}?",
                                   f"On what date did {sig} fall the most from one day to the next between {a} and {b}?",
                                   f"Were there any thermal anomalies from {a} through {b}? List the days.",
                                   f"Which day had the largest day-over-day decrease in {sig} between {a} and {b}?"]))
        elif cat == "compare":
            ma, mb = MODES[i % len(MODES)]
            out.append(rng.choice([f"How does {ma} vehicle speed differ from {mb} vehicle speed between {a} and {b}?",
                                   f"How does {ma} {sig} differ from {mb} {sig} between {a} and {b}?",
                                   f"Compare {ma} and {mb} {sig} from {a} to {b}."]))
        elif cat == "why":
            out.append(rng.choice([f"Explain how the {sig} changed between {a} and {b}.",
                                   f"Explain the {sig} change between {a} and {b}.",
                                   f"Explain why the {sig} changed between {a} and {b}."]))
        elif cat == "pre_event":
            ph, day = FEASIBLE[i % len(FEASIBLE)]
            out.append(rng.choice([f"What was the {sig} 15 minutes before the {ph} on {day}?",
                                   f"What was the {sig} 10 minutes before the {ph} on {day}?",
                                   f"Show the replay window before the {ph} on {day}."]))
    return out


def feasible_events(db_path: str) -> list[tuple[str, str]]:
    """(event phrase, UTC day) for events that have samples in the 15 minutes before them.

    Read from the latency store (events and samples tables). Only timestamps are used, never question text.
    """
    import sqlite3
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    out = []
    try:
        for typ, ts in con.execute("SELECT type, ts FROM events ORDER BY ts"):
            n = con.execute("SELECT COUNT(*) FROM samples WHERE ts >= ? AND ts < ?", (ts - 900, ts)).fetchone()[0]
            if n:
                day = dt.datetime.fromtimestamp(ts, dt.timezone.utc).date().isoformat()
                phrase = ("battery overheating warnings" if typ == "BATTERY_OVERHEAT_WARN"
                          else "ADAS driver takeovers")
                out.append((phrase, day))
    finally:
        con.close()
    return out


FREEFORM_TEMPLATES = [
    "Did the car use more energy per kilometre in late November than in early November?",
    "How hot did the pack get between {a} and {b} compared with the week before?",
    "Were there moments between {a} and {b} when the driver had to take back control from the assist system?",
    "Which was worse between {a} and {b}: the pack running warm or the car losing its charge?",
    "Summarise how the car behaved on {a} versus {b}.",
    "Was the battery doing anything unusual around {a}?",
    "Did highway driving cost more energy than city driving between {a} and {b}?",
    "Roughly how far could the car go on a full charge on {a}?",
    "On which day between {a} and {b} did the charge drop the most overnight?",
    "Give me a feel for how the drive went between {a} and {b}, including any warnings.",
    "How did speed and charge move together between {a} and {b}?",
    "Compare the efficiency of the car on {a} and on {b}.",
    "Did anything about the pack change between {a} and {b}?",
    "Was the car more economical in the second half of November or in December so far?",
    "Between {a} and {b}, was the car's behaviour on the motorway different from around town?",
    "Tell me whether the battery ran hotter on {a} than on {b}.",
    "Did the assist system disengage more often on busy days than quiet ones between {a} and {b}?",
    "How much of the range did the car keep between {a} and {b}?",
    "Which day between {a} and {b} looked most like a fault day for the pack?",
    "Was there any sign of the battery overheating between {a} and {b}?",
    "Did the car lose charge faster when driven fast between {a} and {b}?",
    "What changed for the worse on the pack between {a} and {b}?",
    "How did the car do on energy use between {a} and {b}, roughly speaking?",
    "Anything notable about the driver taking over from the assist features between {a} and {b}?",
    "Looking at {a} to {b}, did the battery get warmer over time?",
]


def freeform_candidates(rng: random.Random, n: int) -> list[str]:
    ds = _days(rng, n)
    out = []
    for i, (a, b) in enumerate(ds):
        t = FREEFORM_TEMPLATES[i % len(FREEFORM_TEMPLATES)]
        out.append(t.format(a=a, b=b))
    return out


def _route(pipe: Pipeline, q: str) -> str:
    return pipe._route_family(q)[0]


FEASIBLE: list[tuple[str, str]] = []


def build(db_path: str) -> list[dict]:
    FEASIBLE[:] = sorted(set(feasible_events(db_path)))
    rng0 = random.Random(f"{SEED}:freeform-candidates")
    FREEFORM_CANDIDATES[:] = freeform_candidates(rng0, 80)
    pipe = Pipeline("/nonexistent.sqlite")
    rows = []
    for cat in EXPECT:
        rng = random.Random(f"{SEED}:{cat}")
        pool = []
        seen = set()
        # Held-out questions are never used here (R2-H is evaluated once, not tuned on). The pool is
        # template paraphrases only, each validated by the router.
        for q in _templates(cat, rng, 200):
            if q in seen or len(pool) >= 400:
                continue
            if _route(pipe, q) in EXPECT[cat]:
                seen.add(q)
                pool.append({"source": "template", "id": None, "question": q})
        rng.shuffle(pool)
        chosen = pool[:PER_CATEGORY]
        assert len(chosen) == PER_CATEGORY, (cat, len(chosen))
        for j, item in enumerate(chosen):
            rows.append({"category": cat, "qid": f"{cat}-{j:02d}", "source": item["source"],
                         "source_id": item["id"], "question": item["question"],
                         "reference_time": REFERENCE_TIME, "expected_family": _route(pipe, item["question"])})
    return rows


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True, help="latency store (held-out store for R2)")
    ap.add_argument("--freeform-candidates-out", default=None)
    args = ap.parse_args()
    rows = build(args.db)
    if args.freeform_candidates_out:
        with open(args.freeform_candidates_out, "w", encoding="utf-8") as fh:
            for i, q in enumerate(FREEFORM_CANDIDATES):
                fh.write(json.dumps({"category": "freeform", "qid": f"freeform-cand-{i:03d}", "source": "template",
                                     "source_id": None, "question": q, "reference_time": REFERENCE_TIME,
                                     "expected_family": "model"}, ensure_ascii=False) + "\n")
    out = os.path.join(HERE, "queries", "latency_queries.jsonl")
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print(out, len(rows), dict(Counter(r["category"] for r in rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
