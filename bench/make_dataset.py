"""Generate the synthetic vehicle store and the labelled query set.

Usage: python3 bench/make_dataset.py --out data --seed 42 --queries 200

Writes:
  data/vehicle.sqlite   - samples (per-minute, trip minutes only) and events
  data/queries.jsonl    - question, gold tool call, gold result (computed by vehicle_tools)

The synthetic fleet has deliberate structure so that questions have non-trivial answers:
  * a battery-degradation trend after day 7 (range falls, energy rises)
  * ADAS disengagements on highway trips
  * battery overheating injected on three days (temperature > 55 C)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vehicle_tools import (  # noqa: E402
    EVENT_TYPES,
    MODES,
    NUM_DAYS,
    SIGNALS,
    START,
    ToolError,
    day_str,
    run_tool,
)

OVERHEAT_DAYS = [4, 12, 18]
FALLBACK_TEST_SIGNAL = {
    "soc_pct": "battery level",
    "battery_temp_c": "pack temperature",
    "energy_kwh_100km": "energy usage per 100 km",
    "range_km": "estimated range",
    "speed_kmh": "speed",
}
TEST_EVENT_PHRASE = {
    "ADAS_DISENGAGE": "driver takeovers from ADAS",
    "BATTERY_OVERHEAT_WARN": "overheating alert",
}

# Question templates. {sig}/{ev} hold natural phrasings, {s}/{e}/{day} are ISO dates.
TEMPLATES = {
    "signal_daily_mean": [
        "What was the daily average {sig} between {s} and {e}?",
        "Show me the {sig} trend from {s} to {e}, day by day.",
        "Give me the day-wise {sig} from {s} through {e}.",
    ],
    "largest_daily_drop": [
        "When did {sig} show the largest drop between {s} and {e}?",
        "Which day between {s} and {e} had the biggest {sig} decline?",
    ],
    "find_events": [
        "Show all {ev} events between {s} and {e}.",
        "List every {ev} that happened from {s} to {e}.",
    ],
    "signal_before_event": [
        "What was the average {sig} in the {mins} minutes before the first {ev} on {day}?",
        "Give the mean {sig} for the {mins} minutes leading up to the first {ev} on {day}.",
    ],
    "compare_modes": [
        "Compare {sig} between city and highway driving from {s} to {e}.",
        "How does {sig} differ for city versus highway trips between {s} and {e}?",
    ],
}


def build_database(path: str, rng: random.Random) -> None:
    if os.path.exists(path):
        os.remove(path)
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE samples (
            ts INTEGER, day INTEGER, mode TEXT,
            speed_kmh REAL, soc_pct REAL, battery_temp_c REAL,
            energy_kwh_100km REAL, range_km REAL
        );
        CREATE INDEX samples_ts ON samples(ts);
        CREATE INDEX samples_day ON samples(day);
        CREATE TABLE events (ts INTEGER, day INTEGER, type TEXT, detail TEXT);
        CREATE INDEX events_type_day ON events(type, day);
        """
    )
    samples, events = [], []
    for day in range(NUM_DAYS):
        base_min = day * 1440
        degr = max(0, day - 7)
        energy_factor = 1 + 0.004 * degr
        capacity = 60.0 * (1 - 0.006 * degr)
        soc = 92 + rng.uniform(-2, 2)
        trips = [("city", 7 * 60 + 30, 40), ("city", 18 * 60, 40)]
        if day % 2 == 1:
            trips.append(("highway", 12 * 60, 60))
        overheat_trip = OVERHEAT_DAYS.index(day) if day in OVERHEAT_DAYS else None
        for trip_i, (mode, start, length) in enumerate(trips):
            temp = 30.0 + rng.uniform(-1, 1)
            # Overheat days are even, so the injected trip is always the evening city commute.
            overheat_here = overheat_trip is not None and trip_i == len(trips) - 1
            for m in range(length):
                ts = base_min + start + m
                if mode == "city":
                    speed = max(0.0, rng.gauss(28, 6))
                    base_e = 14.0
                else:
                    speed = max(0.0, rng.gauss(95, 8))
                    base_e = 19.0
                energy = base_e * energy_factor * rng.uniform(0.97, 1.03)
                km = speed / 60.0
                soc = max(8.0, soc - (km * energy / 100.0) / capacity * 100.0)
                range_km = soc / 100.0 * capacity / (energy / 100.0)
                temp += (speed / 95.0) * 0.05 + rng.uniform(-0.05, 0.05)
                temp = max(25.0, min(temp, 52.0))
                if overheat_here and 25 <= m <= 35:
                    temp = 56.0 + (m - 25) * 0.3 + rng.uniform(0, 0.5)
                    if m == 25:
                        events.append((ts, day, "BATTERY_OVERHEAT_WARN", "pack > 55C"))
                samples.append(
                    (ts, day, mode, round(speed, 2), round(soc, 3), round(temp, 3),
                     round(energy, 3), round(range_km, 2))
                )
                if mode == "highway" and rng.random() < 0.012:
                    events.append((ts, day, "ADAS_DISENGAGE", "driver takeover"))
    conn.executemany("INSERT INTO samples VALUES (?,?,?,?,?,?,?,?)", samples)
    conn.executemany("INSERT INTO events VALUES (?,?,?,?)", events)
    conn.commit()
    conn.close()


def _random_window(rng: random.Random, min_len: int, max_len: int):
    a = rng.randint(0, NUM_DAYS - 2)
    b = min(NUM_DAYS - 1, a + rng.randint(min_len, max_len))
    return day_str(a), day_str(b)


def build_queries(conn: sqlite3.Connection, n: int, rng: random.Random) -> list[dict]:
    families = list(TEMPLATES.keys())
    per_family = n // len(families)
    queries = []
    event_days = {
        ev: [r[0] for r in conn.execute(
            "SELECT DISTINCT day FROM events WHERE type = ? ORDER BY day", (ev,))]
        for ev in EVENT_TYPES
    }
    for family in families:
        made = 0
        attempts = 0
        while made < per_family and attempts < 10_000:
            attempts += 1
            template = rng.choice(TEMPLATES[family])
            sig = rng.choice(SIGNALS)
            if family == "compare_modes" and sig == "speed_kmh":
                sig = "energy_kwh_100km"
            ev = rng.choice(EVENT_TYPES)
            s, e = _random_window(rng, 2, 8)
            # ~30% of questions use canonical names (speed_kmh, ADAS_DISENGAGE); the rest use
            # held-out natural phrasings the rules were not written for.
            canonical = rng.random() < 0.3
            gold, fmt = {}, {"sig": sig if canonical else FALLBACK_TEST_SIGNAL[sig],
                             "ev": ev if canonical else TEST_EVENT_PHRASE[ev],
                             "s": s, "e": e}
            if family in ("signal_daily_mean", "largest_daily_drop", "compare_modes"):
                gold = {"signal": sig, "start_day": s, "end_day": e}
            elif family == "find_events":
                gold = {"event_type": ev, "start_day": s, "end_day": e}
            elif family == "signal_before_event":
                if not event_days[ev]:
                    continue
                d = rng.choice(event_days[ev])
                mins = rng.choice([10, 15, 20, 30])
                fmt.update({"day": day_str(d), "mins": mins})
                gold = {"event_type": ev, "day": day_str(d), "minutes_before": mins,
                        "signal": sig}
            question = template.format(**fmt)
            try:
                result = run_tool(conn, family, gold)
            except ToolError:
                continue
            if family == "signal_before_event" and result is None:
                continue
            queries.append({
                "id": f"{family}-{made:03d}",
                "family": family,
                "question": question,
                "gold": {"tool": family, "arguments": gold},
                "gold_result": result,
            })
            made += 1
        if made < per_family:
            raise SystemExit(f"could not build {per_family} queries for {family}")
    rng.shuffle(queries)
    return queries


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--queries", type=int, default=200)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    db_path = os.path.join(args.out, "vehicle.sqlite")
    build_database(db_path, rng)
    conn = sqlite3.connect(db_path)
    queries = build_queries(conn, args.queries, rng)
    conn.close()
    qpath = os.path.join(args.out, "queries.jsonl")
    with open(qpath, "w", encoding="utf-8") as fh:
        for q in queries:
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(json.dumps({"db": db_path, "queries": qpath, "n": len(queries),
                      "generated_at": dt.datetime.now().isoformat(timespec="seconds")}))


if __name__ == "__main__":
    main()
