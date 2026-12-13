"""Fresh held-out telemetry for the R2 product benchmark (stdlib only).

Independent of the product: this file does NOT import demo/ or bench/.

Fleet: one synthetic vehicle, seed 7301, 42 days from 2026-11-01 to 2026-12-12 (UTC),
i.e. six full weeks. Per-minute samples exist only during trips (as in the product store).
Injected, known ground truth (written to ground_truth.json, never used by the oracle):
  * battery overheat episodes (pack temp >= 55 C for >= 10 min) on three highway trips;
  * ADAS driver disengagements, 0-2 per highway trip;
  * a gradual range and energy degradation starting 2026-11-21 (about 19 % by the end).

Usage: python3 bench/heldout_r2/gen_telemetry.py [--out bench/heldout_r2/data]
Writes samples.csv, events.csv and ground_truth.json.
"""
from __future__ import annotations

import argparse
import calendar
import csv
import datetime as dt
import json
import os
import random

SEED = 7301
VEHICLE_ID = "HO-R2-FLEET-07"
START = dt.date(2026, 11, 1)
NUM_DAYS = 42  # 2026-11-01 .. 2026-12-12 inclusive
OVERHEAT_DAY_INDEX = (8, 21, 33)  # 2026-11-09, 2026-11-22, 2026-12-04
DEG_START_DAY = 20  # 2026-11-21
DEG_PER_DAY = 0.009
USABLE_KWH = 58.0


def _ts(day: dt.date, minute_of_day: int) -> int:
    return calendar.timegm((day.year, day.month, day.day, 0, 0, 0)) + minute_of_day * 60


def _trip_plan(day_index: int, day: dt.date, rng: random.Random) -> list[dict]:
    wd = day.weekday()
    trips = []
    if wd < 5:
        trips.append({"mode": "city", "start": 7 * 60 + 40, "minutes": 30})
        trips.append({"mode": "city", "start": 17 * 60 + 30, "minutes": 35})
        if rng.random() < 0.5:
            trips.append({"mode": "city", "start": 12 * 60 + 15, "minutes": 20})
        if rng.random() < 0.3 or day_index in OVERHEAT_DAY_INDEX:
            trips.append({"mode": "highway", "start": 13 * 60, "minutes": 60})
    else:
        trips.append({"mode": "city", "start": 9 * 60 + 30, "minutes": 25})
        trips.append({"mode": "highway", "start": 10 * 60, "minutes": rng.randint(70, 95)})
    trips.sort(key=lambda t: t["start"])
    return trips


def generate(out_dir: str) -> dict:
    rng = random.Random(SEED)
    samples: list[dict] = []
    events: list[dict] = []
    gt_trips: list[dict] = []
    gt_overheat: list[dict] = []
    gt_disengage: list[dict] = []

    for di in range(NUM_DAYS):
        day = START + dt.timedelta(days=di)
        deg = DEG_PER_DAY * max(0, di - DEG_START_DAY)
        soc = 92.0 + rng.uniform(-2.0, 2.0)  # overnight charge
        for ti, trip in enumerate(_trip_plan(di, day, rng)):
            t0 = _ts(day, trip["start"])
            n = trip["minutes"]
            hw = trip["mode"] == "highway"
            overheat_here = hw and di in OVERHEAT_DAY_INDEX
            temp_track = 28.0 + rng.uniform(-1.0, 1.0)
            trip_rows = []
            for m in range(n):
                if hw:
                    speed = min(118.0, max(70.0, rng.gauss(96.0, 7.0)))
                    energy = (19.0 + rng.gauss(0.0, 0.6)) * (1.0 + deg)
                else:
                    speed = min(55.0, max(3.0, rng.gauss(28.0, 9.0)))
                    energy = (15.0 + rng.gauss(0.0, 0.5)) * (1.0 + deg)
                kwh = energy / 100.0 * (speed / 60.0)
                soc -= kwh / USABLE_KWH * 100.0
                temp_target = 26.0 + 0.06 * speed
                if overheat_here and 15 <= m < 27:
                    temp_target = 57.0 + 0.5 * (m % 3)
                temp_track += 0.35 * (temp_target - temp_track) + rng.gauss(0.0, 0.2)
                temp_c = round(temp_track, 2)
                range_km = round((max(soc, 0.5) / 100.0) * USABLE_KWH / (energy / 100.0), 2)
                row = {"ts": t0 + 60 * m, "mode": trip["mode"], "speed_kmh": round(speed, 2),
                       "soc_pct": round(soc, 3), "battery_temp_c": temp_c,
                       "energy_kwh_100km": round(energy, 3), "range_km": range_km}
                trip_rows.append(row)
            samples.extend(trip_rows)
            if overheat_here:
                first = next(r["ts"] for r in trip_rows if r["battery_temp_c"] >= 55.0)
                events.append({"ts": first, "type": "BATTERY_OVERHEAT_WARN",
                               "detail": "pack temperature crossed 55 C"})
                gt_overheat.append({"day": day.isoformat(), "first_ts": first})
            if hw:
                k = rng.randint(0, 2)
                for _ in range(k):
                    m = rng.randrange(n)
                    ts = t0 + 60 * m
                    events.append({"ts": ts, "type": "ADAS_DISENGAGE",
                                   "detail": "driver took over from ADAS"})
                    gt_disengage.append({"day": day.isoformat(), "ts": ts})
            gt_trips.append({"day": day.isoformat(), "mode": trip["mode"], "start_ts": t0,
                             "minutes": n})
    events.sort(key=lambda e: e["ts"])
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "samples.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["ts", "mode", "speed_kmh", "soc_pct", "battery_temp_c",
                                           "energy_kwh_100km", "range_km"])
        w.writeheader()
        w.writerows(samples)
    with open(os.path.join(out_dir, "events.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["ts", "type", "detail"])
        w.writeheader()
        w.writerows(events)
    gt = {"seed": SEED, "vehicle_id": VEHICLE_ID, "start": START.isoformat(),
          "days": NUM_DAYS, "end": (START + dt.timedelta(days=NUM_DAYS - 1)).isoformat(),
          "overheat_episodes": gt_overheat, "adas_disengagements": gt_disengage,
          "degradation": {"start_day": (START + dt.timedelta(days=DEG_START_DAY)).isoformat(),
                          "per_day": DEG_PER_DAY},
          "trips": gt_trips, "sample_rows": len(samples), "event_rows": len(events)}
    with open(os.path.join(out_dir, "ground_truth.json"), "w", encoding="utf-8") as fh:
        json.dump(gt, fh, indent=1)
    return gt


def main(argv=None) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(here, "data"))
    args = ap.parse_args(argv)
    gt = generate(args.out)
    print(json.dumps({k: gt[k] for k in ("sample_rows", "event_rows", "start", "end")}))
    print("overheat", len(gt["overheat_episodes"]), "disengage", len(gt["adas_disengagements"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
