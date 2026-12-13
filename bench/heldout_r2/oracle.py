"""Independent answer oracle for the held-out R2 set (stdlib only).

INDEPENDENCE: this module reads only the raw CSVs written by gen_telemetry.py
(samples.csv, events.csv). It does not import demo/, bench/, cansec/, cel/ or
cyber_physical/, and does not use the product's SQL, rollups, trip segmentation,
anomaly detector, router or verifier. Every definition below is the benchmark's own:

  day            UTC calendar day of the sample timestamp
  daily mean     plain mean of the minute samples in that UTC day (one sample per minute)
  largest drop   over consecutive days that have data: drop = mean(prev day) - mean(day);
                 the reported day is the later day of the largest drop; ties -> earliest
  event count    events of that type whose UTC day lies in [start, end] inclusive
  pre-event mean mean of the signal over the N minutes before the first such event of the day
                 (window [event_ts - N*60, event_ts))
  compare modes  mean of the signal over samples of each mode in [start, end] inclusive
  trip           a run of consecutive minute samples (gap of exactly 60 s); a trip is
                 assigned to the period containing its start day
  explain change split the window at mid = start + floor(span_days/2): period A = [start, mid),
                 period B = [mid, end]; value = mean of per-trip mean of the signal (range_km or
                 energy_kwh_100km) in each period; change = B - A (negative means the signal fell)
  overheat episode a run of at least 2 consecutive minute samples with battery_temp_c >= 52;
                 counted on the UTC day of its first sample

Run as a script to print a short self-check on the real CSVs.
"""
from __future__ import annotations

import csv
import datetime as dt
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(HERE, "data")
SIGNALS = ("speed_kmh", "soc_pct", "battery_temp_c", "energy_kwh_100km", "range_km")
MINUTE = 60


def _day(ts: int) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).date().isoformat()


def _hm(ts: int) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%d %H:%M")


class Fleet:
    def __init__(self, samples: list[dict], events: list[dict]):
        self.samples = sorted(samples, key=lambda r: r["ts"])
        self.events = sorted(events, key=lambda e: e["ts"])
        self.by_day: dict[str, list[dict]] = defaultdict(list)
        for r in self.samples:
            self.by_day[_day(r["ts"])].append(r)
        self.days = sorted(self.by_day)

    @classmethod
    def load(cls, data_dir: str = DEFAULT_DATA) -> "Fleet":
        with open(os.path.join(data_dir, "samples.csv"), encoding="utf-8") as fh:
            samples = []
            for r in csv.DictReader(fh):
                row = {"ts": int(r["ts"]), "mode": r["mode"]}
                for s in SIGNALS:
                    row[s] = float(r[s])
                samples.append(row)
        with open(os.path.join(data_dir, "events.csv"), encoding="utf-8") as fh:
            events = [{"ts": int(r["ts"]), "type": r["type"]} for r in csv.DictReader(fh)]
        return cls(samples, events)

    # --- daily -----------------------------------------------------------------
    def daily_mean(self, signal: str, day: str):
        vals = [r[signal] for r in self.by_day.get(day, [])]
        if not vals:
            return None
        return sum(vals) / len(vals)

    def daily_series(self, signal: str, start: str, end: str) -> list[tuple[str, float]]:
        out = []
        for d in self.days:
            if start <= d <= end:
                m = self.daily_mean(signal, d)
                if m is not None:
                    out.append((d, m))
        return out

    def largest_drop(self, signal: str, start: str, end: str):
        series = self.daily_series(signal, start, end)
        best = None
        for (_, v0), (d1, v1) in zip(series, series[1:]):
            drop = v0 - v1
            if best is None or drop > best[1] + 1e-12:
                best = (d1, drop)
        return best  # (day, drop) or None

    # --- events ----------------------------------------------------------------
    def event_ts(self, etype: str, start: str, end: str) -> list[int]:
        return [e["ts"] for e in self.events
                if e["type"] == etype and start <= _day(e["ts"]) <= end]

    def pre_event_mean(self, signal: str, etype: str, day: str, minutes: int):
        ts_list = [e["ts"] for e in self.events if e["type"] == etype and _day(e["ts"]) == day]
        if not ts_list:
            return None
        ev = min(ts_list)
        vals = [r[signal] for r in self.samples if ev - minutes * MINUTE <= r["ts"] < ev]
        if not vals:
            return None
        return sum(vals) / len(vals)

    # --- modes -----------------------------------------------------------------
    def compare_modes(self, signal: str, start: str, end: str) -> dict:
        acc: dict[str, list[float]] = defaultdict(list)
        for r in self.samples:
            if start <= _day(r["ts"]) <= end:
                acc[r["mode"]].append(r[signal])
        return {m: sum(v) / len(v) for m, v in acc.items() if v}

    # --- trips and range change -------------------------------------------------
    def trips(self, signal: str = "range_km") -> list[dict]:
        out, cur = [], []
        for r in self.samples:
            if cur and r["ts"] - cur[-1]["ts"] != MINUTE:
                out.append(cur)
                cur = []
            cur.append(r)
        if cur:
            out.append(cur)
        return [{"start_ts": t[0]["ts"], "day": _day(t[0]["ts"]),
                 "mean": sum(x[signal] for x in t) / len(t)} for t in out]

    def explain_change(self, start: str, end: str, signal: str = "range_km") -> dict:
        a = dt.date.fromisoformat(start)
        b = dt.date.fromisoformat(end)
        span = (b - a).days + 1
        mid = (a + dt.timedelta(days=span // 2)).isoformat()
        tr = [t for t in self.trips(signal) if start <= t["day"] <= end]
        A = [t["mean"] for t in tr if t["day"] < mid]
        B = [t["mean"] for t in tr if t["day"] >= mid]
        if not A or not B:
            return {"mid": mid, "n_a": len(A), "n_b": len(B), "mean_a": None, "mean_b": None,
                    "change": None}
        ma, mb = sum(A) / len(A), sum(B) / len(B)
        return {"mid": mid, "n_a": len(A), "n_b": len(B), "mean_a": ma, "mean_b": mb,
                "change": mb - ma}

    # --- thermal episodes -------------------------------------------------------
    def overheat_episodes(self, start: str, end: str, thresh: float = 52.0) -> list[str]:
        """Return the UTC day of each episode (>= 2 consecutive samples at or above thresh)."""
        days: list[str] = []
        run: list[dict] = []
        prev_ts = None
        for r in self.samples + [None]:
            hot = r is not None and r["battery_temp_c"] >= thresh
            contiguous = r is not None and prev_ts is not None and r["ts"] - prev_ts == MINUTE
            if hot and run and contiguous:
                run.append(r)
            else:
                if len(run) >= 2 and start <= _day(run[0]["ts"]) <= end:
                    days.append(_day(run[0]["ts"]))
                run = [r] if hot else []
            if r is not None:
                prev_ts = r["ts"]
        return days


def self_check(data_dir: str = DEFAULT_DATA) -> dict:
    f = Fleet.load(data_dir)
    return {"days": len(f.days), "first": f.days[0], "last": f.days[-1],
            "events": len(f.events), "samples": len(f.samples)}


if __name__ == "__main__":
    print(self_check())
