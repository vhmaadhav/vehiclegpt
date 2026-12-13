"""Build the held-out SQLite store in the product's schema (for run_on_pi.py only).

The product reads the store it is given. This script writes the held-out fleet into the
``synthetic`` slot of a separate database file, reusing the product's schema text and its
derived-analytics functions (trips, anomalies, rollups). It does not change product code.
The oracle never reads this file.

Usage: python3 bench/heldout_r2/build_store.py [--data bench/heldout_r2/data] [--out ...]
"""
from __future__ import annotations

import argparse
import calendar
import csv
import datetime as dt
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)

from demo import catalogue as cat  # noqa: E402  (product catalogue constants only)
from demo import store as pstore  # noqa: E402  (product schema, rollups and derived analytics)

SOURCE_ID = "synthetic-v1"  # the product's synthetic slot reads this source id


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def build(data_dir: str, out_path: str) -> dict:
    samples_path = os.path.join(data_dir, "samples.csv")
    events_path = os.path.join(data_dir, "events.csv")
    gt = json.load(open(os.path.join(data_dir, "ground_truth.json"), encoding="utf-8"))
    for suffix in ("", "-wal", "-shm"):
        if os.path.exists(out_path + suffix):
            os.remove(out_path + suffix)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    conn = pstore._sync_writer(out_path)
    try:
        conn.executescript(pstore.SCHEMA)
        with conn:
            with open(samples_path, encoding="utf-8") as fh:
                rows = [(int(r["ts"]), r["mode"], float(r["speed_kmh"]), float(r["soc_pct"]),
                         float(r["battery_temp_c"]), float(r["energy_kwh_100km"]), float(r["range_km"]))
                        for r in csv.DictReader(fh)]
            with open(events_path, encoding="utf-8") as fh:
                ev = [(int(r["ts"]), r["type"], r["detail"]) for r in csv.DictReader(fh)]
            start, end = gt["start"], gt["end"]
            logged_from = calendar_ts(start)
            logged_to = calendar_ts(end) + 86400
            digest = pstore._sha_text("\n".join(repr(r) for r in rows) + "\n" + "\n".join(repr(e) for e in ev))
            conn.execute(
                "INSERT INTO sources VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (SOURCE_ID, gt["vehicle_id"], "synthetic", "Held-out synthetic fleet R2 (seed %d)" % gt["seed"],
                 "Project-generated data; no third-party licence", "bench/heldout_r2/gen_telemetry.py seed=%d" % gt["seed"],
                 digest, "none (generated directly, no decoder)", 60, logged_from, logged_to, 1,
                 "Trips are generated per minute; logged period %s to %s." % (start, end)))
            conn.executemany(
                "INSERT INTO samples (source_id, ts, mode, speed_kmh, soc_pct, battery_temp_c, "
                "energy_kwh_100km, range_km, compressor_power_w) VALUES (?,?,?,?,?,?,?,?,NULL)",
                [(SOURCE_ID, *r) for r in rows])
            conn.executemany("INSERT INTO events (ts, type, source_id, detail) VALUES (?,?,?,?)",
                             [(t, typ, SOURCE_ID, d) for (t, typ, d) in ev])
            conn.executemany("INSERT INTO signals VALUES (?,?,?,?,?)", pstore._signal_rows())
            conn.executemany("INSERT INTO event_types VALUES (?,?,?)", pstore._event_rows())
            for s in cat.SIGNALS:
                missing = s.signal_id == "compressor_power_w"
                conn.execute("INSERT INTO signal_availability VALUES (?,?,?,?)",
                             (s.signal_id, SOURCE_ID, 0 if missing else 1,
                              "no compressor channel in this fleet" if missing else "generated per trip minute"))
            for e in cat.EVENTS:
                avail = e.event_id in ("ADAS_DISENGAGE", "BATTERY_OVERHEAT_WARN")
                conn.execute("INSERT INTO event_availability VALUES (?,?,?,?)",
                             (e.event_id, SOURCE_ID, 1 if avail else 0,
                              "recorded in this fleet" if avail else "the fleet records no cruise events"))
            pstore._populate_derived_analytics(conn, SOURCE_ID, pre_event_window_s=1800)
            rollups = pstore._build_rollups(conn)
    finally:
        conn.close()
    return {"db": out_path, "db_sha256": _sha(out_path), "samples": len(rows), "events": len(ev),
            "rollup_rows": rollups, "source_id": SOURCE_ID, "logged_from": logged_from,
            "logged_to": logged_to}


def calendar_ts(day: str) -> int:
    d = dt.date.fromisoformat(day)
    return calendar.timegm((d.year, d.month, d.day, 0, 0, 0))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--out", default=os.path.join(HERE, "data", "private", "heldout_store.sqlite"))
    args = ap.parse_args(argv)
    info = build(args.data, args.out)
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
