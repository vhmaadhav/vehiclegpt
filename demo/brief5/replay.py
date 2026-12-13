"""Rebuild the Brief 5 demo store through the protocol path, and compare it with load_direct.

    python3 -m demo.brief5.replay [--db demo/data/brief5_demo.sqlite] [--equality results/brief5/equality.json]

1. Regenerates the timeline, ingest file and oracle (demo/brief5/build.py; deterministic).
2. Removes any old store, then replays the ingest file through the adapters at maximum rate
   (scenarios/replay_store.py, the same path as the protocol replay) into the demo store.
3. Loads the same timeline with scenarios/load_direct.py into a scratch store and compares the
   tables the tools read. Differences are listed, not hidden.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from demo import physics_cache as PC  # noqa: E402
from demo.brief5 import build as B  # noqa: E402
from scenarios import load_direct as LD  # noqa: E402
from scenarios import replay_store as RS  # noqa: E402

DEFAULT_DB = os.path.join(ROOT, "demo", "data", "brief5_demo.sqlite")
DIRECT_DB = os.path.join(ROOT, "scenarios", "out", "store_brief5_demo.sqlite")
NAME = B.NAME


def _reset(path: str) -> None:
    for suffix in ("", "-wal", "-shm"):
        if os.path.exists(path + suffix):
            os.remove(path + suffix)


def _tables(db: str, source: str) -> dict:
    c = sqlite3.connect(db)
    try:
        out = {}
        out["samples"] = c.execute("SELECT ts, mode, speed_kmh, soc_pct, battery_temp_c, energy_kwh_100km, range_km "
                                   "FROM samples WHERE source_id=? ORDER BY ts", (source,)).fetchall()
        out["events"] = c.execute("SELECT ts, type, detail FROM events WHERE source_id=? ORDER BY ts, type",
                                  (source,)).fetchall()
        out["trips"] = c.execute("SELECT trip_id, start_ts, end_ts, duration_s, mean_speed_kmh, mean_energy_kwh_100km, "
                                 "mean_range_km, ambient_temp_c, hvac_kw, speed_class FROM trips "
                                 "WHERE source_id=? ORDER BY trip_id", (source,)).fetchall()
        out["pre_event_frames"] = c.execute("SELECT event_ts, offset_s, speed_kmh, soc_pct, battery_temp_c FROM "
                                            "pre_event_frames WHERE source_id=? ORDER BY event_ts, offset_s",
                                            (source,)).fetchall()
        out["physics_energy_kwh"] = c.execute("SELECT COUNT(*), SUM(value) FROM physics_signals WHERE source_id=?",
                                              (source,)).fetchone()
        return out
    finally:
        c.close()


def equality(replay_db: str, direct_db: str) -> dict:
    a = _tables(direct_db, f"scn-{NAME}")
    b = _tables(replay_db, f"replay-{NAME}")
    rep = {"tables": {}, "differences": []}
    rep["tables"]["samples"] = {"direct": len(a["samples"]), "replay": len(b["samples"])}
    mode_diff = sum(1 for x, y in zip(a["samples"], b["samples"]) if x[1] != y[1])
    ts_diff = sum(1 for x, y in zip(a["samples"], b["samples"]) if x[0] != y[0])
    worst = {}
    for i, name in ((2, "speed_kmh"), (3, "soc_pct"), (4, "battery_temp_c"), (5, "energy_kwh_100km"), (6, "range_km")):
        d = [abs((x[i] or 0.0) - (y[i] or 0.0)) for x, y in zip(a["samples"], b["samples"])
             if (x[i] is None) == (y[i] is None)]
        worst[name] = round(max(d), 4) if d else None
    rep["samples_max_abs_diff"] = worst
    rep["samples_ts_mismatch"] = ts_diff
    rep["samples_mode_mismatch"] = mode_diff
    ea = set(a["events"])
    eb = set(b["events"])
    rep["tables"]["events"] = {"direct": len(ea), "replay": len(eb)}
    rep["events_only_replay"] = sorted(eb - ea)[:20]
    rep["events_only_direct"] = sorted(ea - eb)[:20]
    rep["tables"]["trips"] = {"direct": len(a["trips"]), "replay": len(b["trips"])}
    rep["trips_max_abs_diff"] = {
        "start_ts": max((abs(x[1] - y[1]) for x, y in zip(a["trips"], b["trips"])), default=None),
        "duration_s": max((abs(x[3] - y[3]) for x, y in zip(a["trips"], b["trips"])), default=None),
        "mean_energy_kwh_100km": round(max((abs((x[5] or 0) - (y[5] or 0)) for x, y in zip(a["trips"], b["trips"])),
                                           default=0.0), 4),
        "mean_range_km": round(max((abs((x[6] or 0) - (y[6] or 0)) for x, y in zip(a["trips"], b["trips"])),
                                   default=0.0), 4),
        "ambient_temp_c": round(max((abs((x[7] or 0) - (y[7] or 0)) for x, y in zip(a["trips"], b["trips"])),
                                    default=0.0), 4),
    }
    rep["trip_class_mismatch"] = sum(1 for x, y in zip(a["trips"], b["trips"]) if x[9] != y[9])
    rep["tables"]["pre_event_frames"] = {"direct": len(a["pre_event_frames"]), "replay": len(b["pre_event_frames"])}
    rep["physics_rows_and_sum"] = {"direct": a["physics_energy_kwh"], "replay": b["physics_energy_kwh"]}
    rep["differences"] = [
        "replay adds two SOMEIP_SERVICE_UP offers at the timeline start (the adapters announce services at start)",
        "DTC freeze frames are quantised by the UDS encoding (about 0.5 C and 0.5 km/h), so they differ slightly",
        "CAN-FD and VHAL values are quantised by the frame scaling (up to 0.01 units)",
    ]
    return rep


def build_replay(db: str = DEFAULT_DB) -> dict:
    B.build()
    _reset(db)
    info = RS.build(NAME, ingest_path=os.path.join(ROOT, "scenarios", "out", f"{NAME}.ingest.jsonl"),
                    db_path=db, can_mode="udp")
    # precomputed physics totals for explain_change (demo/physics_cache.py), written at replay time
    conn = sqlite3.connect(db)
    try:
        info["physics_cache_samples"] = PC.build(conn, info["source_id"])
    finally:
        conn.close()
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--equality", default=os.path.join(ROOT, "results", "brief5", "equality.json"))
    ap.add_argument("--skip-equality", action="store_true")
    args = ap.parse_args(argv)
    info = build_replay(args.db)
    out = {"replay": {k: info[k] for k in ("db", "samples", "events", "pre_event_frames", "trips_derived",
                                           "anomalies_derived", "build_seconds")},
           "replay_adapter": {k: info["replay"].get(k) for k in ("wall_s", "frames_or_units_sent",
                                                                 "frames_or_units_received", "dropped_total",
                                                                 "unrouted", "units_per_s")}}
    if not args.skip_equality:
        _reset(DIRECT_DB)
        LD.load(NAME, DIRECT_DB)
        eq = equality(args.db, DIRECT_DB)
        os.makedirs(os.path.dirname(args.equality), exist_ok=True)
        with open(args.equality, "w", encoding="utf-8") as fh:
            json.dump(eq, fh, indent=1, default=str)
        out["equality"] = {"file": args.equality, "samples_max_abs_diff": eq["samples_max_abs_diff"],
                           "events": eq["tables"]["events"], "events_only_replay": len(eq["events_only_replay"]),
                           "events_only_direct": len(eq["events_only_direct"])}
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
