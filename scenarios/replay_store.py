"""Build a demo-store SQLite file from an ingest REPLAY (protocol adapters, not load_direct).

    python3 -m scenarios.replay_store --scenario range_drop_2wk [--can udp|vcan|auto]

Steps: the scenario's ingest file (scenarios/to_ingest.py output) is replayed through the
adapters at maximum rate into a base-schema store (ingest/replay.py, same path as the
protocol replay); the replayed signals and events are then reduced to the demo store's tables
with the same rules as scenarios/load_direct.py (per-minute last value inside trips, the
trip class from the TRIP_START marker, a 1 Hz pre-event buffer for BATTERY_OVERHEAT_WARN, the
trip-level ambient and HVAC means from the replayed signals), so demo/tools.py reads it the
same way. The result is the "replay" store that the oracle check compares with load_direct.

The replay source row is "replay-<name>"; the replayed raw ingest rows keep their ingest-*
source ids and are copied into the replay source's events, so the tools see one vehicle.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import sqlite3
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from demo import catalogue as cat  # noqa: E402
from demo import store as S  # noqa: E402
from ingest import replay as R  # noqa: E402
from ingest.router import ensure_schema, register_sources  # noqa: E402
from scenarios import engine as E  # noqa: E402
from scenarios import load_direct as LD  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "out")
VSS_TO_COL = LD.VSS_TO_COL
AMBIENT = "Vehicle.Exterior.AirTemperature"
HVAC = "Vehicle.Demo.Hvac.Power"
STORE_EVENTS = LD.STORE_EVENTS
PRE_WINDOW_S = LD.PRE_WINDOW_S
SERVICE_EVENT_TYPES = LD.SERVICE_EVENT_TYPES
FREEZE_NAMES = {E_PATH: name for E_PATH, name in (
    ("Vehicle.Powertrain.TractionBattery.Temperature", "battery_temp_c"),
    ("Vehicle.Powertrain.TractionBattery.StateOfCharge.Current", "soc_pct"),
    ("Vehicle.Speed", "speed_kmh"),
    ("Vehicle.Exterior.AirTemperature", "ambient_c"))}


def replay_source(name: str) -> str:
    return f"replay-{name}"


REPLAY_PHYSICS_VSS = {
    "Vehicle.Speed": "speed_kmh",
    "Vehicle.Acceleration.Longitudinal": "accel_ms2",
    "Vehicle.Demo.Hvac.Power": "hvac_kw",
    "Vehicle.Exterior.AirTemperature": "ambient_c",
    "Vehicle.Powertrain.TractionBattery.Temperature": "pack_temp_c",
    "Vehicle.Powertrain.TractionBattery.StateOfCharge.Current": "soc_pct",
    "Vehicle.Chassis.Axle.Row1.Wheel.Left.Tire.Pressure": "tyre_kpa",
}


def replay_physics_rows(ingest_db: str) -> list:
    """Physics rows from the replayed ingest store (ts, name, value); pump state from the replayed
    BatteryManagement SOME/IP events (value = service name)."""
    c = sqlite3.connect(ingest_db)
    try:
        rows = []
        for ts, path, value in c.execute(
                "SELECT ts, vss_path, value FROM ingest_signals WHERE vss_path IN (%s) ORDER BY ts, id"
                % ",".join("?" * len(REPLAY_PHYSICS_VSS)), tuple(REPLAY_PHYSICS_VSS)):
            name = REPLAY_PHYSICS_VSS[path]
            if name == "hvac_kw":
                value = float(value) / 1000.0
            rows.append((float(ts), name, float(value)))
        for ts, typ in c.execute("SELECT ts, type FROM events WHERE type IN "
                                 "('SOMEIP_SERVICE_DOWN','SOMEIP_SERVICE_UP') AND detail LIKE '%BatteryManagement%'"):
            rows.append((float(ts), "pump_on", 0.0 if typ == "SOMEIP_SERVICE_DOWN" else 1.0))
        rows.append((float(cat.BASE_TS), "pump_on", 1.0))
        return rows
    finally:
        c.close()


def build(name: str, ingest_path: str | None = None, db_path: str | None = None,
          can_mode: str = "udp", speed="max") -> dict:
    ingest_path = ingest_path or os.path.join(OUT_DIR, f"{name}.ingest.jsonl")
    db_path = db_path or os.path.join(OUT_DIR, f"store_replay_{name}.sqlite")
    src_id = replay_source(name)
    t0 = time.perf_counter()
    ingest_db = os.path.join(os.path.dirname(db_path), f"ingest_{name}.sqlite")
    for path in (db_path, ingest_db):
        for suffix in ("", "-wal", "-shm"):
            if os.path.exists(path + suffix):
                os.remove(path + suffix)
    os.makedirs(os.path.dirname(db_path), exist_ok=True)

    # 1. replay through the adapters into an ingest-schema store (kept beside the demo store)
    R.create_empty_store(ingest_db)
    conn = sqlite3.connect(ingest_db)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=OFF")
    ensure_schema(conn)
    register_sources(conn, R.PROTOCOLS)
    records = R.read_timeline(ingest_path)
    link = R.CombinedLink(can_mode)
    pipeline = R.Pipeline(link, R.make_adapters(), conn=conn)
    rep = R.run_replay(records, pipeline, speed=None if speed == "max" else float(speed))
    rep["transport_can"] = link.transport
    link.close()

    # 2. read back the replayed signals and events (this is the replayed data, not the timeline)
    sig_rows = conn.execute(
        "SELECT ts, vss_path, value FROM ingest_signals WHERE vss_path IN (?,?,?,?,?,?,?) ORDER BY ts, id",
        (*VSS_TO_COL, AMBIENT, HVAC)).fetchall()
    ev_rows = conn.execute("SELECT ts, type, detail FROM events ORDER BY ts, id").fetchall()
    freeze_rows = conn.execute(
        "SELECT raw_ref, vss_path, value FROM ingest_signals WHERE raw_ref LIKE '% record=%'").fetchall()
    conn.close()

    amb = sorted((ts, v) for ts, p, v in sig_rows if p == AMBIENT)
    hv = sorted((ts, v / 1000.0) for ts, p, v in sig_rows if p == HVAC)   # W -> kW as load_direct
    amb_t = [t for t, _ in amb]
    hv_t = [t for t, _ in hv]

    freeze_of: dict = defaultdict(dict)     # DTC code -> freeze frame, as load_direct writes it
    for raw_ref, path, value in freeze_rows:
        code = raw_ref.split(" record=")[0]
        key = FREEZE_NAMES.get(path)
        if key is not None:
            freeze_of[code][key] = value

    trip_class: dict = {}
    open_trip = None
    overheat_ts = []
    events = []
    service_events = []
    for ts, typ, detail in ev_rows:
        d = json.loads(detail)
        if typ in SERVICE_EVENT_TYPES:
            if typ.startswith("DTC_"):
                d["freeze"] = dict(sorted(freeze_of.get(d["value"], {}).items()))
            service_events.append((int(ts), typ, json.dumps(d, sort_keys=True)))
            continue
        if typ == "TRIP_START":
            open_trip = (ts, d["value"])
        elif typ == "TRIP_END" and open_trip is not None:
            trip_class[(open_trip[0], ts)] = open_trip[1]
            open_trip = None
        elif typ in STORE_EVENTS:
            if typ == "BATTERY_OVERHEAT_WARN":
                overheat_ts.append(ts)
                events.append((ts, typ, f"pack {d['value']} C"))
            else:
                events.append((ts, typ, str(d["value"])))

    minutes: dict = defaultdict(dict)
    pending = []
    for ts, path, value in sig_rows:
        if path in VSS_TO_COL:
            col = VSS_TO_COL[path]
            minutes[int(ts) // 60 * 60][col] = value
            pending.append((int(ts), col, value))
    mode_by_minute: dict = {}
    trip_minutes = set()
    for (a, b), cls in trip_class.items():
        for m in range(a // 60 * 60, b + 1, 60):
            trip_minutes.add(m)
            mode_by_minute[m] = cls if cls in ("city", "highway") else None
    minutes = {m: v for m, v in minutes.items() if m in trip_minutes}

    pre_sec: dict = defaultdict(dict)
    for ev_ts in overheat_ts:
        lo = ev_ts - PRE_WINDOW_S
        for ts, col, val in pending:
            if lo <= ts <= ev_ts:
                pre_sec[ts][col] = val

    # 3. demo-store tables, as load_direct writes them
    conn = S._sync_writer(db_path)
    try:
        conn.executescript(S.SCHEMA)
        with conn:
            with open(ingest_path, "rb") as fh:
                digest = hashlib.sha256(fh.read()).hexdigest()
            conn.execute(
                "INSERT INTO sources VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (src_id, f"SCN-{name.upper()}", "synthetic", f"Scenario {name}, replayed through ingest",
                 "Project-generated data; no third-party licence", "ingest replay (ingest/replay.py)",
                 digest, "ingest adapters (can_fd, vhal, someip, uds, qnx, adas, camera)", 60,
                 cat.BASE_TS, cat.BASE_TS + int(E.load_scenario(
                     os.path.join(HERE, "yaml", f"{name}.yaml"))["days"]) * cat.DAY_S, 1,
                 "Replayed from the adapter wire formats; per-minute samples and 1 Hz pre-event buffers "
                 "rebuilt from the replayed signals."),
            )
            conn.executemany("INSERT INTO signals VALUES (?,?,?,?,?)", S._signal_rows())
            conn.executemany("INSERT INTO event_types VALUES (?,?,?)", S._event_rows())
            for s in cat.SIGNALS:
                avail = 0 if s.signal_id == "compressor_power_w" else 1
                note = ("no compressor channel in the scenario engine" if avail == 0
                        else "rebuilt per minute from the replayed signals")
                conn.execute("INSERT INTO signal_availability VALUES (?,?,?,?)",
                             (s.signal_id, src_id, avail, note))
            for e in cat.EVENTS:
                avail = 0 if e.event_id == "CRUISE_STATE_CHANGE" else 1
                conn.execute("INSERT INTO event_availability VALUES (?,?,?,?)",
                             (e.event_id, src_id, avail,
                              "from the replayed events" if avail else "the scenario engine emits no cruise events"))
            sample_rows = []
            for m in sorted(minutes):
                v = minutes[m]
                sample_rows.append((src_id, m, mode_by_minute.get(m), v.get("speed_kmh"), v.get("soc_pct"),
                                    v.get("battery_temp_c"), v.get("energy_kwh_100km"), v.get("range_km"), None))
            conn.executemany(
                "INSERT INTO samples (source_id, ts, mode, speed_kmh, soc_pct, battery_temp_c, "
                "energy_kwh_100km, range_km, compressor_power_w) VALUES (?,?,?,?,?,?,?,?,?)", sample_rows)
            conn.executemany("INSERT INTO events (ts, type, source_id, detail) VALUES (?,?,?,?)",
                             [(ts, typ, src_id, det) for ts, typ, det in events + service_events])
            for etype in SERVICE_EVENT_TYPES:
                conn.execute("INSERT OR IGNORE INTO event_types VALUES (?,?,?)",
                             (etype, *LD.EVENT_TYPE_TEXT[etype]))
                conn.execute("INSERT INTO event_availability VALUES (?,?,?,?)",
                             (etype, src_id, 1, "from the replayed DTC, SOME/IP and QNX records"))
            pre_rows = []
            for ev_ts in overheat_ts:
                for ts in sorted(pre_sec):
                    if ev_ts - PRE_WINDOW_S <= ts <= ev_ts:
                        v = pre_sec[ts]
                        pre_rows.append((src_id, "BATTERY_OVERHEAT_WARN", ev_ts, int(ts - ev_ts), ts,
                                         v.get("speed_kmh"), v.get("soc_pct"), v.get("battery_temp_c"), None))
            if pre_rows:
                conn.executemany(
                    "INSERT INTO pre_event_frames (source_id, event_type, event_ts, offset_s, ts, "
                    "speed_kmh, soc_pct, battery_temp_c, compressor_power_w) VALUES (?,?,?,?,?,?,?,?,?)",
                    pre_rows)
            S._build_rollups(conn)
            derived = S._populate_derived_analytics(conn, src_id, pre_event_window_s=PRE_WINDOW_S)
            LD._fill_trip_context(conn, src_id, amb, hv)
            LD.write_physics(conn, src_id, replay_physics_rows(ingest_db))
    finally:
        conn.close()
    key = LD.register_vehicle(name, src_id)
    return {"scenario": name, "db": db_path, "ingest_db": ingest_db, "vehicle_key": key, "source_id": src_id,
            "replay": rep, "samples": len(sample_rows), "events": len(events),
            "pre_event_frames": len(pre_rows), "trips_derived": derived["trips"],
            "anomalies_derived": derived["anomalies"], "build_seconds": round(time.perf_counter() - t0, 2)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--ingest")
    ap.add_argument("--db")
    ap.add_argument("--can", choices=("auto", "vcan", "udp"), default="udp")
    args = ap.parse_args(argv)
    out = build(args.scenario, args.ingest, args.db, can_mode=args.can)
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
