"""Load a scenario timeline straight into a demo-store SQLite file, bypassing the protocol adapters.

    python3 -m scenarios.load_direct --scenario range_drop_2wk [--db scenarios/out/store_range_drop_2wk.sqlite]

The file uses demo/store.py's schema, so demo/tools.py can read it through its Reader. The
timeline is reduced to the store's per-minute samples (last value in each minute), its ADAS and
overheat events, a 180 s 1 Hz pre-event buffer for the overheat warning, the trip labels
(city/highway from the TRIP_START markers) and the derived trips and anomalies.

The loader does not edit demo/. To query the store with the demo tools, register the vehicle
key in-process with register_vehicle(); the demo's own selector (demo/catalogue.py VEHICLES) is
not changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from demo import catalogue as cat  # noqa: E402
from demo import store as S  # noqa: E402
from scenarios import engine as E  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "out")

VSS_TO_COL = {
    E.SIG["speed"][0]: "speed_kmh",
    E.SIG["soc"][0]: "soc_pct",
    E.SIG["pack_temp"][0]: "battery_temp_c",
    E.SIG["energy"][0]: "energy_kwh_100km",
    E.SIG["range"][0]: "range_km",
}
STORE_EVENTS = {e.event_id for e in cat.EVENTS}
PRE_WINDOW_S = 180


def vehicle_key(name: str) -> str:
    return f"scn_{name}"


def register_vehicle(name: str, source_id: str) -> str:
    """In-process only: lets cat.VEHICLES resolve this store's vehicle key for the demo tools."""
    key = vehicle_key(name)
    cat.VEHICLES[key] = {"vehicle_id": f"SCN-{name.upper()}", "label": f"Scenario {name}",
                         "sources": (source_id,)}
    return key


def _read_timeline(path: str):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


# Event types the service tools read (ingest/router.py uses the same names and detail shape).
SERVICE_EVENT_TYPES = ("DTC_CONFIRMED", "DTC_REPORTED", "SOMEIP_SERVICE_DOWN", "SOMEIP_SERVICE_UP",
                       "QNX_ERROR", "QNX_WARNING")
EVENT_TYPE_TEXT = {
    "DTC_CONFIRMED": ("DTC confirmed", "a diagnostic trouble code with confirmedDTC set"),
    "DTC_REPORTED": ("DTC reported", "a diagnostic trouble code reported by UDS 0x19 0x02"),
    "SOMEIP_SERVICE_DOWN": ("SOME/IP service down", "a StopOffer or an expired offer TTL"),
    "SOMEIP_SERVICE_UP": ("SOME/IP service up", "a SOME/IP service offer seen on the network"),
    "QNX_ERROR": ("QNX error", "a QNX log line at ERR or CRITICAL severity"),
    "QNX_WARNING": ("QNX warning", "a QNX log line at WARN severity"),
}
SOMEIP_IDS = {"BatteryManagement": 0x4010, "ChassisControl": 0x4020}


def _service_event_rows(records: list, freeze_names: dict) -> list:
    """DTC, SOME/IP and QNX records as event rows, in the same shape the ingest router writes:
    detail = {"value", "unit", "raw_ref", "ts"}; a DTC also carries its freeze frame."""
    from ingest.uds import decode_status
    rows = []
    for ts, p in records:
        if "dtc" in p:
            st = p.get("status") or {}
            bits = (1 if st.get("testFailed") else 0) | (4 if st.get("pendingDTC") else 0) | \
                   (8 if st.get("confirmedDTC") else 0)
            flags = ",".join(decode_status(bits))
            etype = "DTC_CONFIRMED" if bits & 8 else "DTC_REPORTED"
            detail = {"value": p["dtc"], "unit": "", "raw_ref": f"status=0x{bits:02X} {flags}", "ts": ts}
            ff = p.get("freeze_frame") or {}
            detail["freeze"] = {k: v for k, v in ff.items() if k in freeze_names}
            rows.append((int(ts), etype, json.dumps(detail, sort_keys=True)))
        elif "service" in p:
            svc = p["service"]
            sid = SOMEIP_IDS.get(svc, 0)
            if p["state"] == "down":
                etype, why = "SOMEIP_SERVICE_DOWN", "StopOfferService"
            else:
                etype, why = "SOMEIP_SERVICE_UP", "OfferService major=1 ttl=16777215"
            detail = {"value": svc, "unit": "", "raw_ref": f"0x{sid:04X} inst=1 {why}", "ts": ts}
            rows.append((int(ts), etype, json.dumps(detail, sort_keys=True)))
        elif p.get("event") == "slog2_error":
            seq = int(p.get("seq", 0))
            source = str(p.get("source", "ipc"))
            detail = {"value": f"slog2 error seq={seq}", "unit": "",
                      "raw_ref": f"{source} pid=1 tid={seq % 65536} sev=ERR", "ts": ts}
            rows.append((int(ts), "QNX_ERROR", json.dumps(detail, sort_keys=True)))
    return rows


# Physics signals at the rate the vehicle emits them (not the per-minute store samples). Read by
# the physics energy model (demo/analytics.physics_decomposition). Names are the store's own.
PHYSICS_TABLE = """
CREATE TABLE IF NOT EXISTS physics_signals (
    source_id TEXT NOT NULL,
    ts REAL NOT NULL,
    name TEXT NOT NULL,
    value REAL NOT NULL,
    PRIMARY KEY (source_id, name, ts)
);
"""
PHYSICS_VSS = {
    E.SIG["speed"][0]: "speed_kmh",
    E.SIG["accel"][0]: "accel_ms2",
    E.SIG["hvac"][0]: "hvac_kw",          # W in the timeline, converted below
    E.SIG["ambient"][0]: "ambient_c",
    E.SIG["pack_temp"][0]: "pack_temp_c",
    E.SIG["soc"][0]: "soc_pct",
    E.SIG["tyre"][0]: "tyre_kpa",
}


def physics_rows(records) -> list:
    """(source-free) rows (ts, name, value) from timeline records; pump state from the
    BatteryManagement service records (1 at start, 0 on StopOffer, 1 on restore)."""
    rows = [(float(cat.BASE_TS), "pump_on", 1.0)]    # the pump runs at timeline start
    for ts, p, proto in records:
        vss = p.get("vss")
        if vss in PHYSICS_VSS:
            value = float(p["value"]) / 1000.0 if vss == E.SIG["hvac"][0] else float(p["value"])
            rows.append((float(ts), PHYSICS_VSS[vss], value))
        elif proto == "someip" and p.get("service") == "BatteryManagement":
            rows.append((float(ts), "pump_on", 0.0 if p.get("state") == "down" else 1.0))
    return rows


def write_physics(conn, src_id: str, rows: list) -> int:
    conn.execute(PHYSICS_TABLE)
    conn.executemany("INSERT OR REPLACE INTO physics_signals (source_id, ts, name, value) VALUES (?,?,?,?)",
                     [(src_id, ts, name, val) for ts, name, val in rows])
    return len(rows)


def _fill_trip_context(conn, src_id: str, amb_series: list, hvac_series: list) -> None:
    """Trip-level ambient and HVAC means from the timeline's own signals (the store's derived
    trips have none). Only the timeline is read, never the engine's truth."""
    import bisect

    def window_mean(series, times, lo, hi):
        i = bisect.bisect_left(times, lo)
        j = bisect.bisect_right(times, hi)
        vals = [v for _, v in series[i:j]]
        return round(sum(vals) / len(vals), 3) if vals else None

    amb_t = [t for t, _ in amb_series]
    hv_t = [t for t, _ in hvac_series]
    rows = conn.execute("SELECT trip_id, start_ts, end_ts FROM trips WHERE source_id = ?",
                        (src_id,)).fetchall()
    upd = [(window_mean(amb_series, amb_t, s0, e0), window_mean(hvac_series, hv_t, s0, e0), src_id, tid)
           for tid, s0, e0 in rows]
    conn.executemany("UPDATE trips SET ambient_temp_c = ?, hvac_kw = ? WHERE source_id = ? AND trip_id = ?",
                     upd)


def load(name: str, db_path: str | None = None, timeline: str | None = None) -> dict:
    scn = E.load_scenario(os.path.join(HERE, "yaml", f"{name}.yaml"))
    src_id = f"scn-{name}"
    timeline = timeline or os.path.join(OUT_DIR, f"{name}.jsonl")
    db_path = db_path or os.path.join(OUT_DIR, f"store_{name}.sqlite")
    t0 = time.perf_counter()

    amb_series: list = []                   # (ts, C) from Vehicle.Exterior.AirTemperature
    hvac_series: list = []                  # (ts, kW) from Vehicle.Demo.Hvac.Power
    minutes: dict = defaultdict(dict)       # minute -> column -> last value
    mode_by_minute: dict = {}
    events: list = []                       # (ts, type, detail)
    pre_sec: dict = defaultdict(dict)       # second -> column -> value (for the pre-event window)
    trip_class: dict = {}
    open_trip = None
    overheat_ts: list = []
    service_events: list = []   # (ts, record) for DTC, SOME/IP and QNX records
    phys_records: list = []     # (ts, payload, protocol) for the physics table
    freeze_names = {"battery_temp_c": "battery_temp_c", "soc_pct": "soc_pct",
                    "speed_kmh": "speed_kmh", "ambient_c": "ambient_c"}
    pending = []
    digest = hashlib.sha256()
    n_recs = 0

    # First pass: trip labels and events; the window seconds are known only after the event ts.
    records = list(_read_timeline(timeline))
    for rec in records:
        n_recs += 1
        p = rec["payload"]
        ts = int(math.floor(rec["ts"]))
        if "vss" in p and p["vss"] in VSS_TO_COL:
            minutes[ts // 60 * 60][VSS_TO_COL[p["vss"]]] = p["value"]
        if p.get("event") == "TRIP_START":
            open_trip = (ts, p["class"])
        elif p.get("event") == "TRIP_END" and open_trip is not None:
            trip_class[(open_trip[0], ts)] = open_trip[1]
            open_trip = None
        elif p.get("event") in STORE_EVENTS:
            detail = p.get("reason") or p.get("detail") or p.get("event")
            if p["event"] == "BATTERY_OVERHEAT_WARN":
                detail = f"pack {p.get('battery_temp_c', '?')} C"
                overheat_ts.append(ts)
            events.append((ts, p["event"], detail))
        if "vss" in p and p["vss"] in VSS_TO_COL:
            pending.append((ts, VSS_TO_COL[p["vss"]], p["value"]))
        if "dtc" in p or "service" in p or p.get("event") == "slog2_error":
            service_events.append((rec["ts"], p))
        if "vss" in p or (rec["protocol"] == "someip" and "service" in p):
            phys_records.append((rec["ts"], p, rec["protocol"]))
        if p.get("vss") == E.SIG["ambient"][0]:
            amb_series.append((ts, float(p["value"])))
        elif p.get("vss") == E.SIG["hvac"][0]:
            hvac_series.append((ts, float(p["value"]) / 1000.0))
    trip_minutes = set()
    for (a, b), cls in trip_class.items():
        for m in range(a // 60 * 60, b + 1, 60):
            trip_minutes.add(m)
            mode_by_minute[m] = cls if cls in ("city", "highway") else None
    # Samples exist only while driving, as in the synthetic store; parked snapshots would split
    # trips at the 300 s gap rule in demo/analytics.segment_trips.
    minutes = {m: v for m, v in minutes.items() if m in trip_minutes}

    # 1 Hz buffer for each overheat warning (last value per second, within the window)
    for ev_ts in overheat_ts:
        lo = ev_ts - PRE_WINDOW_S
        for ts, col, val in pending:
            if lo <= ts <= ev_ts:
                pre_sec[ts][col] = val

    if os.path.exists(db_path):
        os.remove(db_path)
    for suffix in ("-wal", "-shm"):
        if os.path.exists(db_path + suffix):
            os.remove(db_path + suffix)
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = S._sync_writer(db_path)
    try:
        conn.executescript(S.SCHEMA)
        with conn:
            with open(timeline, "rb") as fh:
                digest.update(fh.read())
            sha = digest.hexdigest()
            conn.execute(
                "INSERT INTO sources VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (src_id, f"SCN-{name.upper()}", "synthetic", f"Scenario {name} (seed {scn['seed']})",
                 "Project-generated data; no third-party licence",
                 f"scenarios/engine.py seed={scn['seed']}", sha,
                 "none (scenario engine, loaded directly)", 60, cat.BASE_TS,
                 cat.BASE_TS + int(scn["days"]) * cat.DAY_S, 1,
                 "Scenario timeline reduced to per-minute samples; events and 1 Hz pre-event buffer kept."),
            )
            conn.executemany("INSERT INTO signals VALUES (?,?,?,?,?)", S._signal_rows())
            conn.executemany("INSERT INTO event_types VALUES (?,?,?)", S._event_rows())
            for s in cat.SIGNALS:
                avail = 0 if s.signal_id == "compressor_power_w" else 1
                note = ("no compressor channel in the scenario engine" if avail == 0
                        else "generated per minute from the scenario timeline")
                conn.execute("INSERT INTO signal_availability VALUES (?,?,?,?)",
                             (s.signal_id, src_id, avail, note))
            for e in cat.EVENTS:
                avail = 0 if e.event_id == "CRUISE_STATE_CHANGE" else 1
                conn.execute("INSERT INTO event_availability VALUES (?,?,?,?)",
                             (e.event_id, src_id, avail,
                              "from the scenario timeline" if avail else "the scenario engine emits no cruise events"))

            sample_rows = []
            for m in sorted(minutes):
                v = minutes[m]
                sample_rows.append((src_id, m, mode_by_minute.get(m), v.get("speed_kmh"), v.get("soc_pct"),
                                    v.get("battery_temp_c"), v.get("energy_kwh_100km"), v.get("range_km"), None))
            conn.executemany(
                "INSERT INTO samples (source_id, ts, mode, speed_kmh, soc_pct, battery_temp_c, "
                "energy_kwh_100km, range_km, compressor_power_w) VALUES (?,?,?,?,?,?,?,?,?)", sample_rows)
            conn.executemany("INSERT INTO events (ts, type, source_id, detail) VALUES (?,?,?,?)",
                             [(ts, typ, src_id, det) for ts, typ, det in events])
            conn.executemany("INSERT INTO events (ts, type, source_id, detail) VALUES (?,?,?,?)",
                             [(ts, typ, src_id, det) for ts, typ, det in _service_event_rows(service_events, freeze_names)])
            for etype in SERVICE_EVENT_TYPES:
                conn.execute("INSERT OR IGNORE INTO event_types VALUES (?,?,?)",
                             (etype, *EVENT_TYPE_TEXT[etype]))
                conn.execute("INSERT INTO event_availability VALUES (?,?,?,?)",
                             (etype, src_id, 1, "from the scenario timeline (DTC, SOME/IP and QNX records)"))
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
            _fill_trip_context(conn, src_id, amb_series, hvac_series)
            write_physics(conn, src_id, physics_rows(phys_records))
    finally:
        conn.close()
    key = register_vehicle(name, src_id)
    return {"scenario": name, "db": db_path, "vehicle_key": key, "source_id": src_id,
            "timeline_records": n_recs, "samples": len(sample_rows), "events": len(events),
            "pre_event_frames": len(pre_rows), "trips_derived": derived["trips"],
            "anomalies_derived": derived["anomalies"], "load_seconds": round(time.perf_counter() - t0, 2)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--db")
    ap.add_argument("--timeline")
    args = ap.parse_args(argv)
    print(json.dumps(load(args.scenario, args.db, args.timeline)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
