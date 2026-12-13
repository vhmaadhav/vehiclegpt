"""SQLite store: schema, loaders for the synthetic fleet and the Mach-E recordings, and a
read-only reader with a row and an execution-time budget.

Writer: one connection, WAL journal, synchronous=FULL. Reader: ``mode=ro`` URI, query_only.
All query values are bound parameters. Column names come only from the signal catalogue.

Run: python3 -m demo.store --out demo/data/vehicle_demo.sqlite
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import random
import sqlite3
import sys
import tempfile
import time

from privacy import db as _priv_db

from . import analytics
from . import catalogue as cat
from . import synth_diag

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB = os.path.join(HERE, "data", "vehicle_demo.sqlite")
_REPO_MACH_E = os.path.join(os.path.dirname(HERE), "data", "mach_e")
DEFAULT_MACH_E = os.environ.get("VEHICLEGPT_MACH_E_DIR", _REPO_MACH_E)
DATASET_REV = "edb6480d0e0b5775fde7150c01bcdd5b78d0ad32"
DBC_SHA = "536fe325ad4be0eeb9b1704c3663bb6518290185967eb738cf2a3b20f02804eb"
DECODER = "mach_e/src/decode_rlog.py + ford_lincoln_base_pt.dbc (opendbc 79ddcc7, sha256 " + DBC_SHA[:12] + "...)"

SCHEMA = """
CREATE TABLE sources (
    id TEXT PRIMARY KEY,
    vehicle_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('recorded', 'synthetic')),
    name TEXT NOT NULL,
    licence TEXT NOT NULL,
    revision TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    decoder TEXT NOT NULL,
    cadence_s INTEGER NOT NULL,
    logged_from INTEGER NOT NULL,
    logged_to INTEGER NOT NULL,
    has_mode INTEGER NOT NULL,
    notes TEXT NOT NULL
);
CREATE TABLE signals (
    signal_id TEXT PRIMARY KEY,
    vss_path TEXT NOT NULL,
    unit TEXT NOT NULL,
    label TEXT NOT NULL,
    description TEXT NOT NULL
);
CREATE TABLE signal_availability (
    signal_id TEXT NOT NULL REFERENCES signals(signal_id),
    source_id TEXT NOT NULL REFERENCES sources(id),
    available INTEGER NOT NULL,
    note TEXT NOT NULL,
    PRIMARY KEY (signal_id, source_id)
);
CREATE TABLE event_types (
    event_id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    description TEXT NOT NULL
);
CREATE TABLE event_availability (
    event_id TEXT NOT NULL REFERENCES event_types(event_id),
    source_id TEXT NOT NULL REFERENCES sources(id),
    available INTEGER NOT NULL,
    note TEXT NOT NULL,
    PRIMARY KEY (event_id, source_id)
);
CREATE TABLE samples (
    source_id TEXT NOT NULL REFERENCES sources(id),
    ts INTEGER NOT NULL,
    mode TEXT,
    speed_kmh REAL,
    soc_pct REAL,
    battery_temp_c REAL,
    energy_kwh_100km REAL,
    range_km REAL,
    compressor_power_w REAL,
    PRIMARY KEY (source_id, ts)
);
CREATE TABLE rollups_1min (
    source_id TEXT NOT NULL REFERENCES sources(id),
    minute_ts INTEGER NOT NULL,
    signal_id TEXT NOT NULL,
    mean REAL NOT NULL,
    n INTEGER NOT NULL,
    min REAL NOT NULL,
    max REAL NOT NULL,
    PRIMARY KEY (source_id, signal_id, minute_ts)
);
CREATE TABLE events (
    id INTEGER PRIMARY KEY,
    ts INTEGER NOT NULL,
    type TEXT NOT NULL,
    source_id TEXT NOT NULL REFERENCES sources(id),
    detail TEXT NOT NULL
);
CREATE TABLE trips (
    source_id TEXT NOT NULL REFERENCES sources(id),
    trip_id TEXT NOT NULL,
    day INTEGER NOT NULL,
    start_ts INTEGER NOT NULL,
    end_ts INTEGER NOT NULL,
    duration_s INTEGER NOT NULL,
    sample_count INTEGER NOT NULL,
    speed_class TEXT NOT NULL,
    mean_speed_kmh REAL NOT NULL,
    speed_std_kmh REAL NOT NULL,
    ambient_temp_c REAL,
    hvac_kw REAL,
    mean_soc_pct REAL,
    mean_energy_kwh_100km REAL,
    mean_range_km REAL,
    max_temp_c REAL,
    PRIMARY KEY (source_id, trip_id)
);
CREATE TABLE pre_event_frames (
    id INTEGER PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources(id),
    event_type TEXT NOT NULL,
    event_ts INTEGER NOT NULL,
    offset_s INTEGER NOT NULL,
    ts INTEGER NOT NULL,
    speed_kmh REAL,
    soc_pct REAL,
    battery_temp_c REAL,
    compressor_power_w REAL
);
CREATE TABLE detected_anomalies (
    id INTEGER PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources(id),
    detector_version TEXT NOT NULL,
    detector_kind TEXT NOT NULL,
    metric TEXT NOT NULL,
    start_ts INTEGER NOT NULL,
    end_ts INTEGER NOT NULL,
    detected_ts INTEGER NOT NULL,
    peak_value REAL NOT NULL,
    threshold REAL NOT NULL,
    detail TEXT NOT NULL
);
CREATE INDEX events_type_ts ON events (type, ts);
CREATE INDEX rollups_signal_minute ON rollups_1min (signal_id, minute_ts);
CREATE INDEX trips_source_day ON trips (source_id, start_ts);
CREATE INDEX pre_event_lookup ON pre_event_frames (source_id, event_type, event_ts, offset_s);
CREATE INDEX anomalies_source_ts ON detected_anomalies (source_id, start_ts);
"""

# Mach-E CSV column -> demo signal id (the 1 s wide CSVs written by the decoder).
MACH_E_COLUMNS = {
    "Battery_Traction_4_FD1.BattTracSoc2_Pc_Actl": "soc_pct",
    "Battery_Traction_4_FD1.BattTrac_Te_Actl": "battery_temp_c",
    "MtrTrac_Data2_FD1.VehElRnge_L_Dsply": "range_km",
    "AC_Compressor_Data_FD1.ElCmpr_Pw_Actl": "compressor_power_w",
    "BrakeSysFeatures.Veh_V_ActlBrk": "speed_kmh",
}
CRUISE_COLUMN = "EngBrakeData.CcStat_D_Actl"

MACH_E_SEGMENTS = (
    # letter, source id, anchor day offset from 2026-10-01, raw rlog sha256
    ("A", "mache-A", 0,
     "7c67e94a0cd06e7efe0b3921dc23fde5ea26944531ffa10c35d60a2286502623"),
    ("B", "mache-B", 1,
     "3a87b17dd0c8947fa29f737fc023bce0ee4adda35c520a5999771ff9d06f8d9f"),
)

SYNTH_SOURCE = "synthetic-v1"
SYNTH_DAYS = 21
ENERGY_NOTE_MACHE = ("pack current reads a constant -750 A in these drives, "
                     "so energy cannot be integrated")


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _signal_rows():
    return [(s.signal_id, s.vss_path, s.unit, s.label, s.description) for s in cat.SIGNALS]


def _event_rows():
    return [(e.event_id, e.label, e.description) for e in cat.EVENTS]


def _sync_writer(path: str, *, device_key: bytes | None = None):
    conn = _priv_db.connect(path, device_key=device_key)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=FULL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


# ---------- synthetic fleet ----------------------------------------------------

def _load_synthetic(conn: sqlite3.Connection, seed: int) -> dict:
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "bench"))
    import make_dataset  # the bench generator, reused unchanged

    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        raw_path = os.path.join(tmp, "synthetic_raw.sqlite")
        make_dataset.build_database(raw_path, random.Random(seed))
        raw = sqlite3.connect(raw_path)
        samples = raw.execute(
            "SELECT ts, mode, speed_kmh, soc_pct, battery_temp_c, energy_kwh_100km, range_km "
            "FROM samples ORDER BY ts").fetchall()
        events = raw.execute("SELECT ts, type, detail FROM events ORDER BY ts").fetchall()
        raw.close()

    digest_src = "\n".join(repr(r) for r in samples) + "\n" + "\n".join(repr(e) for e in events)
    sha = _sha_text(digest_src)
    logged_from = cat.BASE_TS
    logged_to = cat.BASE_TS + SYNTH_DAYS * cat.DAY_S
    conn.execute(
        "INSERT INTO sources VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (SYNTH_SOURCE, "SYN-FLEET-01", "synthetic", "Synthetic fleet, 21 days (seed %d)" % seed,
         "Project-generated data; no third-party licence", "bench/make_dataset.py seed=%d" % seed,
         sha, "none (generated directly, no decoder)", 60, logged_from, logged_to, 1,
         "Trips are generated per minute; the logged period is 1-21 Oct 2026 in full."),
    )
    conn.executemany(
        "INSERT INTO samples (source_id, ts, mode, speed_kmh, soc_pct, battery_temp_c, "
        "energy_kwh_100km, range_km, compressor_power_w) VALUES (?,?,?,?,?,?,?,?,NULL)",
        [(SYNTH_SOURCE, cat.BASE_TS + int(ts) * 60, mode, spd, soc, temp, en, rng)
         for (ts, mode, spd, soc, temp, en, rng) in samples],
    )
    conn.executemany(
        "INSERT INTO events (ts, type, source_id, detail) VALUES (?,?,?,?)",
        [(cat.BASE_TS + int(ts) * 60, typ, SYNTH_SOURCE, det) for (ts, typ, det) in events],
    )
    return {"source": SYNTH_SOURCE, "samples": len(samples), "events": len(events), "sha256": sha}


# ---------- Mach-E recordings ---------------------------------------------------

def _load_mach_e(conn: sqlite3.Connection, mach_dir: str) -> list[dict]:
    out = []
    for letter, source_id, day_offset, rlog_sha in MACH_E_SEGMENTS:
        with open(os.path.join(mach_dir, f"{letter}_summary.json"), encoding="utf-8") as fh:
            summary = json.load(fh)
        anchor = cat.BASE_TS + day_offset * cat.DAY_S
        duration = int(math.ceil(float(summary["duration_s"])))
        logged_to = anchor + duration
        csv_path = os.path.join(mach_dir, f"{letter}_1s.csv")
        rows = []
        cruise_events = []
        prev_cruise = None
        with open(csv_path, newline="", encoding="utf-8") as fh:
            for rec in csv.DictReader(fh):
                ts = anchor + int(round(float(rec["t_s"])))
                vals = {}
                for col, sig in MACH_E_COLUMNS.items():
                    raw = (rec.get(col) or "").strip()
                    vals[sig] = float(raw) if raw else None
                rows.append((source_id, ts, None, vals["speed_kmh"], vals["soc_pct"],
                             vals["battery_temp_c"], None, vals["range_km"],
                             vals["compressor_power_w"]))
                cruise = (rec.get(CRUISE_COLUMN) or "").strip()
                if cruise and prev_cruise is not None and cruise != prev_cruise:
                    cruise_events.append((anchor + int(round(float(rec["t_s"]))),
                                          "CRUISE_STATE_CHANGE", source_id,
                                          f"{prev_cruise} -> {cruise}"))
                if cruise:
                    prev_cruise = cruise
        conn.execute(
            "INSERT INTO sources VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (source_id, "MACH-E-REC", "recorded",
             f"Mach-E recording, drive {letter} ({duration} s; time-of-day anchored to 00:00)",
             "MIT (commaCarSegments dataset; opendbc DBC)",
             f"commaCarSegments {DATASET_REV}", rlog_sha, DECODER, 1,
             anchor, logged_to, 0,
             "Timestamps are anchored at 00:00 on the anchor day; the recording wall-clock time "
             "is not in the source. Mach-E segments have no city or highway label."),
        )
        conn.executemany(
            "INSERT INTO samples (source_id, ts, mode, speed_kmh, soc_pct, battery_temp_c, "
            "energy_kwh_100km, range_km, compressor_power_w) VALUES (?,?,?,?,?,?,?,?,?)",
            rows,
        )
        conn.executemany(
            "INSERT INTO events (ts, type, source_id, detail) VALUES (?,?,?,?)", cruise_events)
        out.append({"source": source_id, "samples": len(rows), "events": len(cruise_events),
                    "sha256": rlog_sha})
    return out


def _insert_trips(conn: sqlite3.Connection, trips: list[dict]) -> None:
    conn.executemany(
        "INSERT INTO trips (source_id, trip_id, day, start_ts, end_ts, duration_s, sample_count, "
        "speed_class, mean_speed_kmh, speed_std_kmh, ambient_temp_c, hvac_kw, mean_soc_pct, "
        "mean_energy_kwh_100km, mean_range_km, max_temp_c) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [(t["source_id"], t["trip_id"], t["day"], t["start_ts"], t["end_ts"], t["duration_s"],
          t["sample_count"], t["speed_class"], t["mean_speed_kmh"], t["speed_std_kmh"],
          t["ambient_temp_c"], t["hvac_kw"], t["mean_soc_pct"], t["mean_energy_kwh_100km"],
          t["mean_range_km"], t["max_temp_c"]) for t in trips],
    )


def _insert_anomalies(conn: sqlite3.Connection, anomalies: list[dict]) -> None:
    conn.executemany(
        "INSERT INTO detected_anomalies (source_id, detector_version, detector_kind, metric, "
        "start_ts, end_ts, detected_ts, peak_value, threshold, detail) VALUES (?,?,?,?,?,?,?,?,?,?)",
        [(a["source_id"], a["detector_version"], a["detector_kind"], a["metric"],
          a["start_ts"], a["end_ts"], a["detected_ts"], a["peak_value"], a["threshold"], a["detail"])
         for a in anomalies],
    )


def _populate_derived_analytics(conn: sqlite3.Connection, source_id: str, pre_event_window_s: int = 1800) -> dict:
    """Compute speed-only trips, hysteresis + CUSUM anomalies, and pre-event buffers from samples."""
    rows = conn.execute(
        "SELECT ts, speed_kmh, soc_pct, battery_temp_c, energy_kwh_100km, range_km "
        "FROM samples WHERE source_id = ? ORDER BY ts", (source_id,)).fetchall()
    trips = analytics.segment_trips(rows, source_id, cat.BASE_TS)
    _insert_trips(conn, trips)

    hyst = analytics.detect_hysteresis_anomalies(
        [(r[0], r[3]) for r in rows], source_id=source_id, high_thresh=52.0, clear_thresh=48.0, min_consecutive=2)
    cusum = analytics.detect_cusum_drift(trips, source_id=source_id, baseline_days=7)
    _insert_anomalies(conn, hyst + cusum)

    # Populate pre-event buffer frames for events that don't already have dedicated 1 Hz frames
    existing = conn.execute(
        "SELECT COUNT(*) FROM pre_event_frames WHERE source_id = ?", (source_id,)).fetchone()[0]
    n_pre = 0
    if existing == 0:
        evs = conn.execute(
            "SELECT type, ts FROM events WHERE source_id = ? ORDER BY ts", (source_id,)).fetchall()
        pre_rows = []
        for ev_type, ev_ts in evs:
            srows = conn.execute(
                "SELECT ts, speed_kmh, soc_pct, battery_temp_c, compressor_power_w FROM samples "
                "WHERE source_id = ? AND ts >= ? AND ts <= ? ORDER BY ts",
                (source_id, ev_ts - pre_event_window_s, ev_ts)).fetchall()
            for ts, spd, soc, tmp, comp in srows:
                pre_rows.append((source_id, ev_type, ev_ts, int(ts - ev_ts), ts, spd, soc, tmp, comp))
        if pre_rows:
            conn.executemany(
                "INSERT INTO pre_event_frames (source_id, event_type, event_ts, offset_s, ts, "
                "speed_kmh, soc_pct, battery_temp_c, compressor_power_w) VALUES (?,?,?,?,?,?,?,?,?)",
                pre_rows)
            n_pre = len(pre_rows)
    return {"trips": len(trips), "anomalies": len(hyst) + len(cusum), "pre_event_frames": n_pre}


def _load_diag_fleet(conn: sqlite3.Connection, seed: int = 101) -> dict:
    """Load the 28-day EV diagnostics fleet (cold snap, drift, 1 Hz overheat pre-event buffers)."""
    data = synth_diag.generate_diag_fleet(seed=seed)
    samples = data["samples"]
    events = data["events"]
    digest_src = "\n".join(repr(r) for r in samples[:200]) + f"\n{len(samples)}\n{len(events)}"
    sha = _sha_text(digest_src)
    logged_from = cat.BASE_TS
    logged_to = cat.BASE_TS + data["num_days"] * cat.DAY_S
    conn.execute(
        "INSERT INTO sources VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (synth_diag.SOURCE_ID, synth_diag.VEHICLE_ID, "synthetic",
         f"EV diagnostics fleet, {data['num_days']} days (seed {seed})",
         "Project-generated data; no third-party licence", f"demo/synth_diag.py seed={seed}",
         sha, "none (generated directly, no decoder)", 60, logged_from, logged_to, 1,
         "Trips generated per minute with ambient temperature, HVAC load, efficiency drift, "
         "and 1 Hz pre-event buffers."),
    )
    conn.executemany(
        "INSERT INTO samples (source_id, ts, mode, speed_kmh, soc_pct, battery_temp_c, "
        "energy_kwh_100km, range_km, compressor_power_w) VALUES (?,?,?,?,?,?,?,?,?)",
        samples,
    )
    conn.executemany(
        "INSERT INTO events (ts, type, source_id, detail) VALUES (?,?,?,?)",
        events,
    )
    conn.executemany(
        "INSERT INTO pre_event_frames (source_id, event_type, event_ts, offset_s, ts, "
        "speed_kmh, soc_pct, battery_temp_c, compressor_power_w) VALUES (?,?,?,?,?,?,?,?,?)",
        data["pre_event_frames"],
    )
    # Attach speed-only classification and trip factors
    sample_rows = conn.execute(
        "SELECT ts, speed_kmh FROM samples WHERE source_id = ? ORDER BY ts",
        (synth_diag.SOURCE_ID,)).fetchall()
    trips = []
    for t in data["trips"]:
        t_speeds = [s for ts, s in sample_rows if t["start_ts"] <= ts <= t["end_ts"] and s is not None]
        row = dict(t)
        row["speed_class"] = analytics.classify_speed_trip(t_speeds)
        trips.append(row)
    _insert_trips(conn, trips)

    hyst = analytics.detect_hysteresis_anomalies(
        [(r[1], r[5]) for r in samples], source_id=synth_diag.SOURCE_ID,
        high_thresh=52.0, clear_thresh=48.0, min_consecutive=2)
    cusum = analytics.detect_cusum_drift(trips, source_id=synth_diag.SOURCE_ID, baseline_days=7)
    _insert_anomalies(conn, hyst + cusum)

    return {
        "source": synth_diag.SOURCE_ID,
        "samples": len(samples),
        "events": len(events),
        "trips": len(trips),
        "pre_event_frames": len(data["pre_event_frames"]),
        "anomalies": len(hyst) + len(cusum),
        "sha256": sha,
    }


# ---------- catalogue, availability, rollups -------------------------------------------

def _load_catalogue(conn: sqlite3.Connection) -> None:
    conn.executemany("INSERT INTO signals VALUES (?,?,?,?,?)", _signal_rows())
    conn.executemany("INSERT INTO event_types VALUES (?,?,?)", _event_rows())
    synth_sig_missing = {"compressor_power_w": "no compressor channel in the synthetic generator"}
    mache_sig_missing = {"energy_kwh_100km": ENERGY_NOTE_MACHE}
    for s in cat.SIGNALS:
        note = synth_sig_missing.get(s.signal_id, "generated per trip minute")
        conn.execute("INSERT INTO signal_availability VALUES (?,?,?,?)",
                     (s.signal_id, SYNTH_SOURCE, 0 if s.signal_id in synth_sig_missing else 1, note))
        conn.execute("INSERT INTO signal_availability VALUES (?,?,?,?)",
                     (s.signal_id, synth_diag.SOURCE_ID, 1,
                      "generated per trip minute with cold-snap, drift and 1 Hz pre-event buffers"))
        for _, src, *_ in MACH_E_SEGMENTS:
            avail = 0 if s.signal_id in mache_sig_missing else 1
            conn.execute("INSERT INTO signal_availability VALUES (?,?,?,?)",
                         (s.signal_id, src, avail, mache_sig_missing.get(s.signal_id, "decoded from CAN")))
    event_avail = {
        "ADAS_DISENGAGE": (SYNTH_SOURCE, 1), "BATTERY_OVERHEAT_WARN": (SYNTH_SOURCE, 1),
        "CRUISE_STATE_CHANGE": (SYNTH_SOURCE, 0),
    }
    for e in cat.EVENTS:
        for _, src, *_ in MACH_E_SEGMENTS:
            conn.execute("INSERT INTO event_availability VALUES (?,?,?,?)",
                         (e.event_id, src, 1 if e.event_id == "CRUISE_STATE_CHANGE" else 0,
                          "decoded from the cruise state field" if e.event_id == "CRUISE_STATE_CHANGE"
                          else "not in the Mach-E recordings"))
        src, avail = event_avail.get(e.event_id, (SYNTH_SOURCE, 0))
        conn.execute("INSERT INTO event_availability VALUES (?,?,?,?)",
                     (e.event_id, src, avail,
                      "generated by bench/make_dataset.py" if avail else
                      "the synthetic generator emits no cruise events"))
        diag_avail = 0 if e.event_id == "CRUISE_STATE_CHANGE" else 1
        conn.execute("INSERT INTO event_availability VALUES (?,?,?,?)",
                     (e.event_id, synth_diag.SOURCE_ID, diag_avail,
                      "generated by demo/synth_diag.py" if diag_avail else
                      "the synthetic generator emits no cruise events"))


def _build_rollups(conn: sqlite3.Connection) -> int:
    total = 0
    for sig in cat.SIGNALS:
        col = sig.signal_id
        cur = conn.execute(
            f"INSERT INTO rollups_1min (source_id, minute_ts, signal_id, mean, n, min, max) "
            f"SELECT source_id, (ts / 60) * 60, ?, AVG({col}), COUNT({col}), MIN({col}), MAX({col}) "
            f"FROM samples WHERE {col} IS NOT NULL GROUP BY source_id, ts / 60",
            (col,))
        total += cur.rowcount
    return total


def build_store(out_path: str, mach_e_dir: str = DEFAULT_MACH_E, seed: int = 42,
                *, device_key: bytes | None = None) -> dict:
    """Create the demo store from scratch. Returns a summary of what was loaded."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    for suffix in ("", "-wal", "-shm"):
        if os.path.exists(out_path + suffix):
            os.remove(out_path + suffix)
    encrypted = device_key is not None or os.environ.get("VEHICLEGPT_DB_ENCRYPT") == "1"
    conn = _sync_writer(out_path, device_key=device_key)
    try:
        conn.executescript(SCHEMA)
        with conn:  # one transaction, one writer
            # sources first: samples, events and availability all reference them
            synth = _load_synthetic(conn, seed)
            mache = _load_mach_e(conn, mach_e_dir)
            diag = _load_diag_fleet(conn)
            _load_catalogue(conn)
            rollups = _build_rollups(conn)
            _populate_derived_analytics(conn, SYNTH_SOURCE, pre_event_window_s=1800)
            for _, src, *_ in MACH_E_SEGMENTS:
                _populate_derived_analytics(conn, src, pre_event_window_s=60)
    finally:
        conn.close()
    return {"db": out_path, "synthetic": synth, "mach_e": mache, "ev_diag": diag,
            "rollup_rows": rollups, "journal_mode": "wal", "synchronous": "FULL",
            "encrypted": encrypted}


# ---------- read-only access with budgets -----------------------------------------

class BudgetError(RuntimeError):
    """Raised when a read exceeds its row or execution-time budget."""


class Reader:
    """Read-only connection. ``max_rows`` bounds fetched rows; ``max_ms`` bounds execution."""

    def __init__(self, path: str, max_rows: int = 200_000, max_ms: int = 500,
                 *, device_key: bytes | None = None):
        self.path = os.path.abspath(path)
        self.max_rows = max_rows
        self.max_ms = max_ms
        self.conn = _priv_db.connect(self.path, device_key=device_key, readonly=True)
        try:
            self.conn.execute("PRAGMA query_only=ON")
            # Force page-1 read so an encrypted store opened without the key fails immediately.
            self.conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
        except Exception:
            self.conn.close()
            raise
        self._deadline = None
        self._timed_out = False

    def _progress(self):
        if self._deadline is not None and time.monotonic() > self._deadline:
            self._timed_out = True
            return 1  # non-zero aborts the statement
        return 0

    def fetchall(self, sql: str, params: tuple = ()) -> list[tuple]:
        self._timed_out = False
        self._deadline = time.monotonic() + self.max_ms / 1000.0
        self.conn.set_progress_handler(self._progress, 10_000)
        try:
            cur = self.conn.execute(sql, params)
            rows = cur.fetchmany(self.max_rows + 1)
        except Exception as exc:
            if self._timed_out and (isinstance(exc, sqlite3.OperationalError) or type(exc).__name__ == "OperationalError"):
                raise BudgetError(f"time budget of {self.max_ms} ms exceeded") from exc
            raise
        finally:
            self.conn.set_progress_handler(None, 0)
            self._deadline = None
        if len(rows) > self.max_rows:
            raise BudgetError(f"row budget of {self.max_rows} exceeded")
        return rows

    def close(self):
        self.conn.close()


# ---------- disk-full / storage-degraded write paths (R2 Part A) ------------------
#
# Error-handling and disk-full paths only: the schema, the bulk builder above and every
# query result are untouched. The runtime ingest path can adopt ``ResilientWriter`` around
# its connection; on SQLITE_FULL / ENOSPC it runs emergency retention (demo.degraded.py:
# purge the oldest raw-tier rows, keep rollups and the audit log), retries the write once,
# and on a second failure switches the store to DEGRADED_READONLY, where new raw frames
# are dropped and counted (``dropped_frames``) while reads keep being served.

class StorageDegradedError(RuntimeError):
    """The store is DEGRADED_READONLY: this write was refused (non-raw tier)."""


class ResilientWriter:
    """Write wrapper that survives a full disk: purge -> retry once -> degrade.

    - ``write(sql, params, raw_tier=True)`` returns the rowcount, or ``None`` when the
      raw frame was dropped because the store is DEGRADED_READONLY.
    - Non-raw-tier writes in DEGRADED_READONLY raise :class:`StorageDegradedError`
      (never silently dropped).
    - Any error that is not SQLITE_FULL / ENOSPC surfaces unchanged: no purge, no retry,
      no state change.
    - Rollups and all reads keep working in every state; the caller (ingest) keeps running.
    """

    def __init__(self, conn, monitor=None):
        from . import degraded
        self.conn = conn
        self.monitor = monitor if monitor is not None else degraded.default_monitor()
        self._deg = degraded

    def _recover_if_possible(self) -> None:
        if self.monitor.state == self._deg.DEGRADED_READONLY:
            self.monitor.maybe_recover(self.conn)

    def write(self, sql: str, params: tuple = (), *, raw_tier: bool = True):
        """Execute one write with the disk-full policy. Returns rowcount, or None if dropped."""
        self._recover_if_possible()
        if self.monitor.state == self._deg.DEGRADED_READONLY:
            if raw_tier:
                self.monitor.record_dropped()
                return None
            raise StorageDegradedError(
                f"store is DEGRADED_READONLY since {self.monitor.status()['degraded_since']}; "
                "non-raw write refused")
        try:
            with self.conn:
                cur = self.conn.execute(sql, params)
                rowcount = cur.rowcount
        except Exception as exc:
            if not self._deg.is_disk_full_error(exc):
                raise
            self.monitor.note_write_error(exc)
            # OK -> PURGING: emergency retention in bounded batches, then retry once.
            self.monitor.begin_purge()
            self.monitor.note_purged(
                self._deg.purge_oldest_raw(
                    self.conn, batch_rows=self.monitor.purge_batch_rows,
                    max_batches=self.monitor.max_purge_batches))
            self.monitor.note_retry()
            try:
                with self.conn:
                    cur = self.conn.execute(sql, params)
                    rowcount = cur.rowcount
            except Exception as exc2:
                if not self._deg.is_disk_full_error(exc2):
                    raise
                # PURGING -> DEGRADED_READONLY: rollups keep being served, raw frames drop.
                self.monitor.enter_degraded(exc2)
                if raw_tier:
                    self.monitor.record_dropped()
                    return None
                raise StorageDegradedError(f"disk still full after purge+retry: {exc2}") from exc2
            self.monitor.note_recovered()  # PURGING -> OK
            return rowcount
        return rowcount

    def write_many(self, sql: str, rows, *, raw_tier: bool = True):
        """Execute a batch write with the disk-full policy. Returns rowcount, or None if dropped."""
        rows_list = list(rows)
        if not rows_list:
            return 0
        self._recover_if_possible()
        if self.monitor.state == self._deg.DEGRADED_READONLY:
            if raw_tier:
                self.monitor.record_dropped(len(rows_list))
                return None
            raise StorageDegradedError(
                f"store is DEGRADED_READONLY since {self.monitor.status()['degraded_since']}; "
                "non-raw write refused")
        try:
            with self.conn:
                cur = self.conn.executemany(sql, rows_list)
                rowcount = cur.rowcount if cur.rowcount >= 0 else len(rows_list)
        except Exception as exc:
            if not self._deg.is_disk_full_error(exc):
                raise
            self.monitor.note_write_error(exc)
            self.monitor.begin_purge()
            self.monitor.note_purged(
                self._deg.purge_oldest_raw(
                    self.conn, batch_rows=self.monitor.purge_batch_rows,
                    max_batches=self.monitor.max_purge_batches))
            self.monitor.note_retry()
            try:
                with self.conn:
                    cur = self.conn.executemany(sql, rows_list)
                    rowcount = cur.rowcount if cur.rowcount >= 0 else len(rows_list)
            except Exception as exc2:
                if not self._deg.is_disk_full_error(exc2):
                    raise
                self.monitor.enter_degraded(exc2)
                if raw_tier:
                    self.monitor.record_dropped(len(rows_list))
                    return None
                raise StorageDegradedError(f"disk still full after purge+retry: {exc2}") from exc2
            self.monitor.note_recovered()
            return rowcount
        return rowcount

    def status(self) -> dict:
        return self.monitor.status()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=DEFAULT_DB)
    ap.add_argument("--mach-e", default=DEFAULT_MACH_E)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    summary = build_store(args.out, args.mach_e, args.seed)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
