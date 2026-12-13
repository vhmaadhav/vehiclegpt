"""Write normalised records into the existing VehicleGPT store (demo/store.py schema).

Routing rules:
- signals (name is a dotted VSS path) -> table ingest_signals (new, created IF NOT EXISTS)
  with columns source_id, ts, vss_path, value, unit, source_protocol, raw_ref;
- events (UPPER_SNAKE names) -> the existing events table, with its ts as whole seconds and
  detail as JSON {"value", "unit", "raw_ref", "ts"} so no precision is lost.

Schema migration (safe on an existing store): events gets a source_protocol column via
ALTER TABLE ADD COLUMN ... NOT NULL DEFAULT 'legacy'. Rows written before the migration are
tagged 'legacy'. Existing readers select named columns, so they are unaffected.

Each protocol gets one source row, id "ingest-<protocol>", kind 'synthetic' (the replay
generates the data; it is not a recording of a vehicle). Events and signals reference it.
Writes run in one transaction per batch: the writer is the only process that writes.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import sqlite3
from dataclasses import dataclass
from typing import Iterable

from privacy import keys as _keys
from privacy import pseudonym as _pseudonym

from demo import degraded as _degraded
from demo import store as _demo_store
from demo.catalogue import BASE_TS  # store clock: 2026-10-01 00:00:00 UTC

from .base import Normalised

INGEST_SCHEMA = """
CREATE TABLE IF NOT EXISTS ingest_signals (
    id INTEGER PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources(id),
    ts REAL NOT NULL,
    vss_path TEXT NOT NULL,
    value REAL NOT NULL,
    unit TEXT NOT NULL,
    source_protocol TEXT NOT NULL,
    raw_ref TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ingest_signals_path_ts ON ingest_signals (vss_path, ts);
CREATE UNIQUE INDEX IF NOT EXISTS ingest_signals_dedup ON ingest_signals (source_id, vss_path, ts);
CREATE TABLE IF NOT EXISTS ingest_rollups_1min (
    source_id TEXT NOT NULL,
    vss_path TEXT NOT NULL,
    bucket_ts INTEGER NOT NULL,
    unit TEXT NOT NULL,
    source_protocol TEXT NOT NULL,
    mean_val REAL NOT NULL,
    min_val REAL NOT NULL,
    max_val REAL NOT NULL,
    sample_count INTEGER NOT NULL,
    PRIMARY KEY (source_id, vss_path, bucket_ts)
);
CREATE INDEX IF NOT EXISTS ingest_rollups_path_ts ON ingest_rollups_1min (vss_path, bucket_ts);
"""

EVENT_TYPE_LABELS = {
    "DTC_REPORTED": ("DTC reported", "a diagnostic trouble code reported by UDS 0x19 0x02"),
    "DTC_CONFIRMED": ("DTC confirmed", "a diagnostic trouble code with confirmedDTC set"),
    "DTC_SNAPSHOT": ("DTC snapshot", "a freeze-frame snapshot for a DTC (UDS 0x19 0x04)"),
    "UDS_NEGATIVE_RESPONSE": ("UDS negative response", "an ECU negative response (0x7F)"),
    "SOMEIP_SERVICE_UP": ("SOME/IP service up", "a SOME/IP service offer seen on the network"),
    "SOMEIP_SERVICE_DOWN": ("SOME/IP service down", "a StopOffer or an expired offer TTL"),
    "GEAR_CHANGE": ("gear change", "a VHAL gear selection"),
    "QNX_WARNING": ("QNX warning", "a QNX log line at WARN severity"),
    "QNX_ERROR": ("QNX error", "a QNX log line at ERR or CRITICAL severity"),
    "ADAS_DISENGAGE": ("ADAS driver takeovers", "the driver took back control from an ADAS feature"),
    "ADAS_TAKEOVER_REQUEST": ("ADAS takeover request", "the ADAS asked the driver to take over"),
    "AEB_ACTIVATION": ("AEB activation", "automatic emergency braking activated"),
    "CAMERA_TRIGGER": ("camera trigger", "event-triggered camera metadata (no image data)"),
}


@dataclass
class WriteStats:
    signals: int = 0
    events: int = 0
    skipped_non_numeric: int = 0

    def add(self, other: "WriteStats") -> None:
        self.signals += other.signals
        self.events += other.events
        self.skipped_non_numeric += other.skipped_non_numeric


def source_id_for(protocol: str) -> str:
    return f"ingest-{protocol}"


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Idempotent migration. Requires the base store schema (demo/store.py) to exist."""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='events'").fetchone() is None:
        raise RuntimeError("the base store schema is missing; run demo.store first")
    cols = {row[1] for row in conn.execute("PRAGMA table_info(events)")}
    with conn:
        if "source_protocol" not in cols:
            conn.execute("ALTER TABLE events ADD COLUMN source_protocol TEXT NOT NULL DEFAULT 'legacy'")
        for stmt in INGEST_SCHEMA.split(";"):
            s = stmt.strip()
            if not s:
                continue
            if "UNIQUE INDEX" in s and "ingest_signals_dedup" in s:
                # Safely migrate older stores that may already hold duplicate (source_id, vss_path, ts) rows.
                conn.execute(
                    "DELETE FROM ingest_signals WHERE id NOT IN ("
                    "SELECT MIN(id) FROM ingest_signals GROUP BY source_id, vss_path, ts)"
                )
            conn.execute(s)
        for event_id, (label, desc) in EVENT_TYPE_LABELS.items():
            conn.execute("INSERT OR IGNORE INTO event_types (event_id, label, description) VALUES (?,?,?)",
                         (event_id, label, desc))


DEFAULT_VEHICLE_ID = "INGEST-SIM-01"


# PRIVACY HOOK. When VEHICLEGPT_VIN is set, the store only ever holds the pseudonym of that VIN
# (HMAC-SHA256 under the device key, privacy/pseudonym.py), and VIN-shaped text in raw_ref or
# values is scrubbed before it is written. With the variable unset, behaviour is unchanged.
@functools.lru_cache(maxsize=1)
def _device_key() -> bytes:
    return _keys.load_or_create(os.environ.get("VEHICLEGPT_DEVICE_KEY"))


def default_vehicle_id() -> str:
    vin = os.environ.get("VEHICLEGPT_VIN")
    if not vin:
        return DEFAULT_VEHICLE_ID
    return _pseudonym.pseudonymise_vin(vin, _device_key())


def _scrubber():
    if not os.environ.get("VEHICLEGPT_VIN"):
        return None
    key = _device_key()
    return lambda text: _pseudonym.scrub_text(text, key)


def register_sources(conn: sqlite3.Connection, protocols: Iterable[str], vehicle_id: str | None = None) -> None:
    vid = vehicle_id or default_vehicle_id()
    with conn:
        for proto in protocols:
            sid = source_id_for(proto)
            conn.execute(
                "INSERT OR IGNORE INTO sources (id, vehicle_id, kind, name, licence, revision, sha256, "
                "decoder, cadence_s, logged_from, logged_to, has_mode, notes) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (sid, vid, "synthetic", f"Ingest replay: {proto}",
                 "Project-generated test data", "ingest r2",
                 hashlib.sha256(sid.encode()).hexdigest(), f"ingest/{proto}.py", 0,
                 BASE_TS, BASE_TS, 0,
                 "Written by ingest/router.py from a timeline replay; not a vehicle recording."))


def write(conn: sqlite3.Connection, records: Iterable[Normalised], *, monitor=None) -> WriteStats:
    """Write one batch in a single transaction via ResilientWriter.

    Non-numeric signal values are skipped and counted. Disk-full errors trigger
    emergency raw-tier retention and degrade to read-only without crashing ingest.
    """
    stats = WriteStats()
    sig_rows, evt_rows = [], []
    scrub = _scrubber()
    for rec in records:
        sid = source_id_for(rec.source_protocol)
        raw_ref = rec.raw_ref
        value = rec.value
        if scrub is not None:
            raw_ref = scrub(raw_ref)
            if isinstance(value, str):
                value = scrub(value)
        if rec.is_signal:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                stats.skipped_non_numeric += 1
                continue
            sig_rows.append((sid, rec.ts, rec.name, float(value), rec.unit,
                             rec.source_protocol, raw_ref))
        else:
            detail = json.dumps({"value": value, "unit": rec.unit, "raw_ref": raw_ref,
                                 "ts": rec.ts}, sort_keys=True)
            evt_rows.append((int(rec.ts), rec.name, sid, detail, rec.source_protocol))
    sig_sql = ("INSERT INTO ingest_signals "
               "(source_id, ts, vss_path, value, unit, source_protocol, raw_ref) "
               "VALUES (?,?,?,?,?,?,?) ON CONFLICT(source_id, vss_path, ts) DO NOTHING")
    evt_sql = "INSERT INTO events (ts, type, source_id, detail, source_protocol) VALUES (?,?,?,?,?)"
    writer = _demo_store.ResilientWriter(conn, monitor=monitor)
    if writer.monitor.state == _degraded.DEGRADED_READONLY:
        writer.monitor.recovery_tick(conn)
    if sig_rows:
        try:
            written = writer.write_many(sig_sql, sig_rows, raw_tier=True)
            if written is not None:
                stats.signals = written
        except (sqlite3.Error, _demo_store.StorageDegradedError):
            for row in sig_rows:
                try:
                    n = writer.write(sig_sql, row, raw_tier=True)
                    if n is not None:
                        stats.signals += max(0, n)
                except (sqlite3.Error, _demo_store.StorageDegradedError):
                    stats.skipped_non_numeric += 1
    if evt_rows:
        try:
            written = writer.write_many(evt_sql, evt_rows, raw_tier=False)
            stats.events = written if written is not None else 0
        except (sqlite3.Error, _demo_store.StorageDegradedError):
            for row in evt_rows:
                try:
                    n = writer.write(evt_sql, row, raw_tier=False)
                    if n is not None:
                        stats.events += 1
                except (sqlite3.Error, _demo_store.StorageDegradedError):
                    stats.skipped_non_numeric += 1
    return stats
