"""Live receive-only CAN -> SQLite bridge: rolling window in the demo store schema.

Status (honest split):
  BUILT and unit-tested: the bridge (decode, signal mapping, plausibility, batched upserts into
    ``samples``, rolling retention pruning, malformed-frame accounting), the replay frame source, and
    the read-only guarantee (no transmit call exists in this module; a test scans the AST).
  BUILT, NOT EXERCISED ON A BUS: SocketCanRxSource, the Linux SocketCAN reader. It needs Linux and a
    vcan0 or can0 interface, neither of which exists on the macOS development machine. Its tests skip.
  NOT BUILT: a live reader in demo/pipeline.py or demo/store.py readers. The demo still answers from
    the static 21-day snapshot; the bridge writes its own database file (see ``--db``).

Read-only: the module never transmits. The receive socket has no send method, the AST test forbids
send/sendto/sendall/sendmsg/sendmmsg calls here, and listen-only mode on the physical interface
(``ip link set can0 type can bitrate 500000 listen-only on``, root, run by the operator) is the
kernel-level control. The receive design (kernel CAN_RAW_FILTER allow-list, CAN-FD enabled, no
transmit path) follows ingest/rx_only.py on the UNMERGED branch origin/feat/stream-b-hil-can-a55-human
(Stream B). That file was not imported; this module is an independent implementation.

Data path:  frame source -> decoder (ingest/can_fd.py CanFdAdapter by default, a DBC-driven
decoder) -> SignalMap (VSS path -> samples column, plausibility bounds) -> per-second buckets ->
batched upserts into ``samples`` under one live ``sources`` row -> retention prune by store clock.

Store clock: the demo store uses naive-UTC epoch seconds (demo/catalogue.py BASE_TS), so the
bridge timestamps with ``time.time()`` truncated to whole seconds, which is the same clock.

Run (Linux only, operator-owned bus):
    python3 -m ingest.live_can_bridge --iface can0 --db live.sqlite --retention 3600
    python3 -m ingest.live_can_bridge --replay ingest/data/sample_timeline_30s.jsonl --db live.sqlite  # no bus
"""
from __future__ import annotations

import argparse
import hashlib
import json
import socket
import sqlite3
import struct
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Protocol

from demo import catalogue as cat
from demo import store as store_mod

from .base import IngestError, Normalised
from .can_fd import CanFdAdapter
from .socketcan import CAN_RAW_FD_FRAMES, SOL_CAN_RAW, FD, unpack_frame

CAN_RAW = 1
CAN_RAW_FILTER = 1
CAN_EFF_MASK = 0x1FFFFFFF
CAN_SFF_MASK = 0x000007FF
MAX_FRAME_BYTES = FD.size               # 72: the largest SocketCAN struct we read

# Plausibility bounds per demo signal. Values outside are counted and dropped, never stored.
PLAUSIBLE = {
    "speed_kmh": (0.0, 250.0),
    "soc_pct": (0.0, 100.0),
    "battery_temp_c": (-40.0, 90.0),
    "energy_kwh_100km": (0.0, 120.0),
    "range_km": (0.0, 1000.0),
    "compressor_power_w": (0.0, 20000.0),
}
SAMPLE_COLUMNS = tuple(s.signal_id for s in cat.SIGNALS)


@dataclass(frozen=True)
class SignalEntry:
    column: str                     # a column of demo.store's samples table
    lo: float
    hi: float


@dataclass(frozen=True)
class SignalMap:
    """Explicit mapping: VSS path -> samples column with plausibility bounds."""
    entries: dict                   # vss_path -> SignalEntry

    @classmethod
    def from_catalogue(cls) -> "SignalMap":
        entries = {}
        for s in cat.SIGNALS:
            lo, hi = PLAUSIBLE[s.signal_id]
            entries[s.vss_path] = SignalEntry(s.signal_id, lo, hi)
        return cls(entries)

    def lookup(self, vss_path: str) -> SignalEntry | None:
        return self.entries.get(vss_path)


@dataclass
class BridgeStats:
    frames_seen: int = 0
    frames_decoded: int = 0         # frames that yielded at least one accepted value
    values_accepted: int = 0
    malformed: int = 0              # wrong length, bad FD length, or a DBC decode error
    unmapped: int = 0               # decoded, but no samples column for it
    implausible: int = 0            # decoded and mapped, but outside the bounds
    batches: int = 0
    rows_written: int = 0
    rows_pruned: int = 0
    source_error: str = ""

    def to_dict(self) -> dict:
        return dict(self.__dict__)


RawFrame = tuple                    # (ts: float | None, raw: bytes)
Decoder = Callable[[bytes, float], Iterable[Normalised]]


class FrameSource(Protocol):
    def frames(self) -> Iterator[RawFrame]: ...
    def close(self) -> None: ...


class ReplayFrameSource:
    """Frames from memory or a list of recorded (ts, raw) pairs. Used by tests and by --replay."""

    def __init__(self, items: Iterable):
        self._items = items

    def frames(self) -> Iterator:
        for item in self._items:
            if isinstance(item, (bytes, bytearray)):
                yield (None, bytes(item))
            else:
                ts, raw = item
                yield (None if ts is None else float(ts), bytes(raw))

    def close(self) -> None:
        return None


class SocketCanRxSource:
    """Receive-only SocketCAN source. Linux only. Deliberately has no send method.

    On a platform without AF_CAN (macOS), construction raises OSError. The tests skip that path.
    """

    def __init__(self, iface: str = "can0", *, allowed_ids: Iterable[int] | None = None,
                 timeout_s: float = 0.5, clock: Callable[[], float] = time.time):
        if not hasattr(socket, "AF_CAN"):
            raise OSError("SocketCAN is not available on this platform (needs Linux)")
        self._clock = clock
        self._sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, CAN_RAW)
        try:
            self._sock.setsockopt(SOL_CAN_RAW, CAN_RAW_FD_FRAMES, 1)
        except OSError:
            pass                    # the interface may be classic-only; FD frames are then not received
        if allowed_ids is not None:
            packed = b"".join(
                struct.pack("=II", cid & CAN_EFF_MASK, CAN_EFF_MASK if cid > CAN_SFF_MASK else CAN_SFF_MASK)
                for cid in allowed_ids)
            if packed:
                self._sock.setsockopt(SOL_CAN_RAW, CAN_RAW_FILTER, packed)
        self._sock.settimeout(timeout_s)
        try:
            self._sock.bind((iface,))
        except OSError:
            self._sock.close()
            raise

    def frames(self) -> Iterator:
        """Yields (ts, raw) per frame, and None on each receive timeout (a heartbeat, so the bridge can
        check its stop condition on a quiet bus)."""
        while True:
            try:
                raw = self._sock.recv(MAX_FRAME_BYTES)
            except TimeoutError:
                yield None
                continue
            if not raw:
                return
            yield (self._clock(), raw)

    def close(self) -> None:
        self._sock.close()


def default_decoder() -> Decoder:
    """The repository's CAN-FD decoder (ingest/can_fd.py, DBC in ingest/dbc/bms_fd.dbc)."""
    return CanFdAdapter().decode


def _live_source_id(iface_label: str) -> str:
    return f"live-can-{iface_label}"


class LiveCanBridge:
    def __init__(self, conn: sqlite3.Connection, source: FrameSource, *, iface_label: str = "can0",
                 decoder: Decoder | None = None, signal_map: SignalMap | None = None,
                 batch_size: int = 64, retention_s: float = 3600.0,
                 clock: Callable[[], float] = time.time):
        if retention_s <= 0:
            raise ValueError("retention_s must be positive")
        self._conn = conn
        self._source = source
        self._decode = decoder or default_decoder()
        self._map = signal_map or SignalMap.from_catalogue()
        self.batch_size = max(1, int(batch_size))
        self.retention_s = float(retention_s)
        self._clock = clock
        self.source_id = _live_source_id(iface_label)
        self.stats = BridgeStats()
        self._pending: dict[int, dict[str, float]] = {}
        self._ensure_schema(iface_label)

    # --- schema
    def _ensure_schema(self, iface_label: str) -> None:
        has = self._conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='sources'").fetchone()
        if has is None:
            self._conn.executescript(store_mod.SCHEMA)
        now = int(self._clock())
        digest = hashlib.sha256(f"live-can:{iface_label}".encode()).hexdigest()
        self._conn.execute(
            "INSERT OR IGNORE INTO sources (id, vehicle_id, kind, name, licence, revision, sha256, decoder, "
            "cadence_s, logged_from, logged_to, has_mode, notes) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (self.source_id, "live-can", "recorded", f"live CAN bus {iface_label} (receive-only)",
             "operator-owned bus, not a dataset", "live", digest, "ingest/can_fd.py VSS_MAP",
             1, now, now, 0,
             "rolling live window; not part of the 21-day snapshot; no rollups are maintained for it"))
        self._conn.commit()

    # --- ingest
    def ingest(self, ts: float | None, raw: bytes) -> int:
        """Decode one wire frame. Returns the number of values accepted. Never raises for bad input."""
        self.stats.frames_seen += 1
        when = float(ts) if ts is not None else float(self._clock())
        try:
            unpack_frame(raw)                       # wrong struct size raises ValueError
            normalised = list(self._decode(raw, when))
        except (IngestError, ValueError, struct.error):
            self.stats.malformed += 1
            return 0
        accepted = 0
        for item in normalised:
            entry = self._map.lookup(item.name)
            if entry is None:
                self.stats.unmapped += 1
                continue
            value = float(item.value)
            if not (entry.lo <= value <= entry.hi):
                self.stats.implausible += 1
                continue
            bucket = int(item.ts)
            self._pending.setdefault(bucket, {})[entry.column] = value
            accepted += 1
        if accepted:
            self.stats.frames_decoded += 1
            self.stats.values_accepted += accepted
        if len(self._pending) >= self.batch_size:
            self.flush()
        return accepted

    def flush(self) -> int:
        """Write the pending per-second rows as upserts. Columns not in a frame keep their value."""
        if not self._pending:
            return 0
        cols = SAMPLE_COLUMNS
        assignments = ", ".join(f"{c}=COALESCE(excluded.{c}, samples.{c})" for c in cols)
        sql = (f"INSERT INTO samples (source_id, ts, {', '.join(cols)}) VALUES (?, ?, {', '.join('?' * len(cols))}) "
               f"ON CONFLICT(source_id, ts) DO UPDATE SET {assignments}")
        rows = [(self.source_id, ts, *[bucket.get(c) for c in cols]) for ts, bucket in sorted(self._pending.items())]
        with self._conn:
            self._conn.executemany(sql, rows)
            self._conn.execute("UPDATE sources SET logged_to = MAX(logged_to, ?), "
                               "logged_from = MIN(logged_from, ?) WHERE id = ?",
                               (max(r[1] for r in rows), min(r[1] for r in rows), self.source_id))
        self._pending.clear()
        self.stats.batches += 1
        self.stats.rows_written += len(rows)
        return len(rows)

    # --- retention
    def prune(self, now: float | None = None) -> int:
        """Delete live rows older than the retention window, measured from ``now`` (store clock)."""
        cutoff = int((float(now) if now is not None else float(self._clock())) - self.retention_s)
        with self._conn:
            cur = self._conn.execute("DELETE FROM samples WHERE source_id = ? AND ts < ?", (self.source_id, cutoff))
        removed = cur.rowcount or 0
        self.stats.rows_pruned += removed
        return removed

    # --- run
    def run(self, max_frames: int | None = None, stop: Callable[[], bool] | None = None) -> BridgeStats:
        try:
            for item in self._source.frames():
                if max_frames is not None and self.stats.frames_seen >= max_frames:
                    break
                if stop is not None and stop():
                    break
                if item is None:                    # heartbeat from a quiet bus
                    continue
                ts, raw = item
                self.ingest(ts, raw)
        except OSError as exc:                      # the bus went away: keep what we have, report it
            self.stats.source_error = f"{type(exc).__name__}: {exc}"
        finally:
            self.flush()
            self.prune()
        return self.stats


# ---------- command line ------------------------------------------------------------------

def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Receive-only CAN -> SQLite bridge (no transmit path)")
    ap.add_argument("--db", required=True, help="SQLite database (created with the demo store schema)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--iface", help="SocketCAN interface, Linux only (e.g. can0 or vcan0)")
    src.add_argument("--replay", help="JSONL of {\"ts\": float, \"hex\": \"...\"} frames (no bus needed)")
    ap.add_argument("--retention", type=float, default=3600.0, help="rolling window in seconds")
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args(argv)

    conn = sqlite3.connect(args.db, timeout=30.0)
    try:
        if args.iface:
            ad = CanFdAdapter()
            source = SocketCanRxSource(args.iface, allowed_ids=ad.messages.keys())
            label = args.iface
        else:
            items = []
            with open(args.replay, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        obj = json.loads(line)
                        items.append((obj.get("ts"), bytes.fromhex(obj["hex"])))
            source = ReplayFrameSource(items)
            label = "replay"
        bridge = LiveCanBridge(conn, source, iface_label=label, retention_s=args.retention)
        stats = bridge.run(max_frames=args.max_frames)
        source.close()
    finally:
        conn.close()
    print(json.dumps(stats.to_dict(), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
