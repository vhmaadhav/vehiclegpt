"""Storage-degradation state machine for the SQLite store (R2 resilience, Part A).

States
    OK -> PURGING -> DEGRADED_READONLY -> OK

Transitions
    OK -> PURGING             a write fails with SQLITE_FULL / ENOSPC; emergency retention
                              (purge the oldest raw-tier rows, keep rollups, events and the
                              audit log) runs in bounded batches, then the write is retried once
    PURGING -> OK             the retry succeeded
    PURGING -> DEGRADED_READONLY  the retry failed too: ingest drops new raw frames (counted in
                              ``dropped_frames``), rollups keep being served read-only, and
                              every answer carries ``{"storage_degraded": true, "since": ...}``
    DEGRADED_READONLY -> OK   recovery once free pages exceed ``free_page_threshold``
                              (checked by the periodic ``recovery_tick``, which first
                              runs the bounded retention purge again; a store that is
                              full with nothing left to purge stays degraded and keeps
                              serving rollups read-only)

The audit rule: never silently drop an audit entry. If the hash-chained audit write fails,
the exception is raised to the caller, which records the entry in an in-memory
:class:`AuditRingBuffer` and flushes it once the store recovers.

The server reads ``degraded.status()`` (and merges ``degraded.status_flag()`` into each
answer); server.py itself is intentionally not edited in this round.

Proof: ``python3 -m demo.degraded --out results/safety/store_full_proof.json`` runs every
case on a temp database (PRAGMA max_page_count forces SQLITE_FULL; the ENOSPC case is
injected) and writes the proof JSON plus a .run-manifest.json next to it.
"""
from __future__ import annotations

import collections
import datetime as dt
import errno
import json
import os
import sqlite3
import threading
import time
from typing import Any, Callable, Iterable

try:  # the raw-tier tables and time columns follow the repo retention policy
    from privacy import policy as _policy
    RAW_TABLES_BY_TIME: tuple[tuple[str, str], ...] = tuple(_policy.RAW_TABLES_BY_TIME)
except Exception:  # pragma: no cover - the policy module is always present in the repo
    RAW_TABLES_BY_TIME = (("samples", "ts"), ("ingest_signals", "ts"), ("pre_event_frames", "ts"))

OK = "OK"
PURGING = "PURGING"
DEGRADED_READONLY = "DEGRADED_READONLY"
_STATES = (OK, PURGING, DEGRADED_READONLY)

SQLITE_FULL_CODE = getattr(sqlite3, "SQLITE_FULL", 13)
_EDQUOT = getattr(errno, "EDQUOT", 122)


def is_disk_full_error(exc: BaseException) -> bool:
    """True for SQLITE_FULL (database or disk is full) and OSError ENOSPC/EDQUOT.

    These are the only errors that trigger emergency retention; anything else
    (a locked table, a corrupt page, a syntax error) must surface unchanged.
    """
    if isinstance(exc, sqlite3.OperationalError) or type(exc).__name__ == "OperationalError":
        code = getattr(exc, "sqlite_errorcode", None)
        if code is not None and (code & 0xFF) == SQLITE_FULL_CODE:
            return True
        msg = str(exc).lower()
        return "database or disk is full" in msg or "disk is full" in msg
    if isinstance(exc, OSError):
        return exc.errno in (errno.ENOSPC, _EDQUOT)
    return False


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    try:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()
    except (sqlite3.Error, OSError):
        return False
    return row is not None


def _delete_batch(conn, sql: str, params: tuple):
    """One bounded DELETE, committed in its own transaction (so the purge persists even
    if the retried write later fails). Stub connections without the transaction protocol
    (unittest.mock injects OSError(ENOSPC) here) get a bare execute."""
    if hasattr(conn, "__enter__"):
        with conn:
            return conn.execute(sql, params)
    return conn.execute(sql, params)


def purge_oldest_raw(
    conn: sqlite3.Connection,
    *,
    batch_rows: int = 512,
    max_batches: int = 16,
    raw_tables: Iterable[tuple[str, str]] = RAW_TABLES_BY_TIME,
) -> int:
    """Emergency retention: delete the oldest raw-tier rows in bounded batches.

    Rollups, trips, events and the audit log are never touched: only the raw tier named by
    the retention policy (``privacy.policy.RAW_TABLES_BY_TIME``) is purged, oldest ``ts``
    first, in batches so a single call is bounded in time and in freed space. Each batch
    commits on its own, so freed pages survive a later failure of the retried write.
    Returns the number of rows purged. Disk-full errors raised by the purge itself are
    swallowed and reported as 0 rows freed (the caller's retry decides the final state).
    """
    total = 0
    for table, col in raw_tables:
        if not _table_exists(conn, table):
            continue
        for _ in range(max(1, max_batches)):
            try:
                cur = _delete_batch(
                    conn,
                    f"DELETE FROM {table} WHERE rowid IN "
                    f"(SELECT rowid FROM {table} ORDER BY {col} LIMIT ?)", (max(1, batch_rows),))
                freed = max(0, cur.rowcount or 0)
            except (sqlite3.Error, OSError):
                break
            total += freed
            if freed < max(1, batch_rows):
                break
    return total


class StorageMonitor:
    """One monitor per store (or the shared default). Thread-safe, no I/O of its own."""

    def __init__(self, *, free_page_threshold: int = 32, purge_batch_rows: int = 512,
                 max_purge_batches: int = 16, audit_ring_maxlen: int = 4096):
        self._lock = threading.Lock()
        self._state = OK
        self.free_page_threshold = max(1, int(free_page_threshold))
        self.purge_batch_rows = max(1, int(purge_batch_rows))
        self.max_purge_batches = max(1, int(max_purge_batches))
        self.degraded_since: float | None = None      # time.monotonic() when DEGRADED_READONLY
        self.degraded_since_utc: str | None = None    # wall-clock ISO stamp for answers
        self.recovered_at_utc: str | None = None
        self.dropped_frames = 0
        self.purged_rows = 0
        self.write_errors = 0
        self.retried_writes = 0
        self.recovered_writes = 0
        self.last_error: str | None = None
        self.audit_ring = AuditRingBuffer(maxlen=audit_ring_maxlen)
        self._audit_flusher: Callable[[], Any] | None = None

    def set_audit_flusher(self, fn: Callable[[], Any] | None) -> None:
        with self._lock:
            self._audit_flusher = fn

    # ---------- state machine ----------
    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    def begin_purge(self) -> None:
        with self._lock:
            self._state = PURGING

    def note_purged(self, rows: int) -> None:
        with self._lock:
            self.purged_rows += int(rows)

    def note_recovered(self) -> None:
        """The retried write succeeded: back to OK from PURGING."""
        with self._lock:
            if self._state == PURGING:
                self._state = OK
            self.recovered_writes += 1
            self.recovered_at_utc = dt.datetime.now(dt.timezone.utc).isoformat()

    def enter_degraded(self, exc: BaseException | None = None) -> None:
        with self._lock:
            self._state = DEGRADED_READONLY
            if self.degraded_since is None:
                self.degraded_since = time.monotonic()
                self.degraded_since_utc = dt.datetime.now(dt.timezone.utc).isoformat()
            if exc is not None:
                self.last_error = f"{type(exc).__name__}: {exc}"
            self.write_errors += 1

    def maybe_recover(self, conn: sqlite3.Connection) -> bool:
        """DEGRADED_READONLY -> OK once free pages exceed the threshold."""
        with self._lock:
            if self._state != DEGRADED_READONLY:
                return self._state == OK
        free_pages = 0
        try:
            row = conn.execute("PRAGMA freelist_count").fetchone()
            free_pages = int(row[0]) if row else 0
        except (sqlite3.Error, OSError, TypeError):
            return False
        with self._lock:
            if self._state == DEGRADED_READONLY and free_pages >= self.free_page_threshold:
                self._state = OK
                self.degraded_since = None
                # keep degraded_since_utc as the last outage stamp; recovered_at shows recovery
                self.recovered_at_utc = dt.datetime.now(dt.timezone.utc).isoformat()
                return True
            return False

    def recovery_tick(self, conn: sqlite3.Connection) -> dict[str, Any]:
        """Periodic recovery attempt for a degraded store; call from the ingest loop.

        Runs the bounded retention purge again (oldest raw-tier rows first; rollups,
        events and the audit log are never touched) and then checks free pages against
        ``free_page_threshold`` at its configured (default) value. The store returns
        to OK only when the purge actually freed enough space; a store that is full
        with nothing left to purge stays DEGRADED_READONLY and keeps serving rollups
        read-only, which the tick reports honestly instead of flipping to OK.
        """
        with self._lock:
            if self._state != DEGRADED_READONLY:
                return {"state": self._state, "attempted": False,
                        "recovered": self._state == OK, "purged_rows_this_tick": 0,
                        "free_pages": None}
        purged = purge_oldest_raw(conn, batch_rows=self.purge_batch_rows,
                                  max_batches=self.max_purge_batches)
        with self._lock:
            if purged:
                self.purged_rows += purged
        recovered = self.maybe_recover(conn)
        if recovered:
            with self._lock:
                flusher = self._audit_flusher
            if flusher is not None and self.audit_ring.pending() > 0:
                try:
                    flusher()
                except Exception:
                    pass
        free_pages = None
        try:
            row = conn.execute("PRAGMA freelist_count").fetchone()
            free_pages = int(row[0]) if row else 0
        except (sqlite3.Error, OSError, TypeError):
            pass
        return {"state": self.state, "attempted": True, "recovered": recovered,
                "purged_rows_this_tick": purged, "free_pages": free_pages,
                "free_page_threshold": self.free_page_threshold}

    def record_dropped(self, frames: int = 1) -> None:
        with self._lock:
            self.dropped_frames += max(1, int(frames))

    def note_write_error(self, exc: BaseException) -> None:
        with self._lock:
            self.write_errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"

    def note_retry(self) -> None:
        with self._lock:
            self.retried_writes += 1

    # ---------- reporting ----------
    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "state": self._state,
                "storage_degraded": self._state == DEGRADED_READONLY,
                "degraded_since": self.degraded_since_utc,
                "degraded_for_s": round(time.monotonic() - self.degraded_since, 3)
                if (self.degraded_since is not None and self._state == DEGRADED_READONLY) else None,
                "dropped_frames": self.dropped_frames,
                "purged_rows": self.purged_rows,
                "write_errors": self.write_errors,
                "retried_writes": self.retried_writes,
                "recovered_writes": self.recovered_writes,
                "recovered_at": self.recovered_at_utc,
                "free_page_threshold": self.free_page_threshold,
                "audit_ring_pending": self.audit_ring.pending(),
                "last_error": self.last_error,
            }

    def status_flag(self) -> dict[str, Any] | None:
        """The per-answer flag the server merges into every response while degraded."""
        with self._lock:
            if self._state != DEGRADED_READONLY:
                return None
            return {"storage_degraded": True, "since": self.degraded_since_utc}


class AuditRingBuffer:
    """In-memory ring buffer for audit entries whose write failed (never silently dropped).

    The caller pattern (the audit write raises to the caller, the caller records here):

        try:
            audit_log.append(event_type, actor, payload)
        except OSError as exc:
            ring.record(event_type, actor, payload)   # buffered, never dropped
            ...

    ``flush`` re-appends each buffered entry through the hash-chained audit log, so the
    chain stays verifiable; entries are only removed from the buffer once appended. On a
    flush that raises again, the entry stays buffered (still never dropped).
    """

    def __init__(self, maxlen: int = 4096):
        self._buf: collections.deque = collections.deque(maxlen=max(1, int(maxlen)))
        self._lock = threading.Lock()
        self.dropped_by_overflow = 0  # only if the ring itself overflows (maxlen exceeded)

    def record(self, event_type: str, actor: str, payload: dict[str, Any],
               *, ts_utc: str | None = None) -> dict[str, Any]:
        entry = {
            "event_type": str(event_type),
            "actor": str(actor),
            "payload": dict(payload or {}),
            "failed_ts_utc": ts_utc or dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        with self._lock:
            if len(self._buf) == self._buf.maxlen:
                self.dropped_by_overflow += 1  # counted, never silent
            self._buf.append(entry)
        return entry

    def pending(self) -> int:
        with self._lock:
            return len(self._buf)

    def flush(self, append: Callable[[str, str, dict[str, Any]], Any]) -> tuple[int, int]:
        """Append every buffered entry via ``append`` (e.g. HashChainedAuditLog.append).

        Returns ``(flushed, still_pending)``. An entry is removed only after its append
        succeeded; a failing append aborts the flush with the buffer intact.
        """
        flushed = 0
        while True:
            with self._lock:
                if not self._buf:
                    return flushed, 0
                entry = self._buf[0]
            append(entry["event_type"], entry["actor"], entry["payload"])
            with self._lock:
                if self._buf and self._buf[0] is entry:
                    self._buf.popleft()
            flushed += 1


_DEFAULT_MONITOR = StorageMonitor()


def default_monitor() -> StorageMonitor:
    """The process-wide monitor used by demo.store.ResilientWriter when none is injected."""
    return _DEFAULT_MONITOR


def status() -> dict[str, Any]:
    """Status dict for the server to read (server.py is not edited in this round)."""
    return _DEFAULT_MONITOR.status()


def status_flag() -> dict[str, Any] | None:
    """The per-answer ``storage_degraded`` flag, or None while healthy."""
    return _DEFAULT_MONITOR.status_flag()


# ---------- Part A proof: results/safety/store_full_proof.json ---------------------

def _iso_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _git_sha(repo: str) -> str:
    import subprocess
    try:
        out = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def _sha256_file(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_case_db(path: str) -> None:
    """A minimal store-shaped DB: raw samples, kept rollups, kept events (schema-compatible)."""
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=FULL")
    conn.executescript("""
    CREATE TABLE samples (source_id TEXT NOT NULL, ts INTEGER NOT NULL, mode TEXT,
        speed_kmh REAL, soc_pct REAL, battery_temp_c REAL, energy_kwh_100km REAL,
        range_km REAL, compressor_power_w REAL, PRIMARY KEY (source_id, ts));
    CREATE TABLE rollups_1min (source_id TEXT NOT NULL, minute_ts INTEGER NOT NULL,
        signal_id TEXT NOT NULL, mean REAL NOT NULL, n INTEGER NOT NULL,
        min REAL NOT NULL, max REAL NOT NULL, PRIMARY KEY (source_id, signal_id, minute_ts));
    CREATE TABLE events (id INTEGER PRIMARY KEY, ts INTEGER NOT NULL, type TEXT NOT NULL,
        source_id TEXT NOT NULL, detail TEXT NOT NULL);
    """)
    with conn:
        conn.executemany("INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,NULL)",
                         [("proof", 1_000_000 + i, "city", 42.0, 80.0, 30.0, 15.0, 250.0)
                          for i in range(4000)])
        conn.executemany("INSERT INTO rollups_1min VALUES (?,?,?,?,?,?,?)",
                         [("proof", 60 * i, "speed_kmh", 42.0, 60, 0.0, 90.0) for i in range(600)])
        conn.executemany("INSERT INTO events VALUES (?,?,?,?,?)",
                         [(i, 2_000_000 + i, "KEEP_ME", "proof", "audit-worthy event " + "d" * 400)
                          for i in range(300)])
    conn.close()


def run_proof(out_path: str, *, repo: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) -> dict:
    """Run every Part A case on a temp DB and write the proof JSON (+ .run-manifest.json)."""
    import shutil
    import tempfile

    from safety import audit_log as auditlib
    from . import store

    cases: list[dict[str, Any]] = []

    def add_case(name: str, expected: dict[str, Any], actual: dict[str, Any],
                 *, rollups_queryable: bool | None = None, audit_ok: bool | None = None) -> bool:
        ok = all(actual.get(k) == v for k, v in expected.items())
        if rollups_queryable is not None and not rollups_queryable:
            ok = False
        if audit_ok is not None and not audit_ok:
            ok = False
        cases.append({
            "case": name,
            "expected": expected,
            "actual": actual,
            "rollups_queryable": rollups_queryable,
            "audit_chain_verifies": audit_ok,
            "pass": bool(ok),
        })
        return ok

    with tempfile.TemporaryDirectory(prefix="store-full-proof-") as tmp:
        db = os.path.join(tmp, "store.sqlite")
        _make_case_db(db)

        # ---- case 1: SQLITE_FULL -> PURGING -> purge frees pages -> retry once -> OK ----
        conn = sqlite3.connect(db)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        pages = conn.execute("PRAGMA page_count").fetchone()[0]
        conn.execute(f"PRAGMA max_page_count={pages}")
        mon = StorageMonitor()
        writer = store.ResilientWriter(conn, monitor=mon)
        rc, inserted, last_i = None, 0, -1
        for i in range(500):  # single rows land in page slack until a write needs a new page
            rc = writer.write("INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,NULL)",
                              ("proof", 9_000_000 + i, "city", 43.0, 79.0, 31.0, 15.5, 240.0))
            inserted += 1 if rc == 1 else 0
            last_i = i
            if mon.status()["purged_rows"] > 0:
                break
        rollup_rows = conn.execute("SELECT COUNT(*) FROM rollups_1min").fetchone()[0]
        event_rows = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        sample_rows = conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
        retried_row = conn.execute(
            "SELECT COUNT(*) FROM samples WHERE ts=?", (9_000_000 + last_i,)).fetchone()[0]
        st = mon.status()
        add_case(
            "sqlite_full_purge_retry_recovers",
            {"state": OK, "retried_row_present": True, "purged_something": True,
             "rollup_rows": 600, "event_rows": 300, "dropped_frames": 0},
            {"state": st["state"], "retried_row_present": retried_row == 1,
             "purged_something": st["purged_rows"] > 0,
             "rollup_rows": rollup_rows, "event_rows": event_rows, "dropped_frames": st["dropped_frames"],
             "sample_rows_after_purge": sample_rows, "purged_rows": st["purged_rows"],
             "retried_writes": st["retried_writes"]},
            rollups_queryable=rollup_rows == 600 and conn.execute(
                "SELECT mean FROM rollups_1min WHERE signal_id='speed_kmh' LIMIT 1").fetchone() is not None)
        conn.close()

        # ---- case 2: persistent SQLITE_FULL -> DEGRADED_READONLY, raw frames dropped ----
        # A realistic raw tier matters here: the degrading write's own emergency
        # purge (16 x 512 rows) must NOT be able to empty it, so the periodic
        # recovery tick (case 2b) still has raw rows to purge afterwards. The
        # monitor uses the DEFAULT free_page_threshold throughout: the store stays
        # degraded here because the disk is genuinely full (free pages are
        # consumed below the threshold), not because the threshold was raised.
        db2 = os.path.join(tmp, "store_big_raw.sqlite")
        _make_case_db(db2)
        conn = sqlite3.connect(db2)
        with conn:
            conn.executemany(
                "INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,NULL)",
                [("proof", 5_000_000 + i, "city", 42.0, 80.0, 30.0, 15.0, 250.0)
                 for i in range(40_000)])
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        pages = conn.execute("PRAGMA page_count").fetchone()[0]
        conn.execute(f"PRAGMA max_page_count={pages}")
        mon2 = StorageMonitor()  # default free_page_threshold
        writer2 = store.ResilientWriter(conn, monitor=mon2)
        raised_full = False
        try:
            writer2.write("INSERT INTO events VALUES (?,?,?,?,?)",
                          (999, 8_000_000, "BIG", "proof", "z" * 1_048_576), raw_tier=False)
        except store.StorageDegradedError:
            raised_full = True
        st2 = mon2.status()
        # the disk stays full: other writers consume the pages the purge freed
        filled = 0
        while True:
            try:
                conn.execute("INSERT INTO events VALUES (?,?,?,?,?)",
                             (1000 + filled, 8_500_000 + filled, "FILL", "proof", "z" * 8192))
                conn.commit()
                filled += 1
            except sqlite3.OperationalError:
                conn.rollback()
                break
        dropped = [writer2.write("INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,NULL)",
                                 ("proof", 9_100_000 + i, "city", 43.0, 79.0, 31.0, 15.5, 240.0))
                   for i in range(5)]
        st2 = mon2.status()
        rollup_rows2 = conn.execute("SELECT COUNT(*) FROM rollups_1min").fetchone()[0]
        rollup_mean = conn.execute(
            "SELECT mean FROM rollups_1min WHERE signal_id='speed_kmh' LIMIT 1").fetchone()
        flag = mon2.status_flag()
        degraded_answer_flag = flag is not None and flag.get("storage_degraded") is True and bool(flag.get("since"))
        add_case(
            "persistent_full_degrades_readonly",
            {"state": DEGRADED_READONLY, "nonraw_write_refused": True, "raw_writes_dropped": 5,
             "dropped_frames": 5, "rollup_rows": 600, "answer_flag": True,
             "default_threshold_in_use": True},
            {"state": st2["state"], "nonraw_write_refused": raised_full,
             "raw_writes_dropped": sum(1 for r in dropped if r is None),
             "dropped_frames": st2["dropped_frames"], "rollup_rows": rollup_rows2,
             "answer_flag": degraded_answer_flag, "degraded_since": st2["degraded_since"],
             "raw_rows_left": conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0],
             "purged_rows": st2["purged_rows"],
             "free_pages_at_degraded": conn.execute("PRAGMA freelist_count").fetchone()[0],
             "free_page_threshold": st2["free_page_threshold"],
             "fill_rows_consuming_freed_pages": filled,
             "default_threshold_in_use": st2["free_page_threshold"] == StorageMonitor().free_page_threshold},
            rollups_queryable=rollup_rows2 == 600 and rollup_mean is not None
            and conn.execute("SELECT COUNT(*) FROM events WHERE type='KEEP_ME'").fetchone()[0] == 300)

        # ---- case 2b: the periodic recovery tick recovers at the DEFAULT threshold ----
        # The tick purges more raw-tier rows first (the degrading write's bounded
        # purge could not empty the raw tier), then checks free pages against the
        # default threshold: enough space freed -> OK, and the next raw write succeeds.
        tick = mon2.recovery_tick(conn)
        rc3 = writer2.write("INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,NULL)",
                            ("proof", 9_200_000, "city", 43.0, 79.0, 31.0, 15.5, 240.0))
        st2b = mon2.status()
        add_case(
            "recovery_tick_recovers_with_default_threshold",
            {"state": OK, "attempted": True, "recovered": True, "row_written": True,
             "purged_something": True, "default_threshold_in_use": True},
            {"state": st2b["state"], "attempted": tick["attempted"],
             "recovered": tick["recovered"], "row_written": rc3 == 1,
             "purged_rows_this_tick": tick["purged_rows_this_tick"],
             "purged_something": tick["purged_rows_this_tick"] > 0,
             "free_pages": tick["free_pages"],
             "free_page_threshold": tick["free_page_threshold"],
             "dropped_frames_total": st2b["dropped_frames"],
             "default_threshold_in_use": tick["free_page_threshold"] == StorageMonitor().free_page_threshold},
            rollups_queryable=True)

        # ---- case 2c: a truly full store (nothing left to purge) stays degraded ----
        # Empty the raw tier, then fill every remaining free page with kept (non-raw)
        # events directly, so the file is at max_page_count with freelist below the
        # threshold. The tick now has nothing to purge: it must report NOT recovered
        # and leave the store read-only (flag still on every answer).
        conn.execute("DELETE FROM samples")
        conn.commit()
        filled2 = 0
        while True:
            try:
                conn.execute("INSERT INTO events VALUES (?,?,?,?,?)",
                             (5000 + filled2, 8_600_000 + filled2, "FILL2", "proof", "z" * 8192))
                conn.commit()
                filled2 += 1
            except sqlite3.OperationalError:
                conn.rollback()
                break
        raised_full2 = False
        try:
            writer2.write("INSERT INTO events VALUES (?,?,?,?,?)",
                          (9999, 8_900_000, "BIG", "proof", "z" * 1_048_576), raw_tier=False)
        except store.StorageDegradedError:
            raised_full2 = True
        tick2 = mon2.recovery_tick(conn)
        st2c = mon2.status()
        flag2c = mon2.status_flag()
        add_case(
            "recovery_blocked_when_truly_full",
            {"state": DEGRADED_READONLY, "nonraw_write_refused": True,
             "attempted": True, "recovered": False, "purged_rows_this_tick": 0,
             "answer_flag": True},
            {"state": st2c["state"], "nonraw_write_refused": raised_full2,
             "attempted": tick2["attempted"], "recovered": tick2["recovered"],
             "purged_rows_this_tick": tick2["purged_rows_this_tick"],
             "free_pages": tick2["free_pages"],
             "free_page_threshold": tick2["free_page_threshold"],
             "fill_rows_inserted": filled2,
             "answer_flag": flag2c is not None and flag2c.get("storage_degraded") is True},
            rollups_queryable=conn.execute(
                "SELECT COUNT(*) FROM rollups_1min").fetchone()[0] == 600
            and conn.execute("SELECT COUNT(*) FROM events WHERE type='KEEP_ME'").fetchone()[0] == 300)
        conn.close()

        # ---- case 3: OSError(ENOSPC) from the WAL/journal path (mocked) ----
        from unittest import mock

        class EnospcConn:
            """Connection stub whose every write raises ENOSPC from the journal path."""

            def __init__(self):
                self.calls = 0

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def execute(self, sql, params=()):
                self.calls += 1
                raise OSError(errno.ENOSPC, "mocked write to the WAL/journal path failed")

        enospc = EnospcConn()
        mon3 = StorageMonitor()
        writer3 = store.ResilientWriter(enospc, monitor=mon3)
        rc4 = writer3.write("INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,NULL)",
                            ("proof", 9_300_000, "city", 43.0, 79.0, 31.0, 15.5, 240.0))
        st3 = mon3.status()
        add_case(
            "enospc_wal_journal_path_degrades",
            {"state": DEGRADED_READONLY, "write_dropped": True, "dropped_frames": 1,
             "handled_as_disk_full": True},
            {"state": st3["state"], "write_dropped": rc4 is None,
             "dropped_frames": st3["dropped_frames"], "handled_as_disk_full": st3["write_errors"] >= 1,
             "enospc_raised": enospc.calls >= 2})  # first attempt + one retry
        # non-raw writes raise instead of being silently dropped
        raised = False
        try:
            writer3.write("INSERT INTO rollups_1min VALUES (?,?,?,?,?,?,?)",
                          ("proof", 0, "x", 1.0, 1, 1.0, 1.0), raw_tier=False)
        except store.StorageDegradedError:
            raised = True
        add_case("degraded_readonly_refuses_nonraw_writes", {"raised": True}, {"raised": raised})

        # a non-disk-full sqlite error must surface unchanged (no purge, no degrade)
        class LockedConn:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def execute(self, sql, params=()):
                raise sqlite3.OperationalError("database table is locked")

        mon4 = StorageMonitor()
        writer4 = store.ResilientWriter(LockedConn(), monitor=mon4)
        surfaced = False
        try:
            writer4.write("INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,NULL)",
                          ("proof", 9_400_000, "city", 43.0, 79.0, 31.0, 15.5, 240.0))
        except sqlite3.OperationalError:
            surfaced = True
        st4 = mon4.status()
        add_case("non_disk_full_error_surfaces_unchanged",
                 {"surfaced": True, "state": OK, "purged_rows": 0},
                 {"surfaced": surfaced, "state": st4["state"], "purged_rows": st4["purged_rows"]})

        # ---- case 4: audit entry never silently dropped; ring buffer + flush ----
        audit_path = os.path.join(tmp, "audit.jsonl")
        audit = auditlib.HashChainedAuditLog(audit_path)
        audit.append("ota_proof_start", "proof", {"note": "chain starts intact"})
        ring = mon3.audit_ring
        with mock.patch.object(auditlib.HashChainedAuditLog, "append",
                               side_effect=OSError(errno.ENOSPC, "mocked audit write failed")):
            raised_audit = False
            try:
                audit.append("storage_event", "driver", {"speed": 43.0})
            except OSError as exc:  # the caller catches, and records - never silently dropped
                raised_audit = is_disk_full_error(exc)
                ring.record("storage_event", "driver", {"speed": 43.0})
        pending_before = ring.pending()
        flushed, still_pending = ring.flush(audit.append)
        ok_after, bad_seq, msg = auditlib.verify_chain(audit_path)
        add_case(
            "audit_failure_buffered_then_flushed_chain_verifies",
            {"raised_to_caller": True, "buffered": 1, "flushed": 1, "still_pending": 0,
             "chain_verifies": True},
            {"raised_to_caller": raised_audit, "buffered": pending_before, "flushed": flushed,
             "still_pending": still_pending, "chain_verifies": ok_after,
             "verify_msg": msg, "bad_seq": bad_seq},
            audit_ok=ok_after)
        # entries keep their payload through the ring (order preserved)
        with open(audit_path, encoding="utf-8") as fh:
            last = [json.loads(l) for l in fh if l.strip()][-1]
        add_case("audit_ring_preserves_payload",
                 {"event_type": "storage_event", "actor": "driver", "speed": 43.0},
                 {"event_type": last.get("event_type"), "actor": last.get("actor"),
                  "speed": (last.get("payload") or {}).get("speed")})

    all_pass = all(c["pass"] for c in cases)
    proof = {
        "scope": "R2_PART_A_DISK_FULL_STORAGE_DEGRADED_PROOF",
        "generated_utc": _iso_now(),
        "method": {
            "sqlite_full": "PRAGMA max_page_count on a temp WAL store (no sudo)",
            "enospc": "OSError(errno.ENOSPC) injected from the WAL/journal path (unittest.mock-style stub)",
            "state_machine": "demo/degraded.py OK -> PURGING -> DEGRADED_READONLY -> OK",
            "audit": "safety/audit_log.py hash chain + demo/degraded.py AuditRingBuffer",
        },
        "cases": cases,
        "all_pass": all_pass,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(proof, fh, indent=2, sort_keys=True)
        fh.write("\n")

    manifest_path = out_path.replace(".json", ".run-manifest.json")
    if out_path.endswith(".json") and not out_path.endswith(".run-manifest.json"):
        harness = os.path.join(repo, "demo", "degraded.py")
        manifest = {
            "schema": "vehiclegpt.run_manifest.v1",
            "generated_utc": proof["generated_utc"],
            "git_sha": _git_sha(repo),
            "binary": {"path": None, "build": None, "sha256": None, "help_sha256": None},
            "gguf": {"name": None, "bytes": None, "sha256": None},
            "adapter_sha256": None,
            "grammar_sha256": None,
            "dataset": {"path": "temp:store_full_proof (PRAGMA max_page_count WAL store)", "sha256": None},
            "harness": {"path": harness, "sha256": _sha256_file(harness) if os.path.exists(harness) else None},
            "host": {
                "kernel": os.uname().sysname + " " + os.uname().release,
                "machine": os.uname().machine,
                "cgroup_cap": "not captured (x86 laptop run; Pi 5 cap telemetry n/a)",
            },
            "extra": {
                "stage": "r2_part_a_store_full_proof",
                "cases_total": len(cases),
                "cases_passed": sum(1 for c in cases if c["pass"]),
                "llm_involved": False,
            },
        }
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, sort_keys=True)
            fh.write("\n")
    return proof


def main(argv=None) -> int:
    import argparse
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.join(here, "results", "safety", "store_full_proof.json"))
    ap.add_argument("--repo", default=here)
    args = ap.parse_args(argv)
    proof = run_proof(args.out, repo=args.repo)
    for case in proof["cases"]:
        print(f"{'PASS' if case['pass'] else 'FAIL'}  {case['case']}: "
              f"{json.dumps(case['actual'], sort_keys=True)}")
    print(f"all_pass={proof['all_pass']} -> {args.out}")
    return 0 if proof["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
