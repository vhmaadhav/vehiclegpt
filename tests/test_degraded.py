"""Part A tests: the storage-degradation state machine (demo/degraded.py).

Covers: OK -> PURGING -> DEGRADED_READONLY -> OK, emergency retention that keeps
rollups/events and purges the oldest raw rows, the dropped-frames counter, the
per-answer storage_degraded flag, recovery once free pages exceed the threshold,
the audit ring buffer (never silently drop an audit entry) and the disk-full error
predicate (SQLITE_FULL vs OSError ENOSPC vs unrelated errors).
"""
import datetime as dt
import errno
import json
import os
import sqlite3
import sys
import tempfile
import unittest
import unittest.mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from demo import degraded  # noqa: E402
from safety import audit_log as auditlib  # noqa: E402


def make_case_db(path: str, n_samples: int = 4000, n_rollups: int = 600, n_events: int = 300) -> None:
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
                         [("t", 1_000_000 + i, "city", 42.0, 80.0, 30.0, 15.0, 250.0)
                          for i in range(n_samples)])
        conn.executemany("INSERT INTO rollups_1min VALUES (?,?,?,?,?,?,?)",
                         [("t", 60 * i, "speed_kmh", 42.0, 60, 0.0, 90.0) for i in range(n_rollups)])
        conn.executemany("INSERT INTO events VALUES (?,?,?,?,?)",
                         [(i, 2_000_000 + i, "KEEP_ME", "t", "detail " + "d" * 400)
                          for i in range(n_events)])
    conn.close()


class _CtxStub:
    """Connection stub with the transaction protocol; every execute raises ``error``."""

    def __init__(self, error: BaseException):
        self.error = error
        self.calls = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=()):
        self.calls += 1
        raise self.error


class IsDiskFullErrorTests(unittest.TestCase):
    def test_sqlite_full_operational_error_is_disk_full(self):
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE t (a TEXT)")
        with self.assertRaises(sqlite3.OperationalError) as ctx:
            conn.execute("PRAGMA max_page_count=1")
            conn.executemany("INSERT INTO t VALUES (?)", [("x" * 400,) for i in range(500)])
        self.assertTrue(degraded.is_disk_full_error(ctx.exception))
        self.assertTrue(degraded.is_disk_full_error(
            sqlite3.OperationalError("database or disk is full")))

    def test_enospc_oserror_is_disk_full(self):
        self.assertTrue(degraded.is_disk_full_error(OSError(errno.ENOSPC, "no space")))
        self.assertTrue(degraded.is_disk_full_error(OSError(errno.EDQUOT, "quota")))

    def test_other_errors_are_not_disk_full(self):
        self.assertFalse(degraded.is_disk_full_error(
            sqlite3.OperationalError("database table is locked")))
        self.assertFalse(degraded.is_disk_full_error(OSError(errno.EACCES, "denied")))
        self.assertFalse(degraded.is_disk_full_error(ValueError("nope")))


class PurgeTests(unittest.TestCase):
    def test_purge_oldest_raw_only_oldest_rows_in_bounded_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "s.sqlite")
            make_case_db(db, n_samples=100, n_rollups=10, n_events=5)
            conn = sqlite3.connect(db)
            freed = degraded.purge_oldest_raw(conn, batch_rows=30, max_batches=2)
            self.assertEqual(freed, 60)  # two bounded batches, oldest first
            left = conn.execute("SELECT COUNT(*), MIN(ts) FROM samples").fetchone()
            self.assertEqual(left[0], 40)
            self.assertEqual(left[1], 1_000_060)  # the oldest 60 rows are gone
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM rollups_1min").fetchone()[0], 10)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM events").fetchone()[0], 5)
            conn.close()

    def test_purge_tolerates_disk_full_errors_and_missing_tables(self):
        stub = _CtxStub(OSError(errno.ENOSPC, "journal path full"))
        self.assertEqual(degraded.purge_oldest_raw(stub), 0)  # no table metadata either -> 0
        with tempfile.TemporaryDirectory() as tmp:
            conn = sqlite3.connect(os.path.join(tmp, "s.sqlite"))
            conn.execute("CREATE TABLE rollups_1min (a)")  # no raw-tier tables at all
            self.assertEqual(degraded.purge_oldest_raw(conn), 0)
            conn.close()


class StateMachineTests(unittest.TestCase):
    def test_ok_purging_degraded_and_recovery_transitions(self):
        mon = degraded.StorageMonitor(free_page_threshold=5)
        self.assertEqual(mon.state, degraded.OK)
        self.assertIsNone(mon.status_flag())

        mon.begin_purge()
        self.assertEqual(mon.state, degraded.PURGING)
        mon.note_purged(123)
        mon.note_recovered()
        self.assertEqual(mon.state, degraded.OK)
        self.assertEqual(mon.status()["purged_rows"], 123)

        mon.enter_degraded(OSError(errno.ENOSPC, "full"))
        self.assertEqual(mon.state, degraded.DEGRADED_READONLY)
        flag = mon.status_flag()
        self.assertEqual(flag["storage_degraded"], True)
        self.assertIn("since", flag)
        st = mon.status()
        self.assertTrue(st["storage_degraded"])
        self.assertIsNotNone(st["degraded_since"])
        self.assertEqual(st["dropped_frames"], 0)

        # recovery needs free pages above the threshold
        with tempfile.TemporaryDirectory() as tmp:
            conn = sqlite3.connect(os.path.join(tmp, "s.sqlite"))
            conn.execute("CREATE TABLE t (a)")
            conn.execute("INSERT INTO t VALUES (1)")
            self.assertFalse(mon.maybe_recover(conn))  # freelist 0 < 5
            conn.execute("DELETE FROM t")
            # a DELETE alone keeps the b-tree page (freelist still 0): pad the freelist
            # deterministically past the threshold (allocate all pads first, then drop all,
            # so the freed pages accumulate instead of being reused by the next CREATE)
            for i in range(10):
                conn.execute(f"CREATE TABLE pad{i} (a)")
                conn.execute(f"INSERT INTO pad{i} VALUES (1)")
            for i in range(10):
                conn.execute(f"DROP TABLE pad{i}")
            free = conn.execute("PRAGMA freelist_count").fetchone()[0]
            self.assertGreaterEqual(free, 5)
            self.assertTrue(mon.maybe_recover(conn))
            self.assertEqual(mon.state, degraded.OK)
            self.assertIsNone(mon.status_flag())
            conn.close()

    def test_dropped_frames_counter(self):
        mon = degraded.StorageMonitor()
        mon.record_dropped()
        mon.record_dropped(3)
        self.assertEqual(mon.status()["dropped_frames"], 4)

    # ---------- periodic recovery tick (PR35 review round) ----------
    def test_recovery_tick_purges_then_recovers_at_default_threshold(self):
        """The tick runs the retention purge (raw tier first) and then checks free
        pages at the DEFAULT threshold: enough space freed -> OK (proof case 2b)."""
        mon = degraded.StorageMonitor()
        self.assertEqual(mon.free_page_threshold, 32)  # the shipped default
        with tempfile.TemporaryDirectory() as tmp:
            conn = sqlite3.connect(os.path.join(tmp, "s.sqlite"))
            conn.execute("CREATE TABLE samples (source_id TEXT, ts INTEGER, pad TEXT)")
            conn.executemany("INSERT INTO samples VALUES (?,?,?)",
                             (("proof", i, "p" * 4096) for i in range(64)))
            conn.commit()
            mon.enter_degraded(OSError(errno.ENOSPC, "full"))
            self.assertEqual(mon.state, degraded.DEGRADED_READONLY)
            tick = mon.recovery_tick(conn)
            self.assertTrue(tick["attempted"])
            self.assertEqual(tick["purged_rows_this_tick"], 64)  # raw tier purged first
            self.assertTrue(tick["recovered"])
            self.assertEqual(mon.state, degraded.OK)
            self.assertGreaterEqual(tick["free_pages"], mon.free_page_threshold)
            self.assertEqual(tick["free_page_threshold"], 32)
            self.assertIsNone(mon.status_flag())
            conn.close()

    def test_recovery_tick_blocked_when_nothing_to_purge(self):
        """A store that is full with an empty raw tier stays degraded: the tick
        reports not recovered instead of flipping to OK (proof case 2c)."""
        mon = degraded.StorageMonitor()
        with tempfile.TemporaryDirectory() as tmp:
            conn = sqlite3.connect(os.path.join(tmp, "s.sqlite"))
            conn.execute("CREATE TABLE samples (source_id TEXT, ts INTEGER)")  # empty raw tier
            conn.commit()
            mon.enter_degraded(OSError(errno.ENOSPC, "full"))
            tick = mon.recovery_tick(conn)
            self.assertTrue(tick["attempted"])
            self.assertFalse(tick["recovered"])
            self.assertEqual(tick["purged_rows_this_tick"], 0)
            self.assertEqual(mon.state, degraded.DEGRADED_READONLY)
            flag = mon.status_flag()
            self.assertIsNotNone(flag)
            self.assertTrue(flag["storage_degraded"])
            conn.close()

    def test_recovery_tick_noop_when_not_degraded(self):
        mon = degraded.StorageMonitor()
        with tempfile.TemporaryDirectory() as tmp:
            conn = sqlite3.connect(os.path.join(tmp, "s.sqlite"))
            tick = mon.recovery_tick(conn)
            self.assertFalse(tick["attempted"])
            self.assertTrue(tick["recovered"])  # already OK, nothing to do
            self.assertEqual(tick["state"], degraded.OK)
            self.assertEqual(tick["purged_rows_this_tick"], 0)
            self.assertIsNone(tick["free_pages"])
            conn.close()


class StatusModuleTests(unittest.TestCase):
    def test_module_level_status_and_flag_for_the_server(self):
        st = degraded.status()
        self.assertIn(st["state"], degraded._STATES)
        self.assertIn("dropped_frames", st)
        self.assertIn("audit_ring_pending", st)
        self.assertIn("degraded_since", st)
        # the flag is a dict only while degraded
        self.assertIn(degraded.status_flag(), (None, {"storage_degraded": True}))


class AuditRingBufferTests(unittest.TestCase):
    def test_failed_audit_write_is_raised_recorded_and_flushed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "audit.jsonl")
            audit = auditlib.HashChainedAuditLog(path)
            audit.append("boot", "system", {"n": 1})
            ring = degraded.AuditRingBuffer(maxlen=8)
            # the audit write fails (disk full): the exception must reach the caller
            with unittest.mock.patch.object(auditlib.HashChainedAuditLog, "append",
                                            side_effect=OSError(errno.ENOSPC, "full")):
                with self.assertRaises(OSError):
                    audit.append("storage_event", "driver", {"speed": 43.0})
                ring.record("storage_event", "driver", {"speed": 43.0})
            self.assertEqual(ring.pending(), 1)
            flushed, still = ring.flush(audit.append)
            self.assertEqual((flushed, still), (1, 0))
            ok, bad, msg = auditlib.verify_chain(path)
            self.assertTrue(ok, msg)
            records = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
            self.assertEqual(records[-1]["event_type"], "storage_event")
            self.assertEqual(records[-1]["payload"], {"speed": 43.0})

    def test_flush_failure_keeps_entry_buffered_never_dropped(self):
        ring = degraded.AuditRingBuffer()
        ring.record("e", "a", {"x": 1})
        ring.record("e2", "a", {"x": 2})
        calls = []

        def failing_append(event_type, actor, payload):
            calls.append(event_type)
            raise OSError(errno.ENOSPC, "still full")

        with self.assertRaises(OSError):
            ring.flush(failing_append)
        self.assertEqual(ring.pending(), 2)  # nothing lost
        self.assertEqual(calls, ["e"])  # stopped at the first failure, in order

    def test_ring_order_is_fifo_and_payloads_preserved(self):
        ring = degraded.AuditRingBuffer(maxlen=4)
        for i in range(5):  # overflow the ring: oldest is dropped but counted
            ring.record("e", "a", {"i": i})
        self.assertEqual(ring.pending(), 4)
        self.assertEqual(ring.dropped_by_overflow, 1)
        seen = []

        def collect(event_type, actor, payload):
            seen.append(payload["i"])

        flushed, still = ring.flush(collect)
        self.assertEqual((flushed, still), (4, 0))
        self.assertEqual(seen, [1, 2, 3, 4])  # FIFO, overflow dropped the oldest


if __name__ == "__main__":
    unittest.main()
