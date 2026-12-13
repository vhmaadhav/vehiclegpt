"""Part A tests: disk-full behaviour of the store write path (demo/store.py ResilientWriter).

SQLITE_FULL is forced without sudo via ``PRAGMA max_page_count`` on a temp WAL store, and
the WAL/journal-path ENOSPC case is injected with a unittest.mock-style stub connection.

Policy under test (R2 Part A):
  a. SQLITE_FULL / ENOSPC -> emergency retention (oldest raw-tier rows purged in bounded
     batches; rollups and the audit/kept tables survive) -> retry the write once.
  b. If it still fails -> DEGRADED_READONLY: ingest drops new raw frames (counted in
     ``dropped_frames``), rollups keep being served, non-raw writes are refused loudly,
     and the per-answer flag is ``{"storage_degraded": true, "since": ...}``.
  c. Recovery once free pages exceed the monitor threshold -> OK.
  d. Non-disk-full errors surface unchanged: no purge, no retry, no state change.
"""
import errno
import os
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from demo import degraded, store  # noqa: E402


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


class _StubConn:
    """Connection stub with the transaction protocol; every execute raises ``error``.

    This is the unittest.mock-style injection point for OSError(errno.ENOSPC) raised from
    the WAL/journal path (a real ENOSPC needs a full filesystem, which needs sudo).
    """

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


class SqliteFullPurgeRetryTests(unittest.TestCase):
    def test_sqlite_full_purges_raw_tier_retries_once_and_recovers(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "s.sqlite")
            make_case_db(db)
            conn = sqlite3.connect(db)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            pages = conn.execute("PRAGMA page_count").fetchone()[0]
            conn.execute(f"PRAGMA max_page_count={pages}")  # force SQLITE_FULL, no sudo
            mon = degraded.StorageMonitor()
            writer = store.ResilientWriter(conn, monitor=mon)

            # single rows land in existing page slack at first; keep ingesting until a
            # write actually needs a new page and hits SQLITE_FULL
            rc = None
            for i in range(500):
                rc = writer.write("INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,NULL)",
                                  ("t", 9_000_000 + i, "city", 43.0, 79.0, 31.0, 15.5, 240.0))
                self.assertEqual(rc, 1)
                if mon.status()["purged_rows"] > 0:
                    break
            st = mon.status()
            self.assertGreater(st["purged_rows"], 0)    # emergency retention ran
            self.assertEqual(st["retried_writes"], 1)   # exactly one retry
            self.assertEqual(st["dropped_frames"], 0)
            self.assertEqual(st["state"], degraded.OK)
            # rollups and events survived; only the oldest raw rows were purged (the
            # bounded batches also swallowed the earlier slack-filling frames, which are
            # older than the retried one; only the retried row remains)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM rollups_1min").fetchone()[0], 600)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM events").fetchone()[0], 300)
            self.assertEqual(conn.execute(
                "SELECT COUNT(*) FROM samples WHERE ts=?", (9_000_000 + i,)).fetchone()[0], 1)
            self.assertLess(conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0], 4000)
            conn.close()


class DegradedReadonlyTests(unittest.TestCase):
    def _capped_writer(self, tmp, *, threshold=None):
        db = os.path.join(tmp, "s.sqlite")
        make_case_db(db)
        conn = sqlite3.connect(db)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        pages = conn.execute("PRAGMA page_count").fetchone()[0]
        conn.execute(f"PRAGMA max_page_count={pages}")
        mon = (degraded.StorageMonitor() if threshold is None
               else degraded.StorageMonitor(free_page_threshold=threshold))
        return conn, store.ResilientWriter(conn, monitor=mon), mon

    def _consume_freed_pages(self, conn):
        """The disk stays full: other writers consume the pages the purge freed."""
        filled = 0
        while True:
            try:
                conn.execute("INSERT INTO events VALUES (?,?,?,?,?)",
                             (9000 + filled, 8_700_000 + filled, "FILL", "t", "z" * 8192))
                conn.commit()
                filled += 1
            except sqlite3.OperationalError:
                conn.rollback()
                return filled

    def test_persistent_full_switches_to_degraded_readonly_and_drops_raw_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            # DEFAULT free_page_threshold: the store stays degraded because the disk
            # is genuinely full (freelist below the threshold), not because the
            # threshold was raised
            conn, writer, mon = self._capped_writer(tmp)
            self.assertEqual(mon.free_page_threshold, 32)
            # a 1 MiB non-raw write needs far more pages than the bounded purge frees:
            # the retry fails too -> DEGRADED_READONLY, and the write is refused loudly
            with self.assertRaises(store.StorageDegradedError):
                writer.write("INSERT INTO events VALUES (?,?,?,?,?)",
                             (999, 8_000_000, "BIG", "t", "z" * 1_048_576), raw_tier=False)
            self.assertEqual(mon.state, degraded.DEGRADED_READONLY)
            # the freed pages are consumed again (the disk stays genuinely full)
            self._consume_freed_pages(conn)

            # ingest keeps running: raw frames are dropped but counted, never re-raised
            for i in range(5):
                self.assertIsNone(writer.write(
                    "INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,NULL)",
                    ("t", 9_100_000 + i, "city", 43.0, 79.0, 31.0, 15.5, 240.0)))
            st = mon.status()
            self.assertEqual(st["dropped_frames"], 5)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0], 0)

            # rollups keep being served (read path untouched)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM rollups_1min").fetchone()[0], 600)
            self.assertEqual(conn.execute(
                "SELECT mean FROM rollups_1min WHERE signal_id='speed_kmh' LIMIT 1"
            ).fetchone()[0], 42.0)
            # the original KEEP_ME events survived the fill (FILL rows were added on top)
            self.assertEqual(conn.execute(
                "SELECT COUNT(*) FROM events WHERE type='KEEP_ME'").fetchone()[0], 300)

            # every answer carries the storage_degraded flag with the timestamp since when
            flag = mon.status_flag()
            self.assertEqual(flag["storage_degraded"], True)
            self.assertTrue(flag["since"])

            # no recovery while free pages stay below the threshold
            self.assertFalse(mon.maybe_recover(conn))
            self.assertEqual(mon.state, degraded.DEGRADED_READONLY)
            conn.close()

    def test_reader_still_serves_rollups_while_degraded(self):
        with tempfile.TemporaryDirectory() as tmp:
            conn, writer, mon = self._capped_writer(tmp)
            with self.assertRaises(store.StorageDegradedError):
                writer.write("INSERT INTO events VALUES (?,?,?,?,?)",
                             (999, 8_000_000, "BIG", "t", "z" * 1_048_576), raw_tier=False)
            self.assertEqual(mon.state, degraded.DEGRADED_READONLY)
            db = conn.execute("PRAGMA database_list").fetchone()[2]
            conn.close()
            rd = store.Reader(db)
            rows = rd.fetchall("SELECT COUNT(*) FROM rollups_1min", ())
            self.assertEqual(rows[0][0], 600)
            rd.close()

    def test_recovery_once_free_pages_exceed_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            # DEFAULT threshold: the purge that ran while degrading freed enough pages
            # for the opportunistic recovery on the next write to succeed
            conn, writer, mon = self._capped_writer(tmp)
            self.assertEqual(mon.free_page_threshold, 32)
            self._consume_freed_pages(conn)  # degrade for real first
            with self.assertRaises(store.StorageDegradedError):
                writer.write("INSERT INTO events VALUES (?,?,?,?,?)",
                             (999, 8_000_000, "BIG2", "t", "z" * 1_048_576), raw_tier=False)
            self.assertEqual(mon.state, degraded.DEGRADED_READONLY)
            # space appears (something else freed pages): the next write recovers the
            # store to OK at the default threshold and succeeds
            conn.execute("DELETE FROM samples")
            conn.commit()
            rc = writer.write("INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,NULL)",
                              ("t", 9_200_000, "city", 43.0, 79.0, 31.0, 15.5, 240.0))
            self.assertEqual(rc, 1)
            self.assertEqual(mon.state, degraded.OK)
            self.assertIsNone(mon.status_flag())
            self.assertEqual(conn.execute(
                "SELECT COUNT(*) FROM samples WHERE ts=9200000").fetchone()[0], 1)
            conn.close()


class EnospcWalJournalPathTests(unittest.TestCase):
    def test_enospc_from_journal_path_degrades_and_drops_raw_frames(self):
        stub = _StubConn(OSError(errno.ENOSPC, "write to the WAL/journal path failed"))
        mon = degraded.StorageMonitor()
        writer = store.ResilientWriter(stub, monitor=mon)
        rc = writer.write("INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,NULL)",
                          ("t", 9_300_000, "city", 43.0, 79.0, 31.0, 15.5, 240.0))
        self.assertIsNone(rc)                       # raw frame dropped
        self.assertEqual(mon.state, degraded.DEGRADED_READONLY)
        self.assertEqual(mon.status()["dropped_frames"], 1)
        self.assertGreaterEqual(stub.calls, 2)       # first attempt + the one retry
        self.assertGreaterEqual(mon.status()["write_errors"], 2)

    def test_enospc_nonraw_write_is_refused_not_silently_dropped(self):
        stub = _StubConn(OSError(errno.ENOSPC, "journal path full"))
        mon = degraded.StorageMonitor()
        writer = store.ResilientWriter(stub, monitor=mon)
        with self.assertRaises(store.StorageDegradedError):
            writer.write("INSERT INTO rollups_1min VALUES (?,?,?,?,?,?,?)",
                         ("t", 0, "x", 1.0, 1, 1.0, 1.0), raw_tier=False)
        self.assertEqual(mon.state, degraded.DEGRADED_READONLY)


class UnrelatedErrorTests(unittest.TestCase):
    def test_locked_table_error_surfaces_unchanged(self):
        stub = _StubConn(sqlite3.OperationalError("database table is locked"))
        mon = degraded.StorageMonitor()
        writer = store.ResilientWriter(stub, monitor=mon)
        with self.assertRaises(sqlite3.OperationalError):
            writer.write("INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,NULL)",
                         ("t", 9_400_000, "city", 43.0, 79.0, 31.0, 15.5, 240.0))
        self.assertEqual(mon.state, degraded.OK)     # no purge, no degrade
        self.assertEqual(mon.status()["purged_rows"], 0)
        self.assertEqual(mon.status()["dropped_frames"], 0)
        self.assertEqual(mon.status()["retried_writes"], 0)


class ProofRunnerTests(unittest.TestCase):
    def test_run_proof_writes_all_pass_json(self):
        # the committed results/safety/store_full_proof.json is produced by
        # `python3 -m demo.degraded`; this runs the same cases into a temp file.
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "store_full_proof.json")
            proof = degraded.run_proof(out)
            self.assertTrue(proof["all_pass"], json_summary(proof))
            self.assertEqual(len(proof["cases"]), 9)
            for case in proof["cases"]:
                self.assertTrue(case["pass"], case["case"])
            self.assertTrue(os.path.exists(out))
            self.assertTrue(os.path.exists(out.replace(".json", ".run-manifest.json")))


def json_summary(proof) -> str:
    import json
    return json.dumps([{ "case": c["case"], "expected": c["expected"], "actual": c["actual"]}
                       for c in proof["cases"] if not c["pass"]], indent=1)


if __name__ == "__main__":
    unittest.main()
