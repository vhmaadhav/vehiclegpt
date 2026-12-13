"""Tests for Step 8: privacy/db.py store encryption wiring and privacy/forget.py preferences wipe."""
from __future__ import annotations

import contextlib
import io
import os
import sqlite3
import tempfile
import unittest
from unittest import mock

from demo import preferences as prefs_mod
from demo import store as demo_store
from ingest import replay, router
from privacy import db as pdb
from privacy import forget


class StoreEncryptionWiringTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmp.name, "enc_store.sqlite")
        self.key = b"K" * 32

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_opening_encrypted_bytes_without_key_fails_in_reader(self) -> None:
        """Any non-plaintext (encrypted) store file fails immediately when opened without the key."""
        with open(self.db_path, "wb") as fh:
            # Random/ciphertext-like bytes (no SQLite format 3 header).
            fh.write(os.urandom(8192))
        with self.assertRaises(sqlite3.DatabaseError):
            demo_store.Reader(self.db_path)

    def test_store_writer_and_replay_route_through_privacy_db_connect(self) -> None:
        """demo.store._sync_writer, Reader, and ingest.replay.create_empty_store call privacy.db.connect."""
        with mock.patch.object(pdb, "connect", wraps=pdb.connect) as spy:
            replay.create_empty_store(self.db_path)
            self.assertGreaterEqual(spy.call_count, 1)
            self.assertEqual(spy.call_args_list[0].args[0], self.db_path)

        with mock.patch.object(pdb, "connect", wraps=pdb.connect) as spy:
            reader = demo_store.Reader(self.db_path)
            reader.close()
            self.assertEqual(spy.call_count, 1)
            self.assertTrue(spy.call_args.kwargs.get("readonly"))

    def test_env_encrypt_flag_forwards_to_privacy_db_and_fails_without_sqlcipher_or_key(self) -> None:
        """Setting VEHICLEGPT_DB_ENCRYPT=1 routes _sync_writer through privacy.db encryption path."""
        key_file = os.path.join(self._tmp.name, "device.key")
        saved_enc = os.environ.get("VEHICLEGPT_DB_ENCRYPT")
        saved_key = os.environ.get("VEHICLEGPT_DEVICE_KEY")
        os.environ["VEHICLEGPT_DB_ENCRYPT"] = "1"
        os.environ["VEHICLEGPT_DEVICE_KEY"] = key_file
        try:
            if pdb.sqlcipher_available():
                conn = demo_store._sync_writer(self.db_path)
                conn.executescript(demo_store.SCHEMA)
                conn.close()
                # Opening without key (env unset) must fail.
                os.environ.pop("VEHICLEGPT_DB_ENCRYPT", None)
                with self.assertRaises(sqlite3.DatabaseError):
                    demo_store.Reader(self.db_path)
            else:
                with self.assertRaises(RuntimeError):
                    demo_store._sync_writer(self.db_path)
        finally:
            if saved_enc is None:
                os.environ.pop("VEHICLEGPT_DB_ENCRYPT", None)
            else:
                os.environ["VEHICLEGPT_DB_ENCRYPT"] = saved_enc
            if saved_key is None:
                os.environ.pop("VEHICLEGPT_DEVICE_KEY", None)
            else:
                os.environ["VEHICLEGPT_DEVICE_KEY"] = saved_key

    @unittest.skipUnless(pdb.sqlcipher_available(), "sqlcipher3 not installed")
    def test_sqlcipher_build_store_requires_key_to_open(self) -> None:
        """Full SQLCipher round-trip: build_store encrypted -> plain open & wrong key fail, right key works."""
        summary = demo_store.build_store(self.db_path, demo_store.DEFAULT_MACH_E, seed=7, device_key=self.key)
        self.assertTrue(summary["encrypted"])
        with open(self.db_path, "rb") as fh:
            head = fh.read(16)
        self.assertNotEqual(head, b"SQLite format 3\x00")

        # Plain sqlite3 open without key fails.
        with self.assertRaises(sqlite3.DatabaseError):
            sqlite3.connect(self.db_path).execute("SELECT count(*) FROM sources").fetchone()

        # demo.store.Reader without key fails immediately on open.
        with self.assertRaises(sqlite3.DatabaseError):
            demo_store.Reader(self.db_path)

        # Wrong key fails.
        with self.assertRaises(Exception):
            demo_store.Reader(self.db_path, device_key=b"W" * 32)

        # Correct key succeeds and reads rows.
        reader = demo_store.Reader(self.db_path, device_key=self.key)
        try:
            rows = reader.fetchall("SELECT COUNT(*) FROM sources")
            self.assertGreater(rows[0][0], 0)
        finally:
            reader.close()


class ForgetPreferencesTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmp.name, "store.sqlite")
        self.prefs_path = os.path.join(self._tmp.name, "preferences.sqlite")
        self._saved_prefs_env = os.environ.get("VGPT_PREFERENCES_PATH")
        os.environ["VGPT_PREFERENCES_PATH"] = self.prefs_path

        conn = sqlite3.connect(self.db_path)
        conn.executescript(demo_store.SCHEMA)
        router.ensure_schema(conn)
        router.register_sources(conn, ["can_fd"])
        conn.execute(
            "INSERT INTO samples (source_id, ts, speed_kmh) VALUES ('ingest-can_fd', 1760000000, 50.0)"
        )
        conn.commit()
        conn.close()

        prefs_mod.set_value("default", "reserve_pct", 20.0, path=self.prefs_path)
        prefs_mod.set_value("default", "eco_preference", True, path=self.prefs_path)
        prefs_mod.set_value("alice", "units", "mi", path=self.prefs_path)

    def tearDown(self) -> None:
        if self._saved_prefs_env is None:
            os.environ.pop("VGPT_PREFERENCES_PATH", None)
        else:
            os.environ["VGPT_PREFERENCES_PATH"] = self._saved_prefs_env
        self._tmp.cleanup()

    def test_forget_all_dry_run_preserves_and_yes_wipes_preferences(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = forget.main(["--db", self.db_path, "--all", "--dry-run"])
        self.assertEqual(rc, 0)
        self.assertIn("driver_preferences: 3 rows", buf.getvalue())
        self.assertEqual(prefs_mod.get("default", path=self.prefs_path)["reserve_pct"], 20.0)
        self.assertEqual(prefs_mod.get("alice", path=self.prefs_path)["units"], "mi")

        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            rc2 = forget.main(["--db", self.db_path, "--all", "--yes"])
        self.assertEqual(rc2, 0)
        self.assertIn("DELETED", buf2.getvalue())
        self.assertEqual(prefs_mod.get("default", path=self.prefs_path), {})
        self.assertEqual(prefs_mod.get("alice", path=self.prefs_path), {})

        # Telemetry samples were also wiped.
        conn = sqlite3.connect(self.db_path)
        try:
            self.assertEqual(conn.execute("SELECT count(*) FROM samples").fetchone()[0], 0)
        finally:
            conn.close()

    def test_forget_preferences_scoped_by_profile_and_trips_keeps_preferences(self) -> None:
        # --trips wipes per-trip telemetry but leaves preferences untouched.
        with contextlib.redirect_stdout(io.StringIO()):
            rc = forget.main(["--db", self.db_path, "--trips", "--yes"])
        self.assertEqual(rc, 0)
        self.assertEqual(prefs_mod.get("default", path=self.prefs_path)["reserve_pct"], 20.0)
        self.assertEqual(prefs_mod.get("alice", path=self.prefs_path)["units"], "mi")

        # --preferences --profile alice wipes only alice.
        with contextlib.redirect_stdout(io.StringIO()):
            rc2 = forget.main(["--preferences", "--profile", "alice", "--yes"])
        self.assertEqual(rc2, 0)
        self.assertEqual(prefs_mod.get("alice", path=self.prefs_path), {})
        self.assertEqual(prefs_mod.get("default", path=self.prefs_path)["reserve_pct"], 20.0)


if __name__ == "__main__":
    unittest.main()
