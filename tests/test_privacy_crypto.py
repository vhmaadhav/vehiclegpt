"""AES-GCM file encryption and SQLCipher at-rest encryption (SQLCipher tests skip if not installed)."""
from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest

from privacy import crypto, db

try:
    import cryptography  # noqa: F401
    HAVE_CRYPTO = True
except ImportError:
    HAVE_CRYPTO = False


@unittest.skipUnless(HAVE_CRYPTO, "cryptography not installed")
class FileEncryptionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.key = b"K" * 32

    def tearDown(self):
        self._tmp.cleanup()

    def test_roundtrip_and_no_plaintext_on_disk(self):
        src = os.path.join(self._tmp.name, "a.csv")
        enc = os.path.join(self._tmp.name, "a.enc")
        out = os.path.join(self._tmp.name, "a.out")
        with open(src, "wb") as fh:
            fh.write(b"vehicle,speed\nVEH-0011,42\n")
        crypto.encrypt_file(src, enc, self.key, "export")
        self.assertNotIn(b"VEH-0011", open(enc, "rb").read())
        crypto.decrypt_file(enc, out, self.key, "export")
        self.assertEqual(open(out, "rb").read(), open(src, "rb").read())

    def test_wrong_purpose_key_or_tamper_fails(self):
        blob = crypto.encrypt_bytes(b"payload", self.key, "export")
        with self.assertRaises(Exception):
            crypto.decrypt_bytes(blob, self.key, "archive")
        with self.assertRaises(Exception):
            crypto.decrypt_bytes(blob, b"X" * 32, "export")
        tampered = blob[:-1] + bytes([blob[-1] ^ 1])
        with self.assertRaises(Exception):
            crypto.decrypt_bytes(tampered, self.key, "export")


@unittest.skipUnless(db.sqlcipher_available(), "sqlcipher3 not installed")
class SqlCipherTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, "enc.sqlite")
        self.key = b"D" * 32

    def tearDown(self):
        self._tmp.cleanup()

    def test_file_is_not_plain_sqlite_and_needs_the_key(self):
        conn = db.connect(self.path, device_key=self.key)
        conn.execute("CREATE TABLE t (v TEXT)")
        conn.execute("INSERT INTO t VALUES ('VEH-SECRET-ROW')")
        conn.commit()
        conn.close()
        head = open(self.path, "rb").read(16)
        self.assertNotEqual(head, b"SQLite format 3\x00")
        self.assertNotIn(b"VEH-SECRET-ROW", open(self.path, "rb").read())
        with self.assertRaises(sqlite3.DatabaseError):
            sqlite3.connect(self.path).execute("SELECT count(*) FROM t").fetchone()
        again = db.connect(self.path, device_key=self.key)
        self.assertEqual(again.execute("SELECT v FROM t").fetchone()[0], "VEH-SECRET-ROW")
        again.close()


if __name__ == "__main__":
    unittest.main()
