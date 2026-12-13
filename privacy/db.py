"""Opening the store. Plain SQLite by default; SQLCipher when a device-derived key is supplied.

Encryption at rest with SQLCipher is opt-in: callers pass `key`, or the ingest writer reads
$VEHICLEGPT_DB_ENCRYPT=1 (see ingest/router.py). Readers that use the stock sqlite3 module
(demo/store.py's read-only reader) cannot open a SQLCipher file; they need the same key path.
"""
from __future__ import annotations

import os
import sqlite3

from . import keys


def sqlcipher_available() -> bool:
    try:
        import sqlcipher3.dbapi2  # noqa: F401
    except ImportError:
        return False
    return True


def db_key(device_key: bytes) -> bytes:
    return keys.subkey(device_key, "sqlcipher-db")


def connect(path: str, *, device_key: bytes | None = None, readonly: bool = False):
    """Return a connection. Uses SQLCipher when device_key is passed or VEHICLEGPT_DB_ENCRYPT=1."""
    if device_key is None and os.environ.get("VEHICLEGPT_DB_ENCRYPT") == "1":
        device_key = keys.load_or_create(os.environ.get("VEHICLEGPT_DEVICE_KEY"))
    if device_key is None:
        if readonly:
            return sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        return sqlite3.connect(path)
    try:
        import sqlcipher3.dbapi2 as sqlcipher
    except ImportError as exc:
        raise RuntimeError("SQLCipher requested but sqlcipher3 is not installed") from exc
    conn = sqlcipher.connect(path)
    conn.execute("PRAGMA key = \"x'" + db_key(device_key).hex() + "'\"")
    conn.execute("SELECT count(*) FROM sqlite_master").fetchone()  # fails here on a wrong key
    if readonly:
        conn.execute("PRAGMA query_only=ON")
    return conn
