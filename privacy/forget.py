"""Forget driver data: `python3 -m privacy.forget --db PATH --trips|--all|--preferences [--dry-run] [--yes]`.

--trips        deletes per-trip driver data: samples, ingest signals, pre-event frames, detected
               anomalies and trip summaries. Events (the ledger of DTCs, ADAS and camera triggers) stay.
--all          also deletes the event ledger, the 1-minute rollups, and driver preferences stored in
               demo/preferences.py's preferences SQLite store (all profiles, or --profile ID). Schema
               and the signal/event catalogue stay. The device key is NOT deleted (delete
               ~/.vehiclegpt/device.key yourself only if the pseudonyms must become unlinkable).
--preferences  deletes only driver preferences from the preferences store (no telemetry tables touched).
Destructive: without --yes (or with --dry-run) it only prints the counts.
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys

from . import db as pdb
from . import policy


def _tables(args) -> tuple[str, ...]:
    if getattr(args, "preferences", False):
        return ()
    tables = policy.PER_TRIP_TABLES
    if args.all:
        tables = tables + policy.EVENT_TABLES + policy.AGGREGATE_TABLES
    return tables


def _default_prefs_path() -> str:
    try:
        from demo import preferences as prefs_mod
        return prefs_mod.default_path()
    except Exception:
        return os.environ.get("VGPT_PREFERENCES_PATH") or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "demo", "data", "preferences.sqlite",
        )


def forget_preferences(
    prefs_path: str | None = None,
    *,
    profile: str | None = None,
    apply: bool,
    device_key: bytes | None = None,
) -> dict[str, int]:
    """Count or delete driver preferences from Claude's preferences store.

    When ``profile`` is given, only that profile's rows are affected; when None,
    every profile's rows in ``driver_preferences`` are counted/deleted.
    """
    path = prefs_path or _default_prefs_path()
    if not path or not os.path.exists(path):
        return {"driver_preferences": 0}
    conn = pdb.connect(path, device_key=device_key)
    try:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='driver_preferences'"
        ).fetchone()
        if exists is None:
            return {"driver_preferences": 0}
        if profile is not None:
            n = conn.execute(
                "SELECT count(*) FROM driver_preferences WHERE profile_id = ?",
                (profile,),
            ).fetchone()[0]
            if apply and n:
                with conn:
                    conn.execute(
                        "DELETE FROM driver_preferences WHERE profile_id = ?",
                        (profile,),
                    )
                conn.execute("VACUUM")
        else:
            n = conn.execute("SELECT count(*) FROM driver_preferences").fetchone()[0]
            if apply and n:
                with conn:
                    conn.execute("DELETE FROM driver_preferences")
                conn.execute("VACUUM")
    finally:
        conn.close()
    return {"driver_preferences": int(n)}


def forget(
    conn: sqlite3.Connection,
    tables: tuple[str, ...],
    *,
    apply: bool,
    prefs_path: str | None = None,
    profile: str | None = None,
    include_preferences: bool = False,
    device_key: bytes | None = None,
) -> dict:
    existing = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    counts = {}
    for t in tables:
        if t not in existing:
            continue
        counts[t] = conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
    if apply and counts:
        with conn:
            for t in counts:
                conn.execute(f"DELETE FROM {t}")
        conn.execute("VACUUM")
    if include_preferences or prefs_path is not None:
        pref_counts = forget_preferences(
            prefs_path, profile=profile, apply=apply, device_key=device_key
        )
        counts.update(pref_counts)
    return counts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m privacy.forget", description=__doc__.splitlines()[0])
    ap.add_argument("--db", required=False, default=None, help="telemetry store file (required for --trips / --all)")
    ap.add_argument("--prefs-db", default=None, help="driver preferences store (defaults to VGPT_PREFERENCES_PATH / demo/data/preferences.sqlite)")
    ap.add_argument("--profile", default=None, help="limit preference wipe to one profile id (default: all profiles)")
    scope = ap.add_mutually_exclusive_group(required=True)
    scope.add_argument("--trips", action="store_true", help="forget per-trip driver data")
    scope.add_argument("--all", action="store_true", help="forget all driver data, event ledger, and preferences")
    scope.add_argument("--preferences", action="store_true", help="forget driver preferences only")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true", help="actually delete (required)")
    args = ap.parse_args(argv)
    if not args.preferences and not args.db:
        ap.error("--db is required unless --preferences is used alone")
    apply = args.yes and not args.dry_run
    if args.preferences:
        counts = forget_preferences(args.prefs_db, profile=args.profile, apply=apply)
        label = "preferences"
    else:
        conn = pdb.connect(args.db)
        try:
            counts = forget(
                conn,
                _tables(args),
                apply=apply,
                prefs_path=args.prefs_db,
                profile=args.profile,
                include_preferences=bool(args.all),
            )
        finally:
            conn.close()
        label = "all" if args.all else "trips"
    mode = "DELETED" if apply else "would delete (no change; add --yes)"
    print(f"forget --{label}: {mode}")
    for t, n in counts.items():
        print(f"  {t}: {n} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
