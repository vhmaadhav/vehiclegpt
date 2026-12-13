"""Retention: downsample raw per-second driver data into 1-minute rollups (kept 8 weeks / 56 days)
before purging raw rows older than RAW_DRIVER_DAYS (7 days).

Run periodically via systemd timer (deploy/systemd/vehiclegpt-retention.timer):
  python3 -m privacy.retention --db /path/to/store.sqlite
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time

from . import policy

ROLLUP_RETENTION_DAYS = 56  # 8 weeks of searchable 1-minute historical aggregates


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def _rollup_samples_in_tx(conn: sqlite3.Connection, cutoff_ts: float) -> int:
    """Downsample raw demo `samples` older than cutoff_ts into `rollups_1min` inside caller's transaction."""
    if not (_table_exists(conn, "samples") and _table_exists(conn, "rollups_1min")):
        return 0
    total = 0
    for sig in ("speed_kmh", "soc_pct", "battery_temp_c", "energy_kwh_100km", "range_km", "compressor_power_w"):
        cur = conn.execute(
            f"""
            INSERT INTO rollups_1min (source_id, minute_ts, signal_id, mean, n, min, max)
            SELECT
                source_id,
                CAST(ts / 60 AS INTEGER) * 60 AS minute_ts,
                ?,
                AVG({sig}),
                COUNT({sig}),
                MIN({sig}),
                MAX({sig})
            FROM samples
            WHERE ts < ? AND {sig} IS NOT NULL
            GROUP BY source_id, minute_ts
            ON CONFLICT(source_id, signal_id, minute_ts) DO UPDATE SET
                mean = excluded.mean,
                min = excluded.min,
                max = excluded.max,
                n = excluded.n
            """,
            (sig, cutoff_ts),
        )
        total += max(0, cur.rowcount)
    return total


def _rollup_ingest_in_tx(conn: sqlite3.Connection, cutoff_ts: float) -> int:
    """Downsample raw `ingest_signals` older than cutoff_ts into `ingest_rollups_1min` inside caller's transaction."""
    if not (_table_exists(conn, "ingest_signals") and _table_exists(conn, "ingest_rollups_1min")):
        return 0
    cur = conn.execute(
        """
        INSERT INTO ingest_rollups_1min
            (source_id, vss_path, bucket_ts, unit, source_protocol, mean_val, min_val, max_val, sample_count)
        SELECT
            source_id,
            vss_path,
            CAST(ts / 60 AS INTEGER) * 60 AS bucket_ts,
            MIN(unit),
            MIN(source_protocol),
            AVG(value),
            MIN(value),
            MAX(value),
            COUNT(*)
        FROM ingest_signals
        WHERE ts < ?
        GROUP BY source_id, vss_path, bucket_ts
        ON CONFLICT(source_id, vss_path, bucket_ts) DO UPDATE SET
            mean_val = ((ingest_rollups_1min.mean_val * ingest_rollups_1min.sample_count)
                        + (excluded.mean_val * excluded.sample_count))
                       / (ingest_rollups_1min.sample_count + excluded.sample_count),
            min_val = MIN(ingest_rollups_1min.min_val, excluded.min_val),
            max_val = MAX(ingest_rollups_1min.max_val, excluded.max_val),
            sample_count = ingest_rollups_1min.sample_count + excluded.sample_count
        """,
        (cutoff_ts,),
    )
    return max(0, cur.rowcount)


def purge_expired(
    conn: sqlite3.Connection,
    now_ts: float,
    raw_days: int = policy.RAW_DRIVER_DAYS,
    rollup_days: int = ROLLUP_RETENTION_DAYS,
) -> dict:
    """Atomically downsample expired raw rows into 1-min rollups (8 weeks) and delete the purged raw rows."""
    conn.execute("PRAGMA busy_timeout = 15000")
    cutoff = now_ts - raw_days * 86400
    rollup_cutoff = now_ts - rollup_days * 86400
    removed: dict[str, int] = {}
    with conn:
        samples_rolled = _rollup_samples_in_tx(conn, cutoff)
        ingest_rolled = _rollup_ingest_in_tx(conn, cutoff)
        for table, col in policy.RAW_TABLES_BY_TIME:
            if not _table_exists(conn, table):
                continue
            cur = conn.execute(f"DELETE FROM {table} WHERE {col} < ?", (cutoff,))
            removed[table] = cur.rowcount
        if _table_exists(conn, "ingest_rollups_1min"):
            cur = conn.execute("DELETE FROM ingest_rollups_1min WHERE bucket_ts < ?", (rollup_cutoff,))
            removed["ingest_rollups_1min_expired"] = cur.rowcount
        if _table_exists(conn, "rollups_1min"):
            cur = conn.execute("DELETE FROM rollups_1min WHERE minute_ts < ?", (rollup_cutoff,))
            removed["rollups_1min_expired"] = cur.rowcount
    if samples_rolled:
        removed["rollups_1min_upserted"] = samples_rolled
    if ingest_rolled:
        removed["ingest_rollups_1min_upserted"] = ingest_rolled
    return removed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", required=True)
    ap.add_argument("--now-ts", type=float, default=None)
    ap.add_argument("--raw-days", type=int, default=policy.RAW_DRIVER_DAYS)
    ap.add_argument("--rollup-days", type=int, default=ROLLUP_RETENTION_DAYS)
    args = ap.parse_args(argv)
    now_ts = args.now_ts if args.now_ts is not None else time.time()
    conn = sqlite3.connect(args.db, timeout=30.0)
    try:
        res = purge_expired(conn, now_ts, raw_days=args.raw_days, rollup_days=args.rollup_days)
    finally:
        conn.close()
    print(json.dumps(res, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
