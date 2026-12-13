"""Tiered SQLite WAL rollup engine (Phase A5 / Analytics #1).

Tiers:
  - `samples`      : raw high-rate samples, 7-day retention, index `(vin, signal, ts)` + `(vin, ts)`
  - `rollups_1min` : 1-minute min/max/avg/count, 8+ weeks, index `(vin, signal, bucket_ts)` + `(vin, bucket_ts)`
  - `rollups_1hr`  : 1-hour min/max/avg/count, 8+ weeks, index `(vin, signal, bucket_ts)` + `(vin, bucket_ts)`
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from demo.downsample import minmax_lttb

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS samples (
    vin TEXT NOT NULL,
    ts REAL NOT NULL,
    signal TEXT NOT NULL,
    value REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_samples_vin_ts ON samples(vin, ts);
CREATE INDEX IF NOT EXISTS idx_samples_vin_sig_ts ON samples(vin, signal, ts);

CREATE TABLE IF NOT EXISTS rollups_1min (
    vin TEXT NOT NULL,
    bucket_ts INTEGER NOT NULL,
    signal TEXT NOT NULL,
    min_val REAL NOT NULL,
    max_val REAL NOT NULL,
    avg_val REAL NOT NULL,
    n_samples INTEGER NOT NULL,
    PRIMARY KEY (vin, signal, bucket_ts)
);
CREATE INDEX IF NOT EXISTS idx_r1m_vin_ts ON rollups_1min(vin, bucket_ts);

CREATE TABLE IF NOT EXISTS rollups_1hr (
    vin TEXT NOT NULL,
    bucket_ts INTEGER NOT NULL,
    signal TEXT NOT NULL,
    min_val REAL NOT NULL,
    max_val REAL NOT NULL,
    avg_val REAL NOT NULL,
    n_samples INTEGER NOT NULL,
    PRIMARY KEY (vin, signal, bucket_ts)
);
CREATE INDEX IF NOT EXISTS idx_r1h_vin_ts ON rollups_1hr(vin, bucket_ts);
"""


def init_tiered_db(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(SCHEMA_SQL)
    return conn


def apply_tiered_retention(
    conn: sqlite3.Connection,
    now_ts: float,
    *,
    raw_days: int = 7,
    rollup_days: int = 56,
) -> dict[str, int]:
    """Atomically roll up samples older than raw_days into 1-min and 1-hr tiers and prune old rows."""
    raw_cutoff = float(now_ts) - raw_days * 86400.0
    rollup_cutoff = int(now_ts - rollup_days * 86400.0)

    with conn:
        # 1. Populate 1-minute rollups from samples
        c1 = conn.execute(
            """
            INSERT INTO rollups_1min (vin, bucket_ts, signal, min_val, max_val, avg_val, n_samples)
            SELECT vin, CAST(ts / 60 AS INTEGER) * 60 AS bts, signal,
                   MIN(value), MAX(value), AVG(value), COUNT(*)
            FROM samples
            GROUP BY vin, signal, bts
            ON CONFLICT(vin, signal, bucket_ts) DO UPDATE SET
                min_val = MIN(rollups_1min.min_val, excluded.min_val),
                max_val = MAX(rollups_1min.max_val, excluded.max_val),
                avg_val = (rollups_1min.avg_val * rollups_1min.n_samples + excluded.avg_val * excluded.n_samples)
                          / (rollups_1min.n_samples + excluded.n_samples),
                n_samples = rollups_1min.n_samples + excluded.n_samples
            """
        )
        # 2. Populate 1-hour rollups from 1-minute rollups
        c2 = conn.execute(
            """
            INSERT INTO rollups_1hr (vin, bucket_ts, signal, min_val, max_val, avg_val, n_samples)
            SELECT vin, (bucket_ts / 3600) * 3600 AS hts, signal,
                   MIN(min_val), MAX(max_val),
                   SUM(avg_val * n_samples) / SUM(n_samples),
                   SUM(n_samples)
            FROM rollups_1min
            GROUP BY vin, signal, hts
            ON CONFLICT(vin, signal, bucket_ts) DO UPDATE SET
                min_val = MIN(rollups_1hr.min_val, excluded.min_val),
                max_val = MAX(rollups_1hr.max_val, excluded.max_val),
                avg_val = excluded.avg_val,
                n_samples = excluded.n_samples
            """
        )
        # 3. Prune raw samples older than raw_days and rollups older than rollup_days
        d_raw = conn.execute("DELETE FROM samples WHERE ts < ?", (raw_cutoff,)).rowcount
        d_1m = conn.execute("DELETE FROM rollups_1min WHERE bucket_ts < ?", (rollup_cutoff,)).rowcount
        d_1h = conn.execute("DELETE FROM rollups_1hr WHERE bucket_ts < ?", (rollup_cutoff,)).rowcount

    return {
        "r1m_upserted": c1.rowcount,
        "r1h_upserted": c2.rowcount,
        "raw_pruned": d_raw,
        "r1m_pruned": d_1m,
        "r1h_pruned": d_1h,
    }


def query_chart_series(
    conn: sqlite3.Connection,
    vin: str,
    signal: str,
    start_ts: float,
    end_ts: float,
    *,
    target_points: int = 500,
) -> dict[str, Any]:
    """Query optimal tier for [start_ts, end_ts] and downsample with min/max + LTTB."""
    span_s = max(0.0, float(end_ts) - float(start_ts))
    if span_s <= 6 * 3600:
        tier = "samples"
        rows = conn.execute(
            "SELECT ts, value FROM samples WHERE vin = ? AND signal = ? AND ts >= ? AND ts <= ? ORDER BY ts",
            (vin, signal, start_ts, end_ts),
        ).fetchall()
        pts = [(float(t), float(v)) for t, v in rows]
        sampled = minmax_lttb(pts, target_points=target_points)
    elif span_s <= 7 * 86400:
        tier = "rollups_1min"
        rows = conn.execute(
            "SELECT bucket_ts, min_val, max_val FROM rollups_1min WHERE vin = ? AND signal = ? AND bucket_ts >= ? AND bucket_ts <= ? ORDER BY bucket_ts",
            (vin, signal, int(start_ts), int(end_ts)),
        ).fetchall()
        # Emit both min and max per bucket so spikes inside 1-min buckets are never lost
        pts = []
        for bts, mn, mx in rows:
            pts.append((float(bts), float(mn)))
            if mx != mn:
                pts.append((float(bts) + 30.0, float(mx)))
        sampled = minmax_lttb(pts, target_points=target_points)
    else:
        tier = "rollups_1hr"
        rows = conn.execute(
            "SELECT bucket_ts, min_val, max_val FROM rollups_1hr WHERE vin = ? AND signal = ? AND bucket_ts >= ? AND bucket_ts <= ? ORDER BY bucket_ts",
            (vin, signal, int(start_ts), int(end_ts)),
        ).fetchall()
        pts = []
        for bts, mn, mx in rows:
            pts.append((float(bts), float(mn)))
            if mx != mn:
                pts.append((float(bts) + 1800.0, float(mx)))
        sampled = minmax_lttb(pts, target_points=target_points)

    return {
        "tier": tier,
        "raw_rows_read": len(rows),
        "points_returned": len(sampled),
        "points": sampled,
    }
