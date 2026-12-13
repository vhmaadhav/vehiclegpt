#!/usr/bin/env python3
"""Phase A5 Benchmark: 4-week tiered SQLite WAL rollups + Min/Max+LTTB spike retention.

Builds a 28-day fixture (raw 7d retained, 1-min and 1-hr rollups for 4 weeks) with 10 injected
transient spikes, verifies EXPLAIN QUERY PLAN index usage, measures 50 multi-week queries (p50/p95),
and verifies 100% injected-spike retention at ~500 chart points.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import random
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import eval_fast_call_accuracy as ev  # noqa: E402
from bench import run_manifest  # noqa: E402
from privacy import tiered_rollups as tr  # noqa: E402


def run_benchmark(out_path: str | Path, *, target_points: int = 500) -> dict:
    with run_manifest.SystemTelemetrySampler(repack=None, threads=1) as sampler:
        with tempfile.TemporaryDirectory(prefix="vgpt_a5_") as td:
            db_p = Path(td) / "a5_4week.sqlite"
            conn = tr.init_tiered_db(db_p)
            now_ts = 1793000000.0
            start_4w = now_ts - 28 * 86400.0
            vin = "VIN_PSEUDO_01"

            # Populate 28 days of 1-minute rollup baseline (40,320 rows) + 7 days of raw samples
            rng = random.Random(42)
            r1m_rows = []
            injected_spikes: list[tuple[int, float]] = []
            spike_minutes = {int((start_4w + d * 86400.0 + 43200) // 60) * 60 for d in range(2, 27, 3)}
            for m in range(28 * 1440):
                bts = int((start_4w // 60) * 60) + m * 60
                base = 28.0 + 4.0 * math.sin(m / 180.0) + rng.uniform(-0.3, 0.3)
                mn = base - 0.5
                mx = base + 0.5
                if bts in spike_minutes:
                    mx = 63.5  # injected thermal spike!
                    injected_spikes.append((bts, mx))
                r1m_rows.append((vin, bts, "battery_temp_c", round(mn, 2), round(mx, 2), round(base, 2), 60))

            with conn:
                conn.executemany(
                    "INSERT INTO rollups_1min (vin, bucket_ts, signal, min_val, max_val, avg_val, n_samples) VALUES (?,?,?,?,?,?,?)",
                    r1m_rows,
                )
                # Populate 7 days of raw samples at 1/10s (60,480 rows) + 1 day older than 7d to test pruning
                raw_rows = []
                for s in range(-86400, 7 * 86400, 10):
                    ts = (now_ts - 7 * 86400.0) + s
                    raw_rows.append((vin, ts, "battery_temp_c", 29.0 + rng.uniform(-0.5, 0.5)))
                conn.executemany("INSERT INTO samples (vin, ts, signal, value) VALUES (?,?,?,?)", raw_rows)

            t_ret0 = time.perf_counter()
            ret_stats = tr.apply_tiered_retention(conn, now_ts, raw_days=7, rollup_days=56)
            ret_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)

            # Check EXPLAIN QUERY PLAN for all 3 tiers
            eqp = {}
            for tier, sql in (
                ("samples", "EXPLAIN QUERY PLAN SELECT ts, value FROM samples WHERE vin=? AND signal=? AND ts>=? AND ts<=? ORDER BY ts"),
                ("rollups_1min", "EXPLAIN QUERY PLAN SELECT bucket_ts, min_val, max_val FROM rollups_1min WHERE vin=? AND signal=? AND bucket_ts>=? AND bucket_ts<=? ORDER BY bucket_ts"),
                ("rollups_1hr", "EXPLAIN QUERY PLAN SELECT bucket_ts, min_val, max_val FROM rollups_1hr WHERE vin=? AND signal=? AND bucket_ts>=? AND bucket_ts<=? ORDER BY bucket_ts"),
            ):
                eqp[tier] = [str(r[-1]) for r in conn.execute(sql, (vin, "battery_temp_c", start_4w, now_ts)).fetchall()]

            # Run 50 multi-week queries (4-week span, 7-day span, 4-hour span)
            q_4w_ms, q_7d_ms, q_4h_ms = [], [], []
            last_4w_res = None
            for i in range(50):
                t0 = time.perf_counter()
                res4w = tr.query_chart_series(conn, vin, "battery_temp_c", start_4w, now_ts, target_points=target_points)
                q_4w_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))
                last_4w_res = res4w

                t0 = time.perf_counter()
                tr.query_chart_series(conn, vin, "battery_temp_c", now_ts - 7 * 86400.0, now_ts, target_points=target_points)
                q_7d_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))

                t0 = time.perf_counter()
                tr.query_chart_series(conn, vin, "battery_temp_c", now_ts - 4 * 3600.0, now_ts, target_points=target_points)
                q_4h_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))

            # Verify injected-spike retention in the downsampled ~500-point 4-week chart
            pts_4w = last_4w_res["points"]
            retained_spikes = 0
            for bts, sval in injected_spikes:
                if any(abs(t - bts) <= 3600.0 and v >= sval - 0.01 for t, v in pts_4w):
                    retained_spikes += 1
            conn.close()

    tel = sampler.summary()
    out = {
        "schema": "vehiclegpt.phase_a5_analytics.v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "fixture_days": 28,
        "target_points": target_points,
        "retention_ms": ret_ms,
        "retention_stats": ret_stats,
        "explain_query_plan": eqp,
        "query_4w_rollups_1hr": {
            "n": len(q_4w_ms),
            "p50_ms": ev._quantile(q_4w_ms, 0.50),
            "p95_ms": ev._quantile(q_4w_ms, 0.95),
            "points_returned": last_4w_res["points_returned"],
            "raw_rows_read": last_4w_res["raw_rows_read"],
        },
        "query_7d_rollups_1min": {
            "n": len(q_7d_ms),
            "p50_ms": ev._quantile(q_7d_ms, 0.50),
            "p95_ms": ev._quantile(q_7d_ms, 0.95),
        },
        "query_4h_samples": {
            "n": len(q_4h_ms),
            "p50_ms": ev._quantile(q_4h_ms, 0.50),
            "p95_ms": ev._quantile(q_4h_ms, 0.95),
        },
        "injected_spikes_total": len(injected_spikes),
        "injected_spikes_retained": retained_spikes,
        "spike_retention_rate": round(retained_spikes / max(1, len(injected_spikes)), 4),
        "telemetry": tel,
    }
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    run_manifest.write_manifest(
        out_p.with_name(out_p.stem + ".run-manifest.json"),
        harness_path=Path(__file__),
        telemetry=tel,
        extra={"stage": "A5", "fixture_days": 28, "target_points": target_points},
    )
    print(f"A5 DONE | 4w p50={out['query_4w_rollups_1hr']['p50_ms']}ms p95={out['query_4w_rollups_1hr']['p95_ms']}ms "
          f"| 7d p95={out['query_7d_rollups_1min']['p95_ms']}ms | spikes={retained_spikes}/{len(injected_spikes)} "
          f"| pts={last_4w_res['points_returned']}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase A5 tiered rollup + downsampling benchmark.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-points", type=int, default=500)
    args = ap.parse_args(argv)
    run_benchmark(args.out, target_points=args.target_points)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
