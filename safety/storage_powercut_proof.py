"""Proof 5: SQLite WAL + synchronous=FULL power-cut recovery (SIGKILL), retention pruning,
and indexed/rollup query latency gates.

Checks:
  A  SIGKILL mid-transaction on a WAL + synchronous=FULL writer:
       - integrity_check == 'ok'
       - 100% of committed batches survive; 0 partial uncommitted rows appear
  B  Retention pruning (drop raw samples > 3 days old while keeping rollups_1min & pre_event_frames):
       - 21-day daily means remain bit-identical; pre-event frames remain intact
  C  Query latency gates on demo/data/vehicle_demo.sqlite:
       - 50 indexed queries p95 < 100 ms; 50 rollup/analytics queries p95 < 250 ms
  D  Measured store footprint and row counts.

Run: python3 -B safety/storage_powercut_proof.py
Output saved to: results/safety/storage_powercut_proof.txt
"""
from __future__ import annotations

import os
import shutil
import signal
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import FAIL, PASS, REPO, Report  # noqa: E402

if REPO not in sys.path:
    sys.path.insert(0, REPO)

from demo import store, tools  # noqa: E402

NAME = "storage_powercut_proof"
CMD = "python3 -B safety/storage_powercut_proof.py"

_CHILD_WRITER = r"""
import sqlite3, sys, time
db_path = sys.argv[1]
conn = sqlite3.connect(db_path)
conn.execute("PRAGMA journal_mode=WAL")
conn.execute("PRAGMA synchronous=FULL")
conn.execute("CREATE TABLE IF NOT EXISTS telemetry (batch_id INTEGER NOT NULL, seq INTEGER NOT NULL, val REAL NOT NULL)")
conn.commit()
for batch in range(1000):
    conn.execute("BEGIN IMMEDIATE")
    for seq in range(5):
        conn.execute("INSERT INTO telemetry VALUES (?,?,?)", (batch, seq, batch * 10.0 + seq))
    conn.commit()
    print(f"COMMITTED:{batch}", flush=True)
    # Open an uncommitted transaction and linger so SIGKILL hits mid-write
    conn.execute("BEGIN IMMEDIATE")
    conn.execute("INSERT INTO telemetry VALUES (?,?,?)", (batch + 100000, 0, -999.0))
    time.sleep(0.02)
    conn.rollback()
"""


def _p95(vals: list[float]) -> float:
    s = sorted(vals)
    return s[min(len(s) - 1, int(0.95 * len(s)))]


def main() -> int:
    rep = Report(NAME, "Proof 5: SQLite WAL + synchronous=FULL SIGKILL power-cut recovery, retention & latency", CMD)
    workdir = tempfile.mkdtemp(prefix="safety-storage-")
    fails = 0
    try:
        # ---- Check A: SIGKILL mid-transaction ----------------------------------
        pw_db = os.path.join(workdir, "powercut.sqlite")
        proc = subprocess.Popen(
            [sys.executable, "-c", _CHILD_WRITER, pw_db],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        committed: list[int] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            if line.startswith("COMMITTED:"):
                committed.append(int(line.split(":", 1)[1]))
                if len(committed) >= 25:
                    break
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)

        con = sqlite3.connect(pw_db)
        integrity = con.execute("PRAGMA integrity_check").fetchone()[0]
        batches = sorted(r[0] for r in con.execute("SELECT DISTINCT batch_id FROM telemetry"))
        partial_rows = con.execute("SELECT COUNT(*) FROM telemetry WHERE batch_id >= 100000").fetchone()[0]
        row_counts = con.execute("SELECT COUNT(*) FROM telemetry").fetchone()[0]
        con.close()

        a_ok = (integrity == "ok" and batches == committed and partial_rows == 0 and row_counts == len(committed) * 5)
        if not a_ok:
            fails += 1
        rep.line("== Check A: SIGKILL mid-transaction power-cut test ==")
        rep.line(f"  committed batches before SIGKILL : {len(committed)} (0..{committed[-1]})")
        rep.line(f"  PRAGMA integrity_check           : {integrity}")
        rep.line(f"  recovered batches                : {len(batches)} (matches committed={batches == committed})")
        rep.line(f"  uncommitted orphan rows          : {partial_rows}")
        rep.line(f"  verdict                          : {'PASS' if a_ok else 'FAIL'}")
        rep.line("")

        # ---- Check B: Retention pruning while preserving rollups ----------------
        demo_src = os.path.join(REPO, "demo", "data", "vehicle_demo.sqlite")
        ret_db = os.path.join(workdir, "retention.sqlite")
        shutil.copyfile(demo_src, ret_db)

        r0 = store.Reader(ret_db)
        before_env = tools.run(r0, "signal_daily_mean", {
            "signal": "soc_pct", "start_day": "2026-10-01", "end_day": "2026-10-21"}, "synthetic")
        r0.close()

        rw = sqlite3.connect(ret_db)
        rw.execute("PRAGMA journal_mode=WAL")
        rw.execute("PRAGMA synchronous=FULL")
        raw_before = rw.execute("SELECT COUNT(*) FROM samples WHERE source_id='synthetic-v1'").fetchone()[0]
        pre_before = rw.execute("SELECT COUNT(*) FROM pre_event_frames").fetchone()[0]
        max_ts = rw.execute("SELECT MAX(ts) FROM samples WHERE source_id='synthetic-v1'").fetchone()[0]
        cutoff = max_ts - 3 * 86400
        with rw:
            rw.execute("DELETE FROM samples WHERE source_id='synthetic-v1' AND ts < ?", (cutoff,))
        rw.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        rw.execute("VACUUM")
        raw_after = rw.execute("SELECT COUNT(*) FROM samples WHERE source_id='synthetic-v1'").fetchone()[0]
        pre_after = rw.execute("SELECT COUNT(*) FROM pre_event_frames").fetchone()[0]
        rw.close()

        r1 = store.Reader(ret_db)
        after_env = tools.run(r1, "signal_daily_mean", {
            "signal": "soc_pct", "start_day": "2026-10-01", "end_day": "2026-10-21"}, "synthetic")
        r1.close()

        b_ok = (before_env["value"] == after_env["value"] and raw_after < raw_before and pre_before == pre_after)
        if not b_ok:
            fails += 1
        rep.line("== Check B: Raw sample retention pruning (keep last 3 days raw + full 21-day rollups) ==")
        rep.line(f"  synthetic-v1 raw samples         : {raw_before} -> {raw_after}")
        rep.line(f"  21-day daily mean match          : {before_env['value'] == after_env['value']} ({len(after_env['value'])} days)")
        rep.line(f"  pre_event_frames preserved       : {pre_before} -> {pre_after}")
        rep.line(f"  verdict                          : {'PASS' if b_ok else 'FAIL'}")
        rep.line("")

        # ---- Check C: Query latency gates ---------------------------------------
        rd = store.Reader(demo_src)
        idx_ms, rol_ms = [], []
        idx_cases = [
            ("signal_before_event", {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-05", "minutes_before": 15, "signal": "battery_temp_c"}, "synthetic"),
            ("pre_event_replay", {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-06", "window_s": 180}, "ev_diag"),
        ]
        rol_cases = [
            ("signal_daily_mean", {"signal": "soc_pct", "start_day": "2026-10-01", "end_day": "2026-10-21"}, "synthetic"),
            ("largest_daily_drop", {"signal": "range_km", "start_day": "2026-10-01", "end_day": "2026-10-28"}, "ev_diag"),
            ("explain_change", {"signal": "range_km", "start_day": "2026-10-01", "end_day": "2026-10-28"}, "ev_diag"),
        ]
        for i in range(50):
            t, a, v = idx_cases[i % len(idx_cases)]
            t0 = time.perf_counter()
            tools.run(rd, t, a, v)
            idx_ms.append((time.perf_counter() - t0) * 1000.0)
        for i in range(50):
            t, a, v = rol_cases[i % len(rol_cases)]
            t0 = time.perf_counter()
            tools.run(rd, t, a, v)
            rol_ms.append((time.perf_counter() - t0) * 1000.0)
        rd.close()

        idx_p50, idx_p95 = statistics.median(idx_ms), _p95(idx_ms)
        rol_p50, rol_p95 = statistics.median(rol_ms), _p95(rol_ms)
        c_ok = idx_p95 < 100.0 and rol_p95 < 250.0
        if not c_ok:
            fails += 1
        rep.line("== Check C: Query latency gates (n=50 indexed, n=50 rollup/attribution) ==")
        rep.line(f"  indexed queries  (gate p95<100ms): p50={idx_p50:.2f} ms, p95={idx_p95:.2f} ms, max={max(idx_ms):.2f} ms")
        rep.line(f"  rollup/OLS query (gate p95<250ms): p50={rol_p50:.2f} ms, p95={rol_p95:.2f} ms, max={max(rol_ms):.2f} ms")
        rep.line(f"  verdict                          : {'PASS' if c_ok else 'FAIL'}")
        rep.line("")

        # ---- Check D: Footprint -------------------------------------------------
        db_bytes = os.path.getsize(demo_src)
        c0 = sqlite3.connect(demo_src)
        counts = {tbl: c0.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
                  for tbl in ("samples", "rollups_1min", "events", "trips", "pre_event_frames", "detected_anomalies")}
        c0.close()
        rep.line("== Check D: Measured SQLite store footprint ==")
        rep.line(f"  vehicle_demo.sqlite size         : {db_bytes / (1024*1024):.2f} MiB ({db_bytes} bytes)")
        rep.line(f"  row counts                       : {counts}")

        if fails == 0:
            return rep.finish(PASS, (
                f"SIGKILL recovery intact ({len(batches)}/{len(committed)} batches, 0 orphans); "
                f"retention preserves 21-day rollups; indexed p95={idx_p95:.2f}ms, rollup p95={rol_p95:.2f}ms"))
        return rep.finish(FAIL, f"{fails} storage checks failed")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
