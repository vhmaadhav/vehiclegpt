"""Privacy overhead on the store write path and on reads: OFF vs VIN pseudonym + scrub vs
pseudonym + SQLCipher (the three modes the code supports).

Measures the store write path (ingest.router.write on pre-decoded records, one transaction per
500-record batch) and read latency (a per-signal range aggregate, the shape demo/store.py's reader
uses). It does not measure the radio/CAN side or the LLM. Writes JSON to --out.

Run: python3 -m privacy.bench_overhead --n 200000 --label laptop --out results/privacy/overhead_laptop.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import resource
import shutil
import sqlite3
import statistics
import sys
import tempfile
import time

from demo import catalogue as cat
from demo import store as demo_store
from ingest import router
from ingest.base import Normalised
from privacy import db as pdb
from privacy import keys

VIN = "5YJ3E1EA7KF317000"   # test VIN
PATHS = ["Vehicle.Speed", "Vehicle.Powertrain.TractionBattery.StateOfCharge.Current",
         "Vehicle.Powertrain.TractionBattery.Temperature", "Vehicle.Demo.Compressor.Power"]
MODES = ("off", "pseudonym_scrub", "pseudonym_scrub_sqlcipher")


def _records(n: int, seed: int = 7):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        out.append(Normalised(cat.BASE_TS + i * 0.01, "can_fd", PATHS[i % len(PATHS)],
                              round(rng.uniform(0, 100), 2), "%", f"can_fd id=0x300 seq={i}"))
    return out


def _open(mode: str, path: str, device_key: bytes):
    if mode == "pseudonym_scrub_sqlcipher":
        conn = pdb.connect(path, device_key=device_key)
    else:
        conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=FULL")
    return conn


def run_mode(mode: str, n: int, workdir: str, device_key: bytes, repeat: int = 0, batch: int = 500) -> dict:
    if mode == "off":
        os.environ.pop("VEHICLEGPT_VIN", None)
    else:
        os.environ["VEHICLEGPT_VIN"] = VIN
    router._device_key.cache_clear()
    path = os.path.join(workdir, f"{mode}-{repeat}.sqlite")
    conn = _open(mode, path, device_key)
    conn.executescript(demo_store.SCHEMA)
    router.ensure_schema(conn)
    router.register_sources(conn, ["can_fd"])
    recs = _records(n)
    t0 = time.perf_counter()
    for i in range(0, n, batch):
        router.write(conn, recs[i:i + batch])
    write_s = time.perf_counter() - t0
    stored = conn.execute("SELECT count(*) FROM ingest_signals").fetchone()[0]
    # read latency: per-signal aggregate over a time range, 300 repetitions
    lat = []
    for k in range(300):
        p = PATHS[k % len(PATHS)]
        lo = cat.BASE_TS + (k * 37 % max(1, n // 100)) * 0.5
        t1 = time.perf_counter()
        conn.execute("SELECT avg(value), count(*) FROM ingest_signals WHERE vss_path=? AND ts BETWEEN ? AND ?",
                     (p, lo, lo + 600)).fetchall()
        lat.append((time.perf_counter() - t1) * 1000.0)
    conn.close()
    size = os.path.getsize(path)
    return {"mode": mode, "records": n, "stored_signal_rows": stored,
            "write_s": round(write_s, 3), "write_records_per_s": round(n / write_s, 0),
            "read_p50_ms": round(statistics.median(lat), 3),
            "read_p95_ms": round(sorted(lat)[int(0.95 * len(lat)) - 1], 3),
            "store_bytes": size}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--label", default=platform.node())
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args(argv)
    tmp = tempfile.mkdtemp(prefix="privbench-")
    device_key = keys.load_or_create(os.path.join(tmp, "device.key"))
    results = {"label": args.label, "python": sys.version.split()[0], "machine": platform.machine(),
               "sqlcipher": pdb.sqlcipher_available(), "runs": []}
    try:
        for r in range(args.repeats):
            for mode in MODES:
                if mode == "pseudonym_scrub_sqlcipher" and not pdb.sqlcipher_available():
                    results["runs"].append({"mode": mode, "skipped": "sqlcipher3 not installed", "repeat": r})
                    print(json.dumps(results["runs"][-1]), flush=True)
                    continue
                row = run_mode(mode, args.n, tmp, device_key, repeat=r)
                row["repeat"] = r
                results["runs"].append(row)
                print(json.dumps(row), flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        os.environ.pop("VEHICLEGPT_VIN", None)
    summary = {}
    for mode in MODES:
        rows = [x for x in results["runs"] if x["mode"] == mode and "skipped" not in x]
        if not rows:
            summary[mode] = {"skipped": "not run on this machine"}
            continue
        summary[mode] = {
            "write_records_per_s_median": statistics.median(x["write_records_per_s"] for x in rows),
            "read_p50_ms_median": statistics.median(x["read_p50_ms"] for x in rows),
            "read_p95_ms_median": statistics.median(x["read_p95_ms"] for x in rows),
            "store_bytes": rows[0]["store_bytes"]}
    results["summary"] = summary
    results["maxrss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, sort_keys=True)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
