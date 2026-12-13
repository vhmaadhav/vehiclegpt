#!/usr/bin/env python3
"""Canonical 8 Dec Pi 5 Benchmark & 30-Min Thermal/Memory Soak Harness.

Must be launched inside a verified 2 GiB / 0 swap / 2-core cgroup:
  systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 -p AllowedCPUs=2-3 \
    python3 -m bench.eval_canonical_pi5 \
      --binary /home/hermoine/vehiclegpt-r2perf/llama-server \
      --model ~/vehiclegpt-int/models/MiniCPM5-1B-fastcall-v2-Q4_0.gguf \
      --db demo/data/vehicle_demo.sqlite \
      --out results/pi5/canonical_8dec/canonical_summary.json

Produces:
  1. Capped 4-week tiered rollup latency proof (closes uncapped a5_analytics_4w gap).
  2. Shuffled n=100 mixed query block (R1 warm + R3 incident compact path n>=100).
  3. Continuous thermal/memory soak (default 30 min; --soak-minutes 0 to skip for dry run)
     logging memory.peak, clock_mhz min/median/max, temp_c, throttled_flags every 15 s.
  4. Refuses canonical_cap_verified=True unless memory.max == 2147483648 and swap.max == 0.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import eval_fast_call_accuracy as fast_ev  # noqa: E402
from bench import run_manifest  # noqa: E402
from demo import store as store_mod  # noqa: E402
from demo.agent import backend as agent_backend  # noqa: E402
from demo.agent import fast_call as fast_mod  # noqa: E402
from demo.llm import LlamaClient  # noqa: E402
from demo.pipeline import Pipeline  # noqa: E402
from privacy import tiered_rollups  # noqa: E402

R1_QUERIES = [
    "What was the average battery temperature on 2026-10-14?",
    "Compare city and highway energy consumption between 2026-10-01 and 2026-10-21.",
    "When did driving range show the largest drop between 2026-10-01 and 2026-10-21?",
    "Show all ADAS disengagement events between 2026-10-01 and 2026-10-21.",
    "Which fault codes are active right now?",
    "Give me a trip summary for 2026-10-14.",
    "Were there any SOME/IP service outages between 2026-10-01 and 2026-10-21?",
    "List anomalies between 2026-10-01 and 2026-10-21.",
]

R3_INCIDENT_QUERIES = [
    "What happened in the 180s before the battery overheating warning on 2026-10-14?",
    "Replay the 120 seconds before the ADAS disengagement on 2026-10-14.",
    "Why has driving range reduced between 2026-10-07 and 2026-10-21?",
    "What was battery temperature 15 minutes before the overheat warning on 2026-10-14?",
    "Any QNX system log errors before the overheat warning between 2026-10-13 and 2026-10-15?",
    "What happened in the 60s before the cruise state change on 2026-10-14?",
]


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 1)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _wait_health(url: str, timeout_s: float = 90.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"llama-server at {url} did not become healthy within {timeout_s}s")


def _bench_4w_rollups_capped() -> dict[str, Any]:
    """Run 4-week SQLite WAL tiered rollup query latency inside the active cgroup."""
    import math

    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "rollups_4w.sqlite"
        conn = tiered_rollups.init_tiered_db(db)
        try:
            now_ts = 1793000000.0
            start_4w = now_ts - 28 * 86400.0
            vin = "VIN_DEMO_01"
            rng = random.Random(42)
            r1m_rows = []
            injected_spikes: list[tuple[int, float]] = []
            spike_minutes = {int((start_4w + d * 86400.0 + 43200) // 60) * 60 for d in range(2, 27, 3)}
            for m in range(28 * 1440):
                bts = int((start_4w // 60) * 60) + m * 60
                base = 28.0 + 4.0 * math.sin(m / 180.0) + rng.uniform(-0.3, 0.3)
                mn, mx = base - 0.5, base + 0.5
                if bts in spike_minutes:
                    mx = 63.5
                    injected_spikes.append((bts, mx))
                r1m_rows.append((vin, bts, "battery_temp_c", round(mn, 2), round(mx, 2), round(base, 2), 60))
            with conn:
                conn.executemany(
                    "INSERT INTO rollups_1min (vin, bucket_ts, signal, min_val, max_val, avg_val, n_samples) VALUES (?,?,?,?,?,?,?)",
                    r1m_rows,
                )
            tiered_rollups.apply_tiered_retention(conn, now_ts, raw_days=7, rollup_days=56)
            lat_ms: list[float] = []
            last_res: dict[str, Any] = {}
            for _ in range(40):
                t0 = time.perf_counter()
                last_res = tiered_rollups.query_chart_series(
                    conn, vin, "battery_temp_c", start_4w, now_ts, target_points=500
                )
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
            pts = last_res.get("points") or []
            retained = sum(
                1 for bts, sval in injected_spikes
                if any(abs(t - bts) <= 3600.0 and v >= sval - 0.01 for t, v in pts)
            )
            return {
                "n_queries": len(lat_ms),
                "points_returned": last_res.get("points_returned", len(pts)),
                "raw_rows_read": last_res.get("raw_rows_read", 0),
                "injected_spikes_retained": retained,
                "injected_spikes_total": len(injected_spikes),
                "p50_ms": _pct(lat_ms, 50),
                "p95_ms": _pct(lat_ms, 95),
                "max_ms": round(max(lat_ms), 2),
            }
        finally:
            conn.close()


def _read_expected_sha256(spec: str) -> str:
    p = Path(spec)
    if p.is_file():
        return p.read_text(encoding="utf-8").strip().split()[0].lower()
    return spec.strip().lower()


def _soak_snapshot() -> dict[str, Any]:
    cg = run_manifest._read_cgroup_memory()
    return {
        "ts_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "clock_mhz": run_manifest._read_arm_clock_mhz(),
        "temp_c": run_manifest._read_soc_temp_c(),
        "throttled": run_manifest._read_throttled(),
        "memory_current_mib": cg.get("current_mib"),
        "memory_peak_mib": cg.get("peak_mib"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Canonical Pi 5 n=100 + R3 + 30-min soak harness.")
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--db", default="demo/data/vehicle_demo.sqlite")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--n-r1", type=int, default=50)
    ap.add_argument("--n-r3", type=int, default=100)
    ap.add_argument("--soak-minutes", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="Label output as dry_run (not headline-eligible).")
    ap.add_argument("--skip-ood-v2", action="store_true", help="Skip sealed ood_v2 scoring (dry-run placeholder).")
    ap.add_argument("--ood-v2-path", default="", help="Path to sealed bench/ood_r2/ood_v2.jsonl (8 Dec only).")
    ap.add_argument("--ood-v2-sha256", default="", help="Expected SHA-256 hex or .sha256 file for sealed ood_v2.")
    ap.add_argument("--slot-save-dir", default="", help="Optional --slot-save-path directory for KV prefix restore.")
    ap.add_argument("--llama-flags", default="", help="Optional extra space-separated llama-server flags.")
    ap.add_argument("--out", default="results/pi5/canonical_8dec/canonical_summary.json")
    args = ap.parse_args(argv)

    t_wall0 = time.perf_counter()
    model_path = Path(args.model).resolve()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    db_path = Path(args.db)
    if not db_path.is_file():
        db_path.parent.mkdir(parents=True, exist_ok=True)
        store_mod.build_store(str(db_path))

    # Enforce canonical unaided model-first fast_call env flags
    forced_env = {
        "VGPT_MODE": "model",
        "VGPT_FAST_CALL": "1",
        "VGPT_FAST_EARLY_STOP": "1",
        "VGPT_RULES_FIRST": "0",
        "VGPT_CALL_GUARD": "off",
        "VGPT_CALL_CONSTRAINT": "free",
        "VGPT_CALL_TOPK": "0",
        "VGPT_WARM": "0",
    }
    prev_env = {k: os.environ.get(k) for k in forced_env}
    os.environ.update(forced_env)

    ood_v2_res: dict[str, Any] = {"skipped": True, "reason": "not_requested"}
    if args.skip_ood_v2:
        ood_v2_res = {"skipped": True, "reason": "dry_run_placeholder_flag"}
    elif args.ood_v2_path:
        ood_p = Path(args.ood_v2_path).resolve()
        if not ood_p.is_file():
            raise FileNotFoundError(f"sealed ood_v2 not found: {ood_p}")
        actual_sha = _sha256_file(ood_p)
        if not args.ood_v2_sha256:
            raise ValueError("--ood-v2-sha256 is required before opening sealed ood_v2")
        expected_sha = _read_expected_sha256(args.ood_v2_sha256)
        if actual_sha.lower() != expected_sha:
            raise RuntimeError(f"sealed ood_v2 sha256 mismatch: got {actual_sha}, expected {expected_sha}")
        ood_v2_res = {"skipped": False, "path": str(ood_p), "sha256": actual_sha, "sha256_verified": True}

    url = f"http://127.0.0.1:{args.port}"
    cmd = [
        args.binary,
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "-c", "512",
        "-ngl", "0",
        "-t", str(args.threads),
        "--jinja",
        "-np", "1",
        "-lm", "dio",
        "-fa", "on",
        "--poll", "100",
        "--cache-reuse", "32",
        "-b", "64",
        "-ub", "64",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
    ]
    if args.slot_save_dir:
        Path(args.slot_save_dir).mkdir(parents=True, exist_ok=True)
        cmd.extend(["--slot-save-path", str(Path(args.slot_save_dir).resolve())])
    if args.llama_flags.strip():
        cmd.extend(args.llama_flags.strip().split())

    soak_samples: list[dict[str, Any]] = []
    soak_lat_ms: list[float] = []
    r1_ms: list[float] = []
    r3_ms: list[float] = []
    ok_counts = {"R1": 0, "R3": 0}
    warm_ms = 0.0
    slot_restored = False
    rollups_res: dict[str, Any] = {}
    stage_durations_s: dict[str, float] = {}

    try:
        with run_manifest.SystemTelemetrySampler(threads=args.threads, repack=True, interval_s=1.0) as sampler:
            # 1. Capped 4-week rollup backfill
            t_s = time.perf_counter()
            rollups_res = _bench_4w_rollups_capped()
            stage_durations_s["rollups_4w_s"] = round(time.perf_counter() - t_s, 2)

            # 2. Launch llama-server inside this exact cgroup
            t_s = time.perf_counter()
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                _wait_health(url)
                stage_durations_s["server_boot_s"] = round(time.perf_counter() - t_s, 2)

                llm = LlamaClient(url, id_slot=0, cache_prompt=True)
                pipe = Pipeline(str(db_path), llm=llm, model_name=model_path.name, use_trained_router=False, fast_call=True)

                t_w = time.perf_counter()
                slot_file = None
                if args.slot_save_dir:
                    slot_file = agent_backend.slot_cache_filename(_sha256_file(model_path), fast_mod.fast_system_text())
                    m_be = agent_backend.LlamaAgentModel(llm)
                    slot_restored = m_be.restore_slot(slot_file)
                    if not slot_restored:
                        if m_be.warm(fast_call=True):
                            m_be.save_slot(slot_file)
                else:
                    agent_backend.LlamaAgentModel(llm).warm(fast_call=True)
                warm_ms = round((time.perf_counter() - t_w) * 1000.0, 1)

                # Warmup (2 queries)
                for q in R1_QUERIES[:2]:
                    pipe.ask(q, "synthetic")

                # 3. Shuffled mixed block: n_r1 R1 queries + n_r3 R3 incident queries
                t_s = time.perf_counter()
                rng = random.Random(args.seed)
                workload: list[tuple[str, str]] = []
                for i in range(args.n_r1):
                    workload.append(("R1", R1_QUERIES[i % len(R1_QUERIES)]))
                for i in range(args.n_r3):
                    workload.append(("R3", R3_INCIDENT_QUERIES[i % len(R3_INCIDENT_QUERIES)]))
                rng.shuffle(workload)

                for idx, (route, q) in enumerate(workload):
                    t0 = time.perf_counter()
                    res = pipe.ask(q, "synthetic", session_id=f"canon-{idx}")
                    ms = (time.perf_counter() - t0) * 1000.0
                    if route == "R1":
                        r1_ms.append(ms)
                    else:
                        r3_ms.append(ms)
                    if res.get("status") in ("ok", "partial_coverage", "no_data_in_window", "signal_unavailable"):
                        ok_counts[route] += 1
                    if idx % 10 == 0:
                        sampler._sample()
                stage_durations_s["r1_r3_block_s"] = round(time.perf_counter() - t_s, 2)

                # 3b. Optional sealed ood_v2 (8 Dec ONLY — skipped in dry run)
                if not ood_v2_res.get("skipped"):
                    t_s = time.perf_counter()
                    ood_items = fast_ev.load_all_items(Path(ood_v2_res["path"]))
                    ref_dt = dt.datetime(2026, 10, 21, 12, 0, tzinfo=dt.timezone.utc)
                    ood_pass = fast_ev.run_pass(ood_items, str(db_path), llm, fast_call=True, unaided=True, ref_dt=ref_dt)
                    ood_v2_res["result"] = ood_pass
                    stage_durations_s["ood_v2_s"] = round(time.perf_counter() - t_s, 2)

                # 4. Continuous thermal / memory soak
                t_s = time.perf_counter()
                if args.soak_minutes > 0:
                    soak_end = time.perf_counter() + args.soak_minutes * 60.0
                    q_idx = 0
                    while time.perf_counter() < soak_end:
                        q = R1_QUERIES[q_idx % len(R1_QUERIES)] if q_idx % 2 == 0 else R3_INCIDENT_QUERIES[q_idx % len(R3_INCIDENT_QUERIES)]
                        t0 = time.perf_counter()
                        pipe.ask(q, "synthetic", session_id=f"soak-{q_idx}")
                        soak_lat_ms.append((time.perf_counter() - t0) * 1000.0)
                        q_idx += 1
                        if q_idx % 5 == 0:
                            sampler._sample()
                            soak_samples.append(_soak_snapshot())
                        time.sleep(2.0)
                stage_durations_s["soak_s"] = round(time.perf_counter() - t_s, 2)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
        tel = sampler.summary()
    finally:
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    stage_durations_s["total_wall_s"] = round(time.perf_counter() - t_wall0, 2)
    report = {
        "schema": "vehiclegpt.canonical_pi5.v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dry_run": bool(args.dry_run),
        "headline_eligible": not bool(args.dry_run),
        "model_name": model_path.name,
        "model_sha256": _sha256_file(model_path),
        "server_cmd": cmd,
        "slot_restored": slot_restored,
        "warm_prefix_ms": warm_ms,
        "stage_durations_s": stage_durations_s,
        "telemetry": tel,
        "rollups_4w_capped": rollups_res,
        "r1_warm": {
            "n": len(r1_ms),
            "ok_rate": round(ok_counts["R1"] / max(1, len(r1_ms)), 4),
            "p50_ms": _pct(r1_ms, 50),
            "p95_ms": _pct(r1_ms, 95),
            "p99_ms": _pct(r1_ms, 99),
            "under_2s_rate": round(sum(1 for x in r1_ms if x < 2000.0) / max(1, len(r1_ms)), 4),
        },
        "r3_incident_compact": {
            "n": len(r3_ms),
            "ok_rate": round(ok_counts["R3"] / max(1, len(r3_ms)), 4),
            "p50_ms": _pct(r3_ms, 50),
            "p95_ms": _pct(r3_ms, 95),
            "p99_ms": _pct(r3_ms, 99),
            "under_2s_rate": round(sum(1 for x in r3_ms if x < 2000.0) / max(1, len(r3_ms)), 4),
        },
        "ood_v2": ood_v2_res,
        "soak": {
            "requested_minutes": args.soak_minutes,
            "queries_completed": len(soak_lat_ms),
            "p50_ms": _pct(soak_lat_ms, 50),
            "p95_ms": _pct(soak_lat_ms, 95),
            "telemetry_snapshots": soak_samples,
        },
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    run_manifest.write_manifest(
        out_path.with_name(out_path.stem + ".run-manifest.json"),
        harness_path=Path(__file__),
        binary_path=args.binary,
        model_path=model_path,
        grammar_path=ROOT / "demo" / "agent" / "fast_call.py",
        repack=True,
        threads=args.threads,
        telemetry=tel,
        extra={
            "stage": "canonical_dryrun_pi5" if args.dry_run else "canonical_8dec_pi5",
            "dry_run": bool(args.dry_run),
            "ood_v2_skipped": bool(ood_v2_res.get("skipped")),
            "canonical_cap_verified": tel.get("canonical_cap_verified"),
            "memory_peak_mib": tel.get("memory_peak_mib"),
            "clock_mhz_median": tel.get("clock_mhz_median"),
            "total_wall_s": stage_durations_s["total_wall_s"],
        },
    )
    print(
        f"CANONICAL {'DRYRUN' if args.dry_run else '8DEC'} DONE | cap_ok={tel.get('canonical_cap_verified')} "
        f"peak={tel.get('memory_peak_mib')}MiB clk_med={tel.get('clock_mhz_median')}MHz "
        f"| 4w_p95={rollups_res['p95_ms']}ms "
        f"| R1(n={len(r1_ms)}) p50={report['r1_warm']['p50_ms']}ms p95={report['r1_warm']['p95_ms']}ms "
        f"| R3(n={len(r3_ms)}) p50={report['r3_incident_compact']['p50_ms']}ms p95={report['r3_incident_compact']['p95_ms']}ms "
        f"| soak={len(soak_lat_ms)}q | wall={stage_durations_s['total_wall_s']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
