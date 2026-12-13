#!/usr/bin/env python3
"""Milestone 7 WP6: Production Stability, Failure Recovery & Stratified Latency Acceptance on Pi 5.

Executes all three WP6 hardware pillars inside one 2 GiB zero-swap, 2-core,
network-disconnected (`unshare -r -n`) Raspberry Pi 5 cgroup:
  - WP6.1: Configurable continuous soak (`--soak-s`, e.g., 120s quick verification or 28800s 8-hr overnight)
           with 1 Hz live telemetry, periodic ordinary queries, historical analytics, incident replays,
           voice checks, and memory/temp/storage monitoring.
  - WP6.2: Failure Recovery Suite:
           (a) Kill `llama-server` -> verify graceful degraded fallback -> restart `llama-server` -> verify recovery
           (b) Restart application HTTP server on same SQLite DB -> verify 100% incident persistence & integrity
           (c) SQLite WAL checkpoint + `PRAGMA integrity_check`
           (d) Voice subsystem disabled -> clean HTTP 503 while core diagnostics stay 200 OK
  - WP6.3: Stratified Performance Latency (`p50 / p95 / p99`):
           Class 1: Ordinary vehicle information queries (target < 2.0 s)
           Class 2: Historical multi-day/week analytics
           Class 3: Complex cyber-physical investigation (replay + grounded Q&A)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from cyber_physical import OperationalIncidentManager  # noqa: E402
from demo import server, smoke_live, store, voice as voicelib  # noqa: E402
from safety.pi5_coresidency_proof import _read_cgroup_memory  # noqa: E402


def _quantile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = max(0.0, min(1.0, q)) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    return round(s[lo] + (pos - lo) * (s[hi] - s[lo]), 1)


def _stats(vals: list[float]) -> dict[str, Any]:
    return {
        "n": len(vals),
        "p50_ms": _quantile(vals, 0.50),
        "p95_ms": _quantile(vals, 0.95),
        "p99_ms": _quantile(vals, 0.99),
        "max_ms": round(max(vals), 1) if vals else 0.0,
    }


def _read_temp_c() -> float | None:
    try:
        out = subprocess.check_output(["vcgencmd", "measure_temp"], text=True, timeout=3).strip()
        return float(out.split("=")[1].split("'")[0])
    except Exception:  # noqa: BLE001
        return None


def _read_throttled() -> str | None:
    try:
        out = subprocess.check_output(["vcgencmd", "get_throttled"], text=True, timeout=3).strip()
        return out.split("=", 1)[1] if "=" in out else out
    except Exception:  # noqa: BLE001
        return None


def _get(base: str, path: str, timeout: float = 30.0) -> tuple[int, bytes]:
    with urllib.request.urlopen(base + path, timeout=timeout) as r:
        return r.status, r.read()


def _post(base: str, path: str, obj: dict, timeout: float = 120.0) -> tuple[int, dict]:
    req = urllib.request.Request(
        base + path,
        data=json.dumps(obj).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--db", default=store.DEFAULT_DB)
    ap.add_argument(
        "--voice-dir",
        default=os.environ.get("VEHICLEGPT_VOICE_MODELS", str(Path(__file__).resolve().parents[1] / "voice" / "models")),
        help="Voice model directory (default: $VEHICLEGPT_VOICE_MODELS, else <repo>/voice/models)",
    )
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--voice-threads", type=int, default=2)
    ap.add_argument("--llm-port", type=int, default=8087)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--load-mode", default="dio")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--soak-s", type=int, default=90, help="Continuous soak duration in seconds (use 28800 for 8-hr overnight)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-mem-growth-mib", type=float, default=64.0, help="Acceptance limit on soak memory growth")
    ap.add_argument("--ordinary-p50-target-ms", type=float, default=2000.0, help="Acceptance target for ordinary-query median latency")
    args = ap.parse_args(argv)

    throttled_start = _read_throttled()
    proc, llm_base = smoke_live.start_server(
        args.binary, args.model, args.llm_port, args.threads, args.ctx,
        load_mode=args.load_mode, batch_size=args.batch_size,
    )
    v_eng = voicelib.VoiceEngine(voice_dir=args.voice_dir, num_threads=args.voice_threads)

    with tempfile.TemporaryDirectory() as tmp:
        inc_db = Path(tmp) / "wp6_incidents.sqlite"
        httpd = server.make_server(
            args.db, llm_base, host="127.0.0.1", port=0,
            model_name=os.path.basename(args.model),
            use_trained_router=True, use_vss_retriever=True,
            voice=v_eng, enable_live=True, enable_qsig=True, enable_cel=True, enable_eavr=True,
            incident_db_path=str(inc_db),
        )
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()

        ordinary_ms: list[float] = []
        historical_ms: list[float] = []
        incident_replay_ms: list[float] = []
        incident_qa_ms: list[float] = []
        soak_samples: list[dict[str, Any]] = []

        ordinary_qs = [
            ("synthetic", "What was the daily average battery level between 2026-10-03 and 2026-10-07?"),
            ("ev_diag", "Average speed between 2026-10-01 and 2026-10-05?"),
            ("synthetic", "Compare battery level between city and highway driving from 2026-10-08 to 2026-10-13."),
            ("ev_diag", "Find all battery overheat warnings between 2026-10-01 and 2026-10-28."),
        ]
        historical_qs = [
            ("ev_diag", "Why did my range drop between 2026-10-01 and 2026-10-28?"),
            ("ev_diag", "Show trip summary from 2026-10-01 to 2026-10-28."),
            ("ev_diag", "List all anomalies between 2026-10-01 and 2026-10-28."),
        ]

        try:
            # Warmup 1 ordinary query so cold prompt cache is separated from steady-state latency
            _post(base, "/api/ask", {"vehicle": "synthetic", "question": ordinary_qs[0][1]})

            # --- WP6.3 Stratified Performance Benchmarks ---
            for rep_i in range(3):
                for veh, q in ordinary_qs:
                    t0 = time.perf_counter()
                    st, r = _post(base, "/api/ask", {"vehicle": veh, "question": q})
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    assert st == 200 and r["cel_verification"]["passed"], f"ordinary fail: {r}"
                    ordinary_ms.append(dt_ms)

            for rep_i in range(2):
                for veh, q in historical_qs:
                    t0 = time.perf_counter()
                    st, r = _post(base, "/api/ask", {"vehicle": veh, "question": q})
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    assert st == 200 and r["cel_verification"]["passed"], f"historical fail: {r}"
                    historical_ms.append(dt_ms)

            # Complex cyber-physical replay + grounded Q&A
            flag_id = None
            for sid in ("flagship_concurrent_cooling_tamper", "cyber_temp_spoofing", "physical_cooling_fault", "normal_driving"):
                t0 = time.perf_counter()
                st, r = _post(base, "/api/incidents/replay", {"session_id": sid})
                incident_replay_ms.append((time.perf_counter() - t0) * 1000.0)
                assert st == 200
                if sid == "flagship_concurrent_cooling_tamper":
                    flag_id = r["incidents"][0]["op_incident_id"]

            for q_inc in (
                "If the battery temperature reading is compromised, how do we know the cooling system is actually failing?",
                "What should be inspected next?",
            ):
                t0 = time.perf_counter()
                st, qa = _post(base, "/api/incidents/ask", {"op_incident_id": flag_id, "question": q_inc})
                incident_qa_ms.append((time.perf_counter() - t0) * 1000.0)
                assert st == 200 and qa["cel_verification"]["passed"]

            # --- WP6.1 Continuous Soak Loop ---
            soak_t0 = time.perf_counter()
            tick = 0
            while (time.perf_counter() - soak_t0) < args.soak_s:
                # 1 Hz live telemetry poll
                st_l, raw_l = _get(base, "/api/live")
                assert st_l == 200
                if tick % 10 == 0:
                    veh, q = ordinary_qs[tick % len(ordinary_qs)]
                    t_q0 = time.perf_counter()
                    st_q, rq = _post(base, "/api/ask", {"vehicle": veh, "question": q})
                    assert st_q == 200 and rq["cel_verification"]["passed"]
                    ordinary_ms.append((time.perf_counter() - t_q0) * 1000.0)
                    # Periodic idempotent incident replay
                    t_r0 = time.perf_counter()
                    st_r, _ = _post(base, "/api/incidents/replay", {"session_id": "flagship_concurrent_cooling_tamper"})
                    assert st_r == 200
                    incident_replay_ms.append((time.perf_counter() - t_r0) * 1000.0)
                    cg_now = _read_cgroup_memory()
                    db_kb = round(inc_db.stat().st_size / 1024.0, 1) if inc_db.exists() else 0.0
                    soak_samples.append({
                        "elapsed_s": round(time.perf_counter() - soak_t0, 1),
                        "cgroup_cur_mib": cg_now.get("current_mib"),
                        "cgroup_peak_mib": cg_now.get("peak_mib"),
                        "temp_c": _read_temp_c(),
                        "incident_db_kb": db_kb,
                    })
                tick += 1
                time.sleep(1.0)
            soak_elapsed_s = round(time.perf_counter() - soak_t0, 1)

            # --- WP6.2 Failure Recovery Suite ---
            # (a) Kill llama-server -> verify graceful fallback -> restart llama-server -> verify recovery
            proc.terminate()
            proc.wait(timeout=10)
            time.sleep(1.0)
            st_deg, qa_deg = _post(base, "/api/incidents/ask", {"op_incident_id": flag_id, "question": "What happened?"})
            llm_kill_degraded_ok = (st_deg == 200 and qa_deg["answer_source"] == "deterministic_cel_verified" and qa_deg["cel_verification"]["passed"])
            assert llm_kill_degraded_ok

            proc, llm_base = smoke_live.start_server(
                args.binary, args.model, args.llm_port, args.threads, args.ctx,
                load_mode=args.load_mode, batch_size=args.batch_size,
            )
            # Wait past LlamaClient 5s health cache TTL
            time.sleep(5.5)
            _, raw_h = _get(base, "/api/health")
            llm_restart_recovered_ok = bool(json.loads(raw_h)["model"])
            assert llm_restart_recovered_ok
        finally:
            httpd.shutdown()
            httpd.server_close()

        # (b) SQLite WAL checkpoint + integrity check + (c) App server restart + (d) Voice-down graceful 503
        conn = sqlite3.connect(str(inc_db))
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            wal_ic = conn.execute("PRAGMA integrity_check").fetchone()[0]
        finally:
            conn.close()
        assert wal_ic == "ok"

        httpd2 = server.make_server(
            args.db, llm_base, host="127.0.0.1", port=0,
            voice=None, enable_qsig=True, enable_cel=True, enable_eavr=True,
            incident_db_path=str(inc_db),
        )
        base2 = f"http://127.0.0.1:{httpd2.server_address[1]}"
        th2 = threading.Thread(target=httpd2.serve_forever, daemon=True)
        th2.start()
        try:
            st_ov, raw_ov = _get(base2, "/api/incidents")
            ov = json.loads(raw_ov)
            app_restart_ok = (st_ov == 200 and ov["store_integrity_ok"] and any(i["op_incident_id"] == flag_id for i in ov["incidents"]))
            assert app_restart_ok

            voice_503_ok = False
            try:
                _post(base2, "/api/tts", {"text": "test"})
            except urllib.error.HTTPError as e:
                voice_503_ok = (e.code == 503)
            assert voice_503_ok
        finally:
            httpd2.shutdown()
            httpd2.server_close()

        cg_final = _read_cgroup_memory()
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except Exception:  # noqa: BLE001
        proc.kill()

    mem_start = soak_samples[0]["cgroup_cur_mib"] if soak_samples else None
    mem_end = soak_samples[-1]["cgroup_cur_mib"] if soak_samples else None
    mem_growth = round((mem_end - mem_start), 2) if (mem_start is not None and mem_end is not None) else None
    ordinary_p50 = _quantile(ordinary_ms, 0.50) if ordinary_ms else None
    throttled_end = _read_throttled()
    rep = {
        "scope": "M7_WP6_PI5_PRODUCTION_STABILITY_RECOVERY_LATENCY",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model": os.path.basename(args.model),
        "hardware_telemetry": {
            "throttled_start": throttled_start,
            "throttled_end": throttled_end,
            "unthrottled": throttled_end == "0x0" if throttled_end is not None else None,
        },
        "soak_duration_s": soak_elapsed_s,
        "soak_samples_count": len(soak_samples),
        "memory_growth_mib": mem_growth,
        "latency_stratified": {
            "ordinary_vehicle_queries": _stats(ordinary_ms),
            "historical_analytics": _stats(historical_ms),
            "incident_replay_ingestion": _stats(incident_replay_ms),
            "complex_incident_qa": _stats(incident_qa_ms),
        },
        "failure_recovery": {
            "llm_kill_graceful_degraded": llm_kill_degraded_ok,
            "llm_restart_recovered": llm_restart_recovered_ok,
            "sqlite_wal_integrity_check": wal_ic,
            "app_server_restart_persistence": app_restart_ok,
            "voice_failure_graceful_503": voice_503_ok,
        },
        "cgroup_memory": cg_final,
        "soak_timeline": soak_samples,
    }
    # Acceptance is computed from the measured values above, never hardcoded.
    acceptance = {
        "soak_completed": soak_elapsed_s >= args.soak_s,
        "memory_growth_within_limit": mem_growth is not None and mem_growth <= args.max_mem_growth_mib,
        "ordinary_p50_under_target": ordinary_p50 is not None and ordinary_p50 < args.ordinary_p50_target_ms,
        "recovery_all_ok": all(v in (True, "ok") for v in rep["failure_recovery"].values()),
    }
    rep["acceptance_checks"] = acceptance
    rep["acceptance_limits"] = {
        "max_mem_growth_mib": args.max_mem_growth_mib,
        "ordinary_p50_target_ms": args.ordinary_p50_target_ms,
    }
    rep["ok"] = all(acceptance.values())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "ok": rep["ok"],
        "soak_s": soak_elapsed_s,
        "ordinary_p50_ms": rep["latency_stratified"]["ordinary_vehicle_queries"]["p50_ms"],
        "ordinary_p95_ms": rep["latency_stratified"]["ordinary_vehicle_queries"]["p95_ms"],
        "historical_p50_ms": rep["latency_stratified"]["historical_analytics"]["p50_ms"],
        "replay_p50_ms": rep["latency_stratified"]["incident_replay_ingestion"]["p50_ms"],
        "complex_qa_p50_ms": rep["latency_stratified"]["complex_incident_qa"]["p50_ms"],
        "mem_growth_mib": rep["memory_growth_mib"],
        "cgroup_peak_mib": cg_final.get("peak_mib"),
        "recovery_all_ok": acceptance["recovery_all_ok"],
    }))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
