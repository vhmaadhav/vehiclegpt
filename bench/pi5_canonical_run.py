#!/usr/bin/env python3
"""Single-session canonical Pi 5 benchmark harness (Win Plan — 6 Dec rehearsal & 8 Dec run).

Runs in fixed order inside one 2 GiB / 0 swap / 2-core offline cgroup:
  1. Pre-check & provenance (hashes, OS/kernel, vcgencmd, cgroup limits)
  2. Optional llama-bench sweep (-t 1,2 -p 512 -n 128 -fa 0,1 -d 0,1024) + cool-down
  3. Cold start (time to ready + time to first token)
  4. Warm-up (5 discarded queries per route)
  5. R0 (rules-only, 0 model calls), R1 (model warm slot), R2 (model slot erased), R3 (causal/incident QA)
  6. Sustained mixed traffic (--sustained-s 600 for 6 Dec rehearsal, 1800 for 8 Dec canonical)

Writes:
  - provenance.json
  - canonical_requests.csv
  - canonical_telemetry.csv
  - canonical_summary.json & canonical_summary.md (via bench/pi5_canonical_summary.py)
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import pi5_canonical_summary as summ  # noqa: E402
from bench import run_manifest  # noqa: E402
from cyber_physical import VehicleGPTProductService  # noqa: E402
from demo import smoke_live, store  # noqa: E402
from demo.llm import LlamaClient  # noqa: E402
from demo.pipeline import Pipeline  # noqa: E402
from safety.pi5_coresidency_proof import _read_cgroup_memory  # noqa: E402

REQ_FIELDS = [
    "route", "phase", "query_id", "req_start_utc", "call_ms", "tool_ms", "ttft_ms", "total_ms",
    "prompt_tokens", "cached_tokens", "output_tokens", "prefill_tps", "decode_tps",
    "status", "mode", "model_chosen", "guard_applied", "final_tool", "under_2s",
]
TEL_FIELDS = [
    "elapsed_s", "phase", "temp_c", "throttled", "clock_mhz",
    "cgroup_cur_mib", "cgroup_peak_mib", "anon_mib", "file_mib", "llama_pss_mib",
]

R0_QUERIES = [
    "What was the daily average battery level between 2026-10-03 and 2026-10-07?",
    "Average speed between 2026-10-01 and 2026-10-05?",
    "Compare battery level between city and highway driving from 2026-10-08 to 2026-10-13.",
    "Find all battery overheat warnings between 2026-10-01 and 2026-10-21.",
    "Show trip summary from 2026-10-01 to 2026-10-21.",
    "List all detected anomalies between 2026-10-01 and 2026-10-21.",
    "Which day between 2026-10-01 and 2026-10-15 had the largest drop in estimated range?",
    "What was the daily average battery temperature between 2026-10-04 and 2026-10-08?",
    "Compare speed between city and highway driving from 2026-10-01 to 2026-10-10.",
    "Find all ADAS disengagement events between 2026-10-01 and 2026-10-21.",
]
R1_R2_QUERIES = [
    "Average battery temperature on 2026-10-05?",
    "Which day between 2026-10-01 and 2026-10-15 had the largest range drop?",
    "Show ADAS driver takeovers between 2026-10-01 and 2026-10-21.",
    "Compare energy consumption city vs highway from 2026-10-03 to 2026-10-10.",
    "What was the average speed 15 minutes before the first overheat warning on 2026-10-19?",
    "Daily average state of charge from 2026-10-02 to 2026-10-06?",
    "Compare battery temperature between city and highway driving from 2026-10-05 to 2026-10-14.",
    "Which day between 2026-10-01 and 2026-10-15 had the biggest drop in state of charge?",
    "Find all battery overheating warnings between 2026-10-01 and 2026-10-21.",
    "What was the average battery charge 15 minutes before the first overheat warning on 2026-10-19?",
    "Show trip summary between 2026-10-01 and 2026-10-21.",
    "List all detected anomalies between 2026-10-01 and 2026-10-21.",
    "List diagnostic trouble codes between 2026-10-01 and 2026-10-21.",
    "Were there any SOME/IP service outages between 2026-10-01 and 2026-10-21?",
    "Show system log errors between 2026-10-01 and 2026-10-21.",
    "Why did my driving range drop between 2026-10-01 and 2026-10-14?",
    "What happened before the battery overheating warning on 2026-10-19?",
    "2026-10-03 se 2026-10-07 tak battery temperature kitna tha?",
    "03/10/2026 to 07/10/2026 average speed dikhao.",
    "Compare city vs highway speed between 2026-10-01 and 2026-10-10 in mph.",
    "Daily mean estimated range from 2026-10-05 to 2026-10-09?",
    "Which day from 2026-10-01 to 2026-10-15 had the largest speed drop?",
    "ADAS disengagements between 2026-10-01 and 2026-10-10?",
    "What was the mean energy consumption between 2026-10-01 and 2026-10-04?",
    "Compare state of charge city vs highway from 2026-10-03 to 2026-10-12.",
]
R3_QUESTIONS = [
    "If the battery temperature reading is compromised, how do we know the cooling system is actually failing?",
    "What should be inspected next?",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cmd_out(cmd: list[str], timeout: float = 5.0) -> str | None:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=timeout).strip()
    except Exception:  # noqa: BLE001
        return None


def _vcgencmd_snap() -> dict[str, Any]:
    temp_s = _cmd_out(["vcgencmd", "measure_temp"]) or ""
    thr_s = _cmd_out(["vcgencmd", "get_throttled"]) or ""
    clk_s = _cmd_out(["vcgencmd", "measure_clock", "arm"]) or ""
    temp_c = None
    if "=" in temp_s and "'" in temp_s:
        try:
            temp_c = float(temp_s.split("=")[1].split("'")[0])
        except ValueError:
            pass
    throttled = thr_s.split("=", 1)[1] if "=" in thr_s else None
    clock_mhz = None
    if "=" in clk_s:
        try:
            clock_mhz = round(int(clk_s.split("=")[1]) / 1e6, 1)
        except ValueError:
            pass
    return {"temp_c": temp_c, "throttled": throttled, "clock_mhz": clock_mhz}


def _read_pss_mib(pid: int | None) -> float | None:
    if not pid:
        return None
    p = Path(f"/proc/{pid}/smaps_rollup")
    try:
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.startswith("Pss:"):
                return round(int(ln.split()[1]) / 1024.0, 1)
    except OSError:
        return None
    return None


def _erase_slot(llm_base: str) -> None:
    try:
        req = urllib.request.Request(f"{llm_base}/slots/0?action=erase", data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=5):
            pass
    except Exception:  # noqa: BLE001
        pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--binary", required=True)
    ap.add_argument("--bench-binary", default=None)
    ap.add_argument("--model", required=True)
    ap.add_argument("--db", default=store.DEFAULT_DB)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--load-mode", default="dio")
    ap.add_argument("--flash-attn", default="on", help="Flash Attention mode for llama-server (on|off|auto)")
    ap.add_argument("--fast-call", action="store_true", help="Use compact ~210-tok single-turn GBNF CALL + instant verified template answer")
    ap.add_argument("--slot-save-path", default=None, help="Optional directory for llama-server --slot-save-path boot prefix cache")
    ap.add_argument("--git-sha", default=None, help="Explicit git SHA when synced without .git")
    ap.add_argument("--llm-port", type=int, default=8091)
    ap.add_argument("--n-per-route", type=int, default=100, help="Use 20 for 6 Dec rehearsal, 100 for 8 Dec canonical (R0, R1)")
    ap.add_argument("--n-r2", type=int, default=None, help="Cold-slot R2 queries (defaults to --n-per-route; 20 recommended on 8 Dec)")
    ap.add_argument("--n-r3", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--sustained-s", type=int, default=1800, help="600 for 6 Dec rehearsal, 1800 (30 min) for 8 Dec")
    ap.add_argument("--cooldown-s", type=int, default=30)
    ap.add_argument("--skip-llama-bench", action="store_true")
    ap.add_argument("--ambient-c", type=float, default=None)
    ap.add_argument("--cooler", default="none")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(args.model)
    help_txt = _cmd_out([args.binary, "--help"], timeout=10) or ""

    git_sha = args.git_sha or _cmd_out(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    if not git_sha and (ROOT / ".git_sha").exists():
        git_sha = (ROOT / ".git_sha").read_text(encoding="utf-8").strip() or None

    prov = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "app_git_sha": git_sha,
        "kernel": platform.platform(),
        "machine": platform.machine(),
        "pinned_cpus": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "model_name": model_path.name,
        "model_bytes": model_path.stat().st_size,
        "model_sha256": _sha256_file(model_path),
        "llama_server_help_sha256": hashlib.sha256(help_txt.encode("utf-8")).hexdigest()[:16],
        "threads": args.threads,
        "ctx": args.ctx,
        "load_mode": args.load_mode,
        "flash_attn": args.flash_attn,
        "fast_call": bool(args.fast_call),
        "slot_save_path": args.slot_save_path,
        "ambient_c": args.ambient_c,
        "precheck_vcgencmd": _vcgencmd_snap(),
        "precheck_cgroup": _read_cgroup_memory(),
    }

    if not args.skip_llama_bench and args.bench_binary and Path(args.bench_binary).exists():
        bench_out = _cmd_out(
            [args.bench_binary, "-m", str(model_path), "-t", "1,2", "-p", "512", "-n", "128", "-fa", "0,1", "-d", "0,1024", "-o", "json"],
            timeout=600,
        )
        (out_dir / "llama_bench.json").write_text((bench_out or "{}") + "\n", encoding="utf-8")
        if args.cooldown_s > 0:
            time.sleep(args.cooldown_s)

    t_start = time.perf_counter()
    proc, llm_base = smoke_live.start_server(
        args.binary, str(model_path), args.llm_port, args.threads, args.ctx,
        load_mode=args.load_mode, flash_attn=args.flash_attn, slot_save_path=args.slot_save_path,
    )
    prov["cold_start_ready_s"] = round(time.perf_counter() - t_start, 3)

    phase_box = {"phase": "init"}
    stop_tel = threading.Event()
    tel_rows: list[dict[str, Any]] = []
    t0_global = time.perf_counter()

    def _tel_loop():
        while not stop_tel.is_set():
            vc = _vcgencmd_snap()
            cg = _read_cgroup_memory()
            st = cg.get("stat") or {}
            tel_rows.append({
                "elapsed_s": round(time.perf_counter() - t0_global, 1),
                "phase": phase_box["phase"],
                "temp_c": vc["temp_c"],
                "throttled": vc["throttled"],
                "clock_mhz": vc["clock_mhz"],
                "cgroup_cur_mib": cg.get("current_mib"),
                "cgroup_peak_mib": cg.get("peak_mib"),
                "anon_mib": st.get("anon_mib"),
                "file_mib": st.get("file_mib"),
                "llama_pss_mib": _read_pss_mib(proc.pid),
            })
            stop_tel.wait(10.0)

    th_tel = threading.Thread(target=_tel_loop, daemon=True)
    th_tel.start()

    req_rows: list[dict[str, Any]] = []
    try:
        llm = LlamaClient(llm_base, id_slot=0)
        pipe_r0 = Pipeline(args.db, llm=None, mode="rules")
        pipe_m = Pipeline(args.db, llm=llm, mode="model", fast_call=args.fast_call)
        slot_fn = ("vgpt_fast_prefix.bin" if args.fast_call else "vgpt_full_prefix.bin") if args.slot_save_path else None
        t_warm = time.perf_counter()
        prov["agent_prefix_warmed"] = bool(pipe_m.warm_agent(slot_file=slot_fn))
        prov["agent_prefix_warm_ms"] = round((time.perf_counter() - t_warm) * 1000.0, 1)
        prov["r2_cold_definition"] = "true cold start (cache_prompt=False, cached_tokens=0, no saved slot restored)"
        inc_db = out_dir / "canonical_incidents.sqlite"
        prod = VehicleGPTProductService(str(inc_db), llm=llm)
        rep_inc = prod.replay_session("flagship_concurrent_cooling_tamper")
        flag_id = rep_inc["incidents"][0]["op_incident_id"]

        def _run_one(route: str, phase: str, qid: str, q: str):
            ts_utc = dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")
            if route == "R2":
                _erase_slot(llm_base)
                llm.cache_prompt = False
            else:
                llm.cache_prompt = True
            llm.reset_request_timings()
            t0 = time.perf_counter()
            ttft_ms = None
            call_ms: Any = ""
            tool_ms: Any = ""
            model_chosen: Any = ""
            guard_applied: Any = ""
            final_tool: str = ""
            try:
                if route == "R0":
                    res = pipe_r0.ask(q, "synthetic")
                    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    ttft_ms = total_ms
                    rtim = res.get("timings") or {}
                    call_ms = 0.0
                    tool_ms = rtim.get("query_ms", "")
                    tim = {}
                    mode = "rules"
                    status = res.get("status", "")
                    model_chosen = 0
                    guard_applied = 0
                    final_tool = str(res.get("family") or "")
                elif route in ("R1", "R2"):
                    def _emit(kind, _payload):
                        nonlocal ttft_ms
                        if kind == "token" and ttft_ms is None:
                            ttft_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    res = pipe_m.ask(q, "synthetic", emit=_emit, session_id=f"{route}-{qid}")
                    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    rtim = res.get("timings") or {}
                    if ttft_ms is None:
                        ttft_ms = rtim.get("ttft_ms") if rtim.get("ttft_ms") is not None else total_ms
                    call_ms = rtim.get("call_ms", "")
                    tool_ms = rtim.get("query_ms", "")
                    tim = llm.request_timings_summary()
                    mode = res.get("mode") or "model"
                    status = res.get("status", "")
                    g = res.get("guard") or {}
                    guard_applied = 1 if g.get("applied") else 0
                    model_chosen = 1 if (mode == "model" and not guard_applied) else 0
                    final_tool = str(res.get("family") or "")
                else:
                    qa = prod.ask_about_incident(flag_id, q)
                    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    ttft_ms = total_ms
                    tim = llm.request_timings_summary()
                    mode = qa.get("answer_source", "incident_qa")
                    status = "ok" if qa.get("cel_verification", {}).get("passed") else "fail"
                    final_tool = "ask_about_incident"
            finally:
                llm.cache_prompt = True
            row = {
                "route": route, "phase": phase, "query_id": qid, "req_start_utc": ts_utc,
                "call_ms": call_ms, "tool_ms": tool_ms, "ttft_ms": ttft_ms, "total_ms": total_ms,
                "prompt_tokens": tim.get("prompt_n", ""),
                "cached_tokens": tim.get("cache_n", ""),
                "output_tokens": tim.get("predicted_n", ""),
                "prefill_tps": round(tim["prompt_per_second"], 2) if tim.get("prompt_per_second") else "",
                "decode_tps": round(tim["predicted_per_second"], 2) if tim.get("predicted_per_second") else "",
                "status": status, "mode": mode, "model_chosen": model_chosen,
                "guard_applied": guard_applied, "final_tool": final_tool,
                "under_2s": int(total_ms < 2000.0),
            }
            req_rows.append(row)

        # Warm-up (discarded by summary script because phase=="warmup")
        phase_box["phase"] = "warmup"
        for i in range(args.warmup):
            _run_one("R0", "warmup", f"w-r0-{i}", R0_QUERIES[i % len(R0_QUERIES)])
            _run_one("R1", "warmup", f"w-r1-{i}", R1_R2_QUERIES[i % len(R1_R2_QUERIES)])

        # Main routes R0 -> R1 -> R2 -> R3
        n_r2 = args.n_r2 if args.n_r2 is not None else args.n_per_route
        for route, pool, n_q in (
            ("R0", R0_QUERIES, args.n_per_route),
            ("R1", R1_R2_QUERIES, args.n_per_route),
            ("R2", R1_R2_QUERIES, n_r2),
            ("R3", R3_QUESTIONS, args.n_r3),
        ):
            phase_box["phase"] = route
            for i in range(n_q):
                _run_one(route, route, f"{route}-{i:03d}", pool[i % len(pool)])

        # Sustained mixed traffic
        phase_box["phase"] = "sustained"
        sust_end = time.perf_counter() + args.sustained_s
        idx = 0
        while time.perf_counter() < sust_end:
            r = ("R0", "R1", "R0", "R1", "R3")[idx % 5]
            pool = R0_QUERIES if r == "R0" else (R1_R2_QUERIES if r == "R1" else R3_QUESTIONS)
            _run_one(r, "sustained", f"sust-{idx:04d}", pool[idx % len(pool)])
            idx += 1
    finally:
        stop_tel.set()
        th_tel.join(timeout=3)
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:  # noqa: BLE001
            proc.kill()

    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    grammar_path = ROOT / "demo" / "agent" / ("fast_call.py" if args.fast_call else "grammar.py")
    run_manifest.write_manifest(
        out_dir / "run-manifest.json",
        harness_path=Path(__file__),
        binary_path=args.binary,
        model_path=model_path,
        grammar_path=grammar_path,
        dataset_path=args.db,
        git_sha=git_sha,
        ambient_c=args.ambient_c,
        cooler=args.cooler,
        extra={
            "threads": args.threads,
            "ctx": args.ctx,
            "load_mode": args.load_mode,
            "flash_attn": args.flash_attn,
            "fast_call": bool(args.fast_call),
            "slot_save_path": args.slot_save_path,
            "cold_start_ready_s": prov.get("cold_start_ready_s"),
            "agent_prefix_warm_ms": prov.get("agent_prefix_warm_ms"),
        },
    )
    with (out_dir / "canonical_requests.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=REQ_FIELDS)
        w.writeheader()
        w.writerows(req_rows)
    with (out_dir / "canonical_telemetry.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=TEL_FIELDS)
        w.writeheader()
        w.writerows(tel_rows)

    return summ.main([str(out_dir)])


if __name__ == "__main__":
    raise SystemExit(main())
