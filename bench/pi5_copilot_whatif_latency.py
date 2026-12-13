#!/usr/bin/env python3
"""Latency, memory and live-feed check for the co-pilot and the what-if planner on Pi 5 (rules, no LLM).

Run from the repo root, inside the 2 GiB / 0-swap cgroup (see bench/eval_canonical_pi5.py):
  systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 -p AllowedCPUs=2-3 \
      python3 bench/pi5_copilot_whatif_latency.py --db demo/data/vehicle_demo.sqlite \
      --out results/pi5/copilot_whatif_latency.json --server-test

Phases (warmup calls are timed too but reported separately and excluded from the headline stats):
  copilot_store  copilot.evaluate() on the store, as CopilotWatcher calls it (planned_km=None)
  copilot_live   CopilotWatcher.tick() with a real LiveTelemetryStream ticked by hand (1 Hz sim)
                 through a 12 s overheat ramp, then hold
  whatif         Pipeline(mode="rules").ask() for four what-if questions, no LLM
  server_test    demo.server on 127.0.0.1 for ~4 min: idle CPU share of the watcher thread, POST
                 /api/fault overheat_ramp, time to the first live_feed alert, reset, stop.

Refuses to run while another llama-server or `python -u` benchmark is alive, and refuses to start a
timed phase at >= 62 C (abort at >= 75 C). Records clock, throttle flags and the rakshak cap before
and after. Pure stdlib; the store is opened read-only by the copilot path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import run_manifest  # noqa: E402
from demo import copilot as cpl  # noqa: E402
from demo import live_stream  # noqa: E402
from demo.pipeline import Pipeline  # noqa: E402

SCHEMA = "vehiclegpt.copilot_whatif_latency.v1"
WHATIF_QUESTIONS = [
    "If I drive at 90 instead of 110, how much range do I gain?",
    "Can I do 180 km with 40% left?",
    "Can I do 60 km with 40% left?",
    "What speed gets me 180 km with 15% reserve?",
]
TEMP_START_MAX_C = 62.0
TEMP_ABORT_C = 75.0
SERVER_PORT = 18990
SERVER_HOST = "127.0.0.1"


# ---------------------------------------------------------------- telemetry

def _vcgencmd(*args: str) -> str | None:
    try:
        return subprocess.run(["vcgencmd", *args], capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def temp_c() -> float | None:
    out = _vcgencmd("measure_temp")
    if not out or "=" not in out:
        return None
    try:
        return float(out.split("=", 1)[1].rstrip("'C").replace("'C", ""))
    except ValueError:
        return None


def telemetry() -> dict[str, Any]:
    clk = _vcgencmd("measure_clock", "arm")
    thr = _vcgencmd("get_throttled")
    clock_mhz = None
    if clk and "=" in clk:
        try:
            clock_mhz = round(int(clk.split("=", 1)[1]) / 1e6, 1)
        except ValueError:
            pass
    throttled = thr.split("=", 1)[1] if thr and "=" in thr else None
    low = None
    if throttled:
        try:
            low = hex(int(throttled, 16) & 0xF)
        except ValueError:
            pass
    rakshak: dict[str, Any] = {}
    try:
        st = json.loads(Path("/run/rakshak/thermal.json").read_text())
        rakshak = {k: st.get(k) for k in ("cap_mhz", "ceiling_mhz", "floor_mhz", "temp_c", "avg_temp_c",
                                          "throttled", "running", "last_action")}
    except (OSError, json.JSONDecodeError):
        rakshak = {"unreadable": True}
    return {"ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "temp_c": temp_c(),
            "arm_clock_mhz": clock_mhz, "throttled_full": throttled, "throttled_low_nibble": low,
            "rakshak_thermal": rakshak}


def other_benchmarks() -> list[str]:
    """Live processes that look like another agent's llama-server or `python -u` benchmark."""
    me = {os.getpid(), os.getppid()}
    hits = []
    for pid_s in os.listdir("/proc"):
        if not pid_s.isdigit() or int(pid_s) in me:
            continue
        try:
            argv = Path(f"/proc/{pid_s}/cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        argv = [a.decode("utf-8", "replace") for a in argv if a]
        if not argv:
            continue
        if os.path.basename(argv[0]) == "llama-server":
            hits.append(f"{pid_s}: {' '.join(argv)[:120]}")
        elif "-u" in argv[1:] and any(os.path.basename(a).startswith("python") for a in argv[:1]):
            hits.append(f"{pid_s}: {' '.join(argv)[:120]}")
    return hits


def cgroup_files() -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        rel = [ln for ln in Path("/proc/self/cgroup").read_text().splitlines() if ln.startswith("0::")][0][3:]
    except (OSError, IndexError):
        return {"error": "no cgroup v2 path"}
    base = Path("/sys/fs/cgroup") / rel.lstrip("/")
    for name in ("memory.max", "memory.swap.max", "memory.peak", "memory.current", "cpuset.cpus.effective"):
        try:
            out[name] = (base / name).read_text().strip()
        except OSError:
            out[name] = None
    for key in ("memory.max", "memory.swap.max", "memory.peak", "memory.current"):
        if out.get(key) and out[key].isdigit():
            out[key + "_bytes"] = int(out[key])
    out["cgroup_path"] = str(base)
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- stats

def percentile(sorted_xs: list[float], p: float) -> float:
    """Linear interpolation between order statistics (numpy default)."""
    if not sorted_xs:
        return math.nan
    k = (len(sorted_xs) - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (k - lo)


def stats_ms(samples_s: list[float]) -> dict[str, Any]:
    xs = sorted(s * 1000.0 for s in samples_s)
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "p50_ms": round(percentile(xs, 50), 3), "p95_ms": round(percentile(xs, 95), 3),
            "p99_ms": round(percentile(xs, 99), 3), "max_ms": round(xs[-1], 3),
            "mean_ms": round(sum(xs) / len(xs), 3)}


def timed(fn, n: int, warmup: int) -> tuple[list[float], list[float], list[Any]]:
    """Run fn() warmup+n times; return (warmup durations, timed durations, last results)."""
    w, t, last = [], [], []
    for i in range(warmup + n):
        t0 = time.perf_counter()
        res = fn(i)
        dt = time.perf_counter() - t0
        (w if i < warmup else t).append(dt)
        if i >= warmup:
            last.append(res)
    return w, t, last


# ---------------------------------------------------------------- phases

def phase_copilot_store(db: str, n: int, warmup: int) -> dict[str, Any]:
    now = cpl.latest_ts(db, "synthetic")
    counts: list[int] = []

    def call(_i: int):
        alerts = cpl.evaluate(db, now, vehicle_key="synthetic", planned_km=None)
        counts.append(len(alerts))
        return len(alerts)

    w, t, _ = timed(call, n, warmup)
    return {"store_now_ts": now, "planned_km": None, "warmup": stats_ms(w), "timed": stats_ms(t),
            "alerts_per_call_min_max": [min(counts), max(counts)] if counts else None}


def phase_copilot_live(db: str, n: int, warmup: int) -> dict[str, Any]:
    live = live_stream.LiveTelemetryStream()  # not started: ticked by hand, one tick = 1 s of sim time
    watcher = cpl.CopilotWatcher(db, live=live)  # not started: tick() is called directly, as run() would
    ramp_start = warmup  # overheat ramp begins after the warmup ticks
    first_live_alert: dict[str, Any] = {}
    live_alert_ticks = 0
    pre_ramp_live_alerts: list[int] = []

    def call(i: int):
        nonlocal live_alert_ticks
        if i == ramp_start:
            live.trigger_fault("overheat_ramp")
        with live._lock:
            live._tick_locked()
        watcher.tick()
        latest = watcher.latest()
        has_live = any("live_feed" in json.dumps(a) for a in latest.get("alerts", []))
        if has_live and i < ramp_start:
            pre_ramp_live_alerts.append(i)
        if has_live:
            live_alert_ticks += 1
            if not first_live_alert:
                with live._lock:
                    temp_now = live._ring[-1].get("battery_temp_c")
                first_live_alert.update({"tick_index": i, "sim_seconds_after_ramp_start": i - ramp_start,
                                         "battery_temp_c_at_alert": temp_now,
                                         "keys": [a.get("key") for a in latest["alerts"]]})
        return has_live

    w, t, _ = timed(call, n, warmup)
    ev_t = []
    for _ in range(n):  # the live evaluation alone, on the ring as it stands at the end of the run
        t0 = time.perf_counter()
        cpl.evaluate_live(cpl.live_frames(live))
        ev_t.append(time.perf_counter() - t0)
    return {"ramp_start_tick": ramp_start, "warmup": stats_ms(w), "timed": stats_ms(t),
            "evaluate_live_only": stats_ms(ev_t),
            "ticks_with_live_feed_alert": live_alert_ticks, "first_live_feed_alert": first_live_alert or None,
            "pre_ramp_live_feed_alert_ticks": pre_ramp_live_alerts,
            "note": ("watcher.tick() back-to-back, not every 5 s. The 1 Hz sim advances once per call. The "
                     "AlertFilter cooldowns use the wall clock, as in production.")}


def phase_whatif(db: str, n: int, warmup: int) -> dict[str, Any]:
    pipe = Pipeline(db, mode="rules")
    out: dict[str, Any] = {}
    for q in WHATIF_QUESTIONS:
        first: dict[str, Any] = {}

        def call(i: int, q=q):
            res = pipe.ask(q, vehicle="synthetic")
            if not first:
                first.update({"status": res.get("status"), "family": res.get("family"),
                              "spoken": str(res.get("spoken", ""))[:200]})
            return res

        w, t, _ = timed(call, n, warmup)
        out[q] = {"warmup": stats_ms(w), "timed": stats_ms(t), "first_response": first}
    return out


# ---------------------------------------------------------------- server test

def _http(method: str, path: str, body: dict | None = None, csrf: str | None = None) -> dict[str, Any]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://{SERVER_HOST}:{SERVER_PORT}{path}", data=data, method=method)
    req.add_header("Host", f"{SERVER_HOST}:{SERVER_PORT}")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    if csrf:
        req.add_header("X-VehicleGPT-CSRF", csrf)
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _thread_cpu_s(pid: int, comm: str) -> float:
    """Summed utime+stime (s) of the threads of pid whose kernel name is comm."""
    tck = os.sysconf("SC_CLK_TCK")
    total = 0
    for tid in os.listdir(f"/proc/{pid}/task"):
        try:
            name = Path(f"/proc/{pid}/task/{tid}/comm").read_text().strip()
            if name != comm:
                continue
            stat = Path(f"/proc/{pid}/task/{tid}/stat").read_text()
            fields = stat.rsplit(")", 1)[1].split()
            total += int(fields[11]) + int(fields[12])
        except (OSError, IndexError, ValueError):
            continue
    return total / tck


def phase_server(db: str, idle_s: float, watch_s: float, post_reset_s: float) -> dict[str, Any]:
    log_path = ROOT / "results" / "pi5" / "copilot_whatif_server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logf = open(log_path, "w")
    proc = subprocess.Popen([sys.executable, "-m", "demo.server", "--db", db, "--no-llm", "--no-voice",
                             "--cel", "--port", str(SERVER_PORT)], cwd=str(ROOT), stdout=logf,
                            stderr=subprocess.STDOUT)
    res: dict[str, Any] = {"pid": proc.pid, "port": SERVER_PORT, "bind": SERVER_HOST,
                           "argv": ["-m", "demo.server", "--db", os.path.basename(db), "--no-llm", "--no-voice",
                                    "--cel", "--port", str(SERVER_PORT)], "log": str(log_path.relative_to(ROOT))}
    try:
        health = None
        t_end = time.time() + 60
        while time.time() < t_end:  # readiness: bounded, once per 0.5 s
            try:
                health = _http("GET", "/api/health")
                break
            except (urllib.error.URLError, ConnectionError, OSError):
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited early rc={proc.returncode}")
                time.sleep(0.5)
        if health is None:
            raise RuntimeError("server did not answer /api/health within 60 s")
        csrf = health["csrf_token"]
        res["health"] = {k: health.get(k) for k in ("live", "model", "db", "build")}
        cpu0 = _thread_cpu_s(proc.pid, "vgpt-copilot")
        t0 = time.time()
        time.sleep(idle_s)  # idle minute, before any fault
        cpu1 = _thread_cpu_s(proc.pid, "vgpt-copilot")
        res["watcher_idle"] = {"window_s": round(time.time() - t0, 1),
                               "cpu_s": round(cpu1 - cpu0, 3),
                               "cpu_share_pct_of_one_core": round(100.0 * (cpu1 - cpu0) / (time.time() - t0), 3)}
        res["telemetry_before_fault"] = telemetry()
        inj = time.time()
        snap = _http("POST", "/api/fault", {"action": "overheat_ramp"}, csrf=csrf)
        res["fault_response_store_sync"] = snap.get("store_sync")
        first = None
        n_polls = 0
        while time.time() - inj < 180:  # bounded wait, 0.5 s cadence, 180 s cap
            n_polls += 1
            body = _http("GET", "/api/driver/alerts")
            hits = [a for a in body.get("alerts", []) if "live_feed" in json.dumps(a)]
            if hits:
                first = {"t_s": round(time.time() - inj, 2), "watcher": body.get("watcher"),
                         "keys": [a.get("key") for a in hits], "family": hits[0].get("family"),
                         "tier": hits[0].get("tier"), "text": str(hits[0].get("text", ""))[:200]}
                break
            time.sleep(0.5)
        res["injection_to_first_live_feed_alert"] = first
        res["alert_polls"] = n_polls
        res["telemetry_at_alert"] = telemetry()
        _http("POST", "/api/fault", {"action": "reset"}, csrf=csrf)
        time.sleep(post_reset_s)
        final = _http("GET", "/api/driver/alerts")
        res["after_reset_live_feed_alerts"] = sum("live_feed" in json.dumps(a) for a in final.get("alerts", []))
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        logf.close()
        res["stopped_rc"] = proc.returncode
        res["process_alive_after_stop"] = os.path.exists(f"/proc/{proc.pid}")
    return res


# ---------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default="demo/data/vehicle_demo.sqlite")
    ap.add_argument("--out", default="results/pi5/copilot_whatif_latency.json")
    ap.add_argument("--n-copilot", type=int, default=200)
    ap.add_argument("--n-whatif", type=int, default=50)
    ap.add_argument("--warmup-copilot", type=int, default=20)
    ap.add_argument("--warmup-whatif", type=int, default=5)
    ap.add_argument("--server-test", action="store_true")
    ap.add_argument("--idle-s", type=float, default=60.0)
    ap.add_argument("--post-reset-s", type=float, default=60.0)
    args = ap.parse_args(argv)

    db = str(Path(args.db).resolve())
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out

    busy = other_benchmarks()
    if busy:
        print("ABORT: another benchmark is running; not touching it:\n  " + "\n  ".join(busy), file=sys.stderr)
        return 3
    t_pre = telemetry()
    temp0 = t_pre["temp_c"]
    if temp0 is None or temp0 >= TEMP_START_MAX_C:
        print(f"ABORT: Pi at {temp0} C; timed runs need < {TEMP_START_MAX_C} C", file=sys.stderr)
        return 4

    result: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {"node": platform.node(), "machine": platform.machine(), "python": platform.python_version(),
                 "kernel": platform.release()},
        "git_sha": run_manifest._git_sha(None),
        "input_sha256": {"store": sha256(Path(db)), "harness": sha256(Path(__file__))},
        "store_path": os.path.relpath(db, ROOT),
        "telemetry_before": t_pre,
        "cap_at_start": cgroup_files(),
    }
    result["copilot_store"] = phase_copilot_store(db, args.n_copilot, args.warmup_copilot)
    result["copilot_live"] = phase_copilot_live(db, args.n_copilot, args.warmup_copilot)
    result["whatif"] = phase_whatif(db, args.n_whatif, args.warmup_whatif)
    result["max_rss_mb_script"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    if args.server_test:
        busy = other_benchmarks()
        if busy or (temp_c() or 0) >= TEMP_ABORT_C:
            result["server_test"] = {"skipped": True, "busy": busy, "temp_c": temp_c()}
        else:
            result["server_test"] = phase_server(db, args.idle_s, 0.0, args.post_reset_s)
    result["telemetry_after"] = telemetry()
    cg = cgroup_files()
    result["cap_at_end"] = cg
    result["memory"] = {
        "ru_maxrss_mb_script": result["max_rss_mb_script"],
        "cgroup_memory_peak_mb": round(int(cg["memory.peak"]) / 2**20, 1) if str(cg.get("memory.peak", "")).isdigit() else None,
        "cgroup_memory_max_bytes": cg.get("memory.max_bytes"),
        "cgroup_swap_max": cg.get("memory.swap.max"),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    run_manifest.write_manifest(
        out.with_name(out.stem + ".run-manifest.json"),
        harness_path=Path(__file__),
        git_sha=result["git_sha"],
        dataset_path=db,
        extra={"stage": "copilot_whatif_latency", "input_sha256": result["input_sha256"],
               "cap": {"memory_peak_bytes": cg.get("memory.peak"), "memory_max": cg.get("memory.max"),
                       "swap_max": cg.get("memory.swap.max")},
               "telemetry_before": t_pre, "telemetry_after": result["telemetry_after"]},
    )
    print(json.dumps({k: result[k] for k in ("copilot_store", "copilot_live")}, indent=1)[:1200])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
