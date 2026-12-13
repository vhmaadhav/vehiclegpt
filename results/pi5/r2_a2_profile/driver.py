#!/usr/bin/env python3
"""R2 A1/A2 profiling driver (runs on the Pi under a systemd scope, MemoryMax=2G).

Workload: data/stress_100.jsonl (100 items, Pipeline with trained router + VSS retriever, as in
bench/eval_stress.py) and the built-in CAN replay sessions (replay_session + ask_about_incident).
Never reads bench/heldout_r2 or bench/heldout_v2.
"""
import argparse
import collections
import csv
import cProfile
import datetime as dt
import io
import json
import os
import pstats
import subprocess
import sys
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--tree", required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--binary", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--ctx", type=int, default=2048)
ap.add_argument("--port", type=int, default=8091)
ap.add_argument("--limit", type=int, default=0, help="smoke test only: first N items and sessions")
args = ap.parse_args()

LAUNCH_T = float(os.environ.get("LAUNCH_T") or time.time())
T_ENTRY = time.time()
OUT = args.out
TREE = args.tree
os.makedirs(OUT, exist_ok=True)
os.chdir(TREE)
sys.path.insert(0, TREE)
sys.path.insert(0, os.path.join(TREE, "bench"))

STAGES = {"launch_to_entry_s": round(T_ENTRY - LAUNCH_T, 3)}


def mark(name):
    STAGES[name] = round(time.time() - LAUNCH_T, 3)


# ---------- device and memory probes ----------
def vc(cmd):
    return subprocess.run(["vcgencmd", cmd], capture_output=True, text=True).stdout.strip()


def device():
    clk = int(vc("measure_clock arm").split("=")[1])
    temp = float(vc("measure_temp").split("=")[1].split("'")[0])
    thr = vc("get_throttled").split("=")[1]
    return {"clock_hz": clk, "temp_c": temp, "throttled": thr,
            "throttled_low_nibble": int(thr, 16) & 0xF}


PAUSES = []


def thermal_gate(where):
    d = device()
    if d["temp_c"] >= 78.0:
        t0 = time.time()
        start = d["temp_c"]
        while d["temp_c"] > 65.0:
            time.sleep(5)
            d = device()
        PAUSES.append({"where": where, "start_temp_c": start, "end_temp_c": d["temp_c"],
                       "paused_s": round(time.time() - t0, 1)})
    return d


def cgroup_dir():
    for line in open("/proc/self/cgroup"):
        if line.startswith("0::"):
            return "/sys/fs/cgroup" + line.strip().split("::", 1)[1]
    return None


CG = cgroup_dir()


def cg_read(name):
    try:
        return open(os.path.join(CG, name)).read().strip()
    except OSError:
        return None


def cg_stat():
    d = {}
    try:
        for line in open(os.path.join(CG, "memory.stat")):
            k, v = line.split()
            d[k] = int(v)
    except OSError:
        pass
    return d


def smaps(pid):
    out = {"rss_kb": None, "pss_kb": None, "anon_kb": None}
    names = {"Rss": "rss_kb", "Pss": "pss_kb", "Anonymous": "anon_kb"}
    try:
        for line in open(f"/proc/{pid}/smaps_rollup"):
            k, _, v = line.partition(":")
            if k in names:
                out[names[k]] = int(v.split()[0])
    except OSError:
        pass
    return out


MEM_ROWS = []


def mem_sample(tag, item, llama_pid):
    s = smaps(os.getpid())
    l = smaps(llama_pid) if llama_pid else {}
    row = {"tag": tag, "item": item, "t_s": round(time.time() - LAUNCH_T, 2),
           "py_rss_kb": s["rss_kb"], "py_pss_kb": s["pss_kb"], "py_anon_kb": s["anon_kb"],
           "llama_rss_kb": l.get("rss_kb"), "llama_pss_kb": l.get("pss_kb"),
           "llama_anon_kb": l.get("anon_kb"), "cg_current_bytes": cg_read("memory.current")}
    MEM_ROWS.append(row)
    return row


# ---------- imports (timed one by one) ----------
IMPORTS = {}


def timed_import(mod):
    t = time.perf_counter()
    __import__(mod)
    IMPORTS[mod] = round((time.perf_counter() - t) * 1000, 1)


for mod in ["sqlite3", "urllib.request", "demo.store", "demo.llm", "demo.intent_router",
            "demo.signal_retriever", "demo.pipeline", "cyber_physical.product", "cyber_physical"]:
    timed_import(mod)
from demo import intent_router, signal_retriever, pipeline as P, llm as LL  # noqa: E402
from cyber_physical import VehicleGPTProductService, list_replay_sessions  # noqa: E402
mark("imports_done")
mem_sample("post_import", -1, None)

# ---------- router / retriever / store / product init ----------
t = time.perf_counter()
intent_router.get_router()
STAGES["router_init_ms"] = round((time.perf_counter() - t) * 1000, 1)
t = time.perf_counter()
signal_retriever.get_retriever()
STAGES["retriever_init_ms"] = round((time.perf_counter() - t) * 1000, 1)
mark("router_retriever_done")

DB = os.path.join(TREE, "demo", "data", "vehicle_demo.sqlite")
t = time.perf_counter()
rd = P.Reader(DB, max_rows=200_000, max_ms=500)
rd.close()
STAGES["store_open_ms"] = round((time.perf_counter() - t) * 1000, 1)
t = time.perf_counter()
pre = P.Pipeline(DB, llm=None, use_trained_router=True, use_vss_retriever=True)
(pre._available_signal_labels("synthetic") if hasattr(pre, "_available_signal_labels") else None)
STAGES["store_first_read_ms"] = round((time.perf_counter() - t) * 1000, 1)
mark("store_done")

INC_DB = os.path.join(OUT, "incidents.sqlite")
if os.path.exists(INC_DB):
    os.remove(INC_DB)
t = time.perf_counter()
product = VehicleGPTProductService(INC_DB, llm=None)
STAGES["product_init_ms"] = round((time.perf_counter() - t) * 1000, 1)
mark("product_init_done")
mem_sample("pre_llama", -1, None)

# ---------- LLM timing wrapper (measures time inside LlamaClient.complete) ----------
LLM = {"t": 0.0, "n": 0}
_orig_complete = LL.LlamaClient.complete


def _timed_complete(self, *a, **k):
    t0 = time.perf_counter()
    try:
        return _orig_complete(self, *a, **k)
    finally:
        LLM["t"] += time.perf_counter() - t0
        LLM["n"] += 1


LL.LlamaClient.complete = _timed_complete

# ---------- llama-server spawn and readiness ----------
BASE = f"http://127.0.0.1:{args.port}"
env = dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(os.path.realpath(args.binary)))
logf = open(os.path.join(OUT, "llama-server.log"), "w")
cmd = [args.binary, "-m", args.model, "--host", "127.0.0.1", "--port", str(args.port),
       "-c", str(args.ctx), "-ngl", "0", "-t", str(args.threads), "--jinja", "-np", "1"]
t_spawn = time.time()
proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
while True:
    if proc.poll() is not None:
        raise SystemExit(f"llama-server exited with {proc.returncode}")
    try:
        with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
            if r.status == 200:
                break
    except Exception:
        pass
    time.sleep(0.05)
    if time.time() - t_spawn > 300:
        raise SystemExit("llama-server not healthy in 300 s")
STAGES["llama_spawn_s"] = round(t_spawn - LAUNCH_T, 3)
STAGES["llama_ready_s"] = round(time.time() - t_spawn, 3)
mark("llama_ready")
mem_sample("llama_ready", -1, proc.pid)

llm = LL.LlamaClient(BASE, timeout=120)
product.llm = llm
pipe = P.Pipeline(DB, llm=llm, use_trained_router=True, use_vss_retriever=True)

# ---------- stress-100 workload ----------
SPECS = [json.loads(line) for line in open(os.path.join(TREE, "data", "stress_100.jsonl"), encoding="utf-8")
         if line.strip()]
if args.limit:
    SPECS = SPECS[:args.limit]
KLASS = {"diagnostics": "complex", "paraphrases": "short", "dates_spoken": "short",
         "refusals": "refusal", "provenance_partial": "partial"}
ROWS = []
for i, s in enumerate(SPECS):
    d_before = thermal_gate(f"stress:{s['id']}")
    ref = dt.datetime.fromisoformat(s["reference_time"]) if s.get("reference_time") else None
    llm0, n0 = LLM["t"], LLM["n"]
    err, res = None, {}
    t0 = time.perf_counter()
    try:
        res = pipe.ask(s["question"], s["vehicle"], reference_time=ref)
    except Exception as e:  # record and continue
        err = repr(e)
    wall_ms = (time.perf_counter() - t0) * 1000
    d_after = device()
    m = mem_sample("stress", s["id"], proc.pid)
    if i == 0:
        mark("first_answer_done")
        STAGES["first_answer_ms"] = round(wall_ms, 1)
        STAGES["first_answer_status"] = res.get("status") if isinstance(res, dict) else None
    ROWS.append({
        "id": s["id"], "category": s["category"], "klass": KLASS.get(s["category"], "other"),
        "wall_ms": round(wall_ms, 1),
        "pipeline_total_ms": (res.get("timings") or {}).get("total_ms") if isinstance(res, dict) else None,
        "llm_ms": round((LLM["t"] - llm0) * 1000, 1), "llm_calls": LLM["n"] - n0,
        "path": (res.get("path") or {}).get("kind") if isinstance(res, dict) else None,
        "status": res.get("status") if isinstance(res, dict) else None,
        "status_ok": (isinstance(res, dict) and res.get("status") in s["expected_status"]),
        "family": res.get("family") if isinstance(res, dict) else None,
        "error": err,
        "clock_before_hz": d_before["clock_hz"], "temp_before_c": d_before["temp_c"],
        "thr_before": d_before["throttled_low_nibble"],
        "clock_after_hz": d_after["clock_hz"], "temp_after_c": d_after["temp_c"],
        "thr_after": d_after["throttled_low_nibble"],
        "py_pss_kb": m["py_pss_kb"], "llama_pss_kb": m["llama_pss_kb"],
        "cg_current_bytes": m["cg_current_bytes"],
    })
mark("stress_done")

# ---------- CAN sessions ----------
def find_op_ids(obj, out=None):
    out = [] if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "op_incident_id" and isinstance(v, str) and v not in out:
                out.append(v)
            else:
                find_op_ids(v, out)
    elif isinstance(obj, list):
        for v in obj:
            find_op_ids(v, out)
    return out


QS = ["What is the next recommended physical inspection?",
      "Is the cooling degradation confirmed by independent physical channels?"]
sessions = list_replay_sessions()
if args.limit:
    sessions = sessions[:args.limit]
CAN = []
for sess in sessions:
    sid = sess["session_id"]
    thermal_gate(f"replay:{sid}")
    db = device()
    llm0 = LLM["t"]
    err, rep = None, None
    t0 = time.perf_counter()
    try:
        rep = product.replay_session(sid)
    except Exception as e:
        err = repr(e)
    wall = (time.perf_counter() - t0) * 1000
    ids = find_op_ids(rep) if rep else []
    da = device()
    mem_sample("can_replay", sid, proc.pid)
    CAN.append({"kind": "replay", "session_id": sid, "question": "", "op_incident_id": ids[0] if ids else "",
                "n_incidents": len(ids), "wall_ms": round(wall, 1),
                "llm_ms": round((LLM["t"] - llm0) * 1000, 1), "error": err,
                "clock_before_hz": db["clock_hz"], "temp_before_c": db["temp_c"],
                "thr_before": db["throttled_low_nibble"], "clock_after_hz": da["clock_hz"],
                "temp_after_c": da["temp_c"], "thr_after": da["throttled_low_nibble"]})
    if not ids:
        continue
    for q in QS:
        thermal_gate(f"ask:{sid}")
        db = device()
        llm0 = LLM["t"]
        err, ans = None, {}
        t0 = time.perf_counter()
        try:
            ans = product.ask_about_incident(ids[0], q)
        except Exception as e:
            err = repr(e)
        wall = (time.perf_counter() - t0) * 1000
        da = device()
        mem_sample("can_ask", sid, proc.pid)
        CAN.append({"kind": "ask", "session_id": sid, "question": q, "op_incident_id": ids[0],
                    "n_incidents": len(ids), "wall_ms": round(wall, 1),
                    "llm_ms": round((LLM["t"] - llm0) * 1000, 1), "error": err,
                    "answer_source": ans.get("answer_source"), "llm_used": ans.get("llm_used"),
                    "clock_before_hz": db["clock_hz"], "temp_before_c": db["temp_c"],
                    "thr_before": db["throttled_low_nibble"], "clock_after_hz": da["clock_hz"],
                    "temp_after_c": da["temp_c"], "thr_after": da["throttled_low_nibble"]})
mark("can_done")

# ---------- cProfile of the slowest CAN replay and ask (after the timed loops) ----------
replays = [c for c in CAN if c["kind"] == "replay" and not c["error"] and c["n_incidents"]]
asks = [c for c in CAN if c["kind"] == "ask" and not c["error"]]
if replays:
    slow = max(replays, key=lambda c: c["wall_ms"])
    pr = cProfile.Profile()
    pr.enable()
    product.replay_session(slow["session_id"])
    pr.disable()
    buf = io.StringIO()
    pstats.Stats(pr, stream=buf).sort_stats("cumulative").print_stats(15)
    open(os.path.join(OUT, "profile_replay_top15_cumulative.txt"), "w").write(
        f"session={slow['session_id']} wall_ms_in_timed_run={slow['wall_ms']}\n" + buf.getvalue())
if asks:
    slow = max(asks, key=lambda c: c["wall_ms"])
    pr = cProfile.Profile()
    pr.enable()
    product.ask_about_incident(slow["op_incident_id"], slow["question"])
    pr.disable()
    buf = io.StringIO()
    pstats.Stats(pr, stream=buf).sort_stats("cumulative").print_stats(15)
    open(os.path.join(OUT, "profile_ask_top15_cumulative.txt"), "w").write(
        f"session={slow['session_id']} q={slow['question']} wall_ms_in_timed_run={slow['wall_ms']}\n"
        + buf.getvalue())

proc.terminate()
try:
    proc.wait(timeout=15)
except subprocess.TimeoutExpired:
    proc.kill()


# ---------- outputs ----------
def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return round(xs[f] + (xs[c] - xs[f]) * (k - f), 1)


def summ(vals):
    return {"n": len(vals), "p50": pct(vals, 50), "p95": pct(vals, 95), "p99": pct(vals, 99),
            "max": round(max(vals), 1) if vals else None}


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


write_csv(os.path.join(OUT, "stress_latency.csv"), ROWS)
write_csv(os.path.join(OUT, "can_latency.csv"), CAN)
write_csv(os.path.join(OUT, "memory_samples.csv"), MEM_ROWS)

clock_hist = collections.Counter()
temps = []
for r in ROWS + CAN:
    for key in ("clock_before_hz", "clock_after_hz"):
        if r.get(key) is not None:
            clock_hist[r[key]] += 1
    for key in ("temp_before_c", "temp_after_c"):
        if r.get(key) is not None:
            temps.append(r[key])
ok_stress = [r for r in ROWS if r["error"] is None]
summary = {
    "stress_n": len(ROWS),
    "stress_errors": sum(1 for r in ROWS if r["error"]),
    "stress_status_match": sum(1 for r in ROWS if r["status_ok"]),
    "stress_by_class_wall_ms": {k: summ([r["wall_ms"] for r in ROWS if r["klass"] == k])
                                for k in ("short", "complex", "partial", "refusal")},
    "stress_all_wall_ms": summ([r["wall_ms"] for r in ROWS]),
    "stress_model_route_wall_ms": summ([r["wall_ms"] for r in ROWS if r["path"] == "model"]),
    "stress_llm_ms_total": round(sum(r["llm_ms"] for r in ROWS), 1),
    "stress_wall_ms_total": round(sum(r["wall_ms"] for r in ROWS), 1),
    "can_replay_wall_ms": summ([c["wall_ms"] for c in CAN if c["kind"] == "replay"]),
    "can_ask_wall_ms": summ([c["wall_ms"] for c in CAN if c["kind"] == "ask"]),
    "can_ask_llm_ms_total": round(sum(c["llm_ms"] for c in CAN if c["kind"] == "ask"), 1),
    "can_ask_wall_ms_total": round(sum(c["wall_ms"] for c in CAN if c["kind"] == "ask"), 1),
    "can_errors": sum(1 for c in CAN if c["error"]),
    "llm_calls_total": LLM["n"],
    "llm_ms_total": round(LLM["t"] * 1000, 1),
    "clock_hz_histogram": {str(k): v for k, v in clock_hist.items()},
    "temp_c_min": min(temps) if temps else None,
    "temp_c_max": max(temps) if temps else None,
    "pauses": PAUSES,
    "memory": {
        "peak_py_pss_kb": max((r["py_pss_kb"] or 0) for r in MEM_ROWS),
        "peak_llama_pss_kb": max((r["llama_pss_kb"] or 0) for r in MEM_ROWS),
        "peak_cg_current_bytes": max(int(r["cg_current_bytes"] or 0) for r in MEM_ROWS),
        "cgroup_memory_peak_bytes": int(cg_read("memory.peak") or 0),
        "cgroup_memory_max": cg_read("memory.max"),
        "cgroup_memory_stat_end": {k: v for k, v in cg_stat().items()
                                   if k in ("anon", "file", "file_mapped", "shmem", "file_dirty",
                                            "active_file", "inactive_file", "anon_thp", "kernel")},
        "cgroup_memory_events_end": (cg_read("memory.events") or "").replace("\n", " | "),
        "cgroup_path": CG,
    },
}
run = {"label": args.label, "tree": TREE, "binary": args.binary, "model": args.model,
       "threads": args.threads, "ctx": args.ctx, "limit": args.limit,
       "stages_s_since_launch": STAGES, "imports_ms": IMPORTS, "summary": summary}
json.dump(run, open(os.path.join(OUT, "run.json"), "w"), indent=1, default=str)
print(json.dumps({k: run["summary"][k] for k in ("stress_errors", "can_errors", "stress_status_match")}))
print("STAGES", json.dumps(STAGES))
print("DONE")
