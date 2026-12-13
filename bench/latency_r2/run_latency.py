"""R2 latency harness: 6 common categories x 30 queries through the product path on a Pi 5.

Product path: demo.pipeline.Pipeline.ask, built the way demo/server.py builds it
(trained router, VSS retriever = Arm G, LlamaClient to a llama-server). /api/ask is a thin
wrapper that JSON-encodes pipeline.ask(), so this is the same code without the HTTP hop. The
HTTP hop is measured separately with --http-check (a few /api/ask calls on the same server).

Stage breakdown, recorded per query (ms unless noted):
  router       Pipeline._route_family (intent router + rules)
  slots        date/minute extraction (_extract_slots_with_dates)
  prompt_build /apply-template round trips (chat template rendering in llama-server)
  prefill      llama prompt_ms summed over completion calls; prefill_tokens = prompt_n, cache_tokens = cache_n
  decode       llama predicted_ms summed; decode_tokens = predicted_n
  tool_sql     tools.run (SQL + envelope)
  render       render.render (spoken line and card)
  model_total  all model-path time (including HTTP)
  total        Pipeline.ask wall time
TTFT: when the answer is produced without a streamed model decode (rules or deterministic
render), the first answer token is the complete answer, so ttft = total. With a model decode,
ttft_est = prompt_ms + first decode step (prefill plus one token), which is what a streaming
client would see.

Thermal and clock: vcgencmd measure_temp / measure_clock arm / get_throttled before and after each
query and a 5 s background sampler. Temperature >= 78 C pauses the run until < 60 C (the run
aborts with a record if the pause exceeds 20 min).

Usage (on the Pi, inside the 2 GiB scope, cores 2,3):
  systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 taskset -c 2,3 \
    python3 bench/latency_r2/run_latency.py --tree ~/vehiclegpt-r2lat --db <store> \
      --model <gguf> --binary <llama-server> --out <dir> [--llama-extra "..."] [--env K=V ...]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

CATS = ["lookup", "event_list", "trend", "compare", "why", "pre_event", "freeform"]
TEMP_PAUSE_C = 78.0
TEMP_RESUME_C = 60.0
PAUSE_LIMIT_S = 20 * 60


def vcg(*args):
    try:
        out = subprocess.run(["vcgencmd", *args], capture_output=True, text=True, timeout=5).stdout.strip()
        return out.split("=", 1)[1] if "=" in out else out
    except Exception:
        return None


def device_state():
    t = vcg("measure_temp")
    clk = vcg("measure_clock", "arm")
    thr = vcg("get_throttled")
    try:
        temp = float(t.rstrip("'C")) if t else None
    except ValueError:
        temp = None
    try:
        clock_mhz = int(clk) / 1e6 if clk else None
    except ValueError:
        clock_mhz = None
    return {"temp_c": temp, "clock_mhz": clock_mhz, "throttled": thr, "t": time.time()}


def cap_mhz():
    try:
        with open("/run/rakshak/thermal.json") as fh:
            return json.load(fh).get("cap_mhz")
    except Exception:
        return None


def proc_hwm_kb(pid):
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except Exception:
        return None
    return None


class Sampler(threading.Thread):
    def __init__(self, path, period=5.0):
        super().__init__(daemon=True)
        self.path, self.period, self.stop_ev = path, period, threading.Event()

    def run(self):
        with open(self.path, "w") as fh:
            while not self.stop_ev.is_set():
                s = device_state()
                fh.write(json.dumps(s) + "\n")
                fh.flush()
                self.stop_ev.wait(self.period)


def thermal_guard(log):
    s = device_state()
    if s["temp_c"] is None or s["temp_c"] < TEMP_PAUSE_C:
        return None
    t0 = time.time()
    log(f"THERMAL PAUSE at {s['temp_c']} C, waiting for < {TEMP_RESUME_C} C")
    while True:
        time.sleep(10)
        s = device_state()
        if s["temp_c"] is not None and s["temp_c"] < TEMP_RESUME_C:
            break
        if time.time() - t0 > PAUSE_LIMIT_S:
            raise SystemExit("ABORT: still above 60 C after 20 min pause")
    log(f"resumed at {s['temp_c']} C after {round(time.time() - t0)} s")
    return {"paused_s": round(time.time() - t0, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--queries", default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--llama-extra", default="", help="extra llama-server flags, shell-quoted")
    ap.add_argument("--warmup", type=int, default=6, help="unrecorded queries before timing (one per category)")
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N recorded queries")
    ap.add_argument("--env", action="append", default=[], help="K=V passed to the product code")
    ap.add_argument("--label", default="run")
    ap.add_argument("--http-check", type=int, default=0, help="also send N /api/ask-equivalent JSON calls")
    args = ap.parse_args(argv)

    import shlex
    for kv in args.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, "run.log"), "w")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    tree = os.path.abspath(args.tree)
    sys.path[0:0] = [tree, os.path.join(tree, "bench")]
    os.chdir(tree)
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

    sampler = Sampler(os.path.join(args.out, "thermal.jsonl"))
    sampler.start()
    qpath = args.queries or os.path.join(tree, "bench", "latency_r2", "queries", "latency_queries.jsonl")
    queries = [json.loads(line) for line in open(qpath, encoding="utf-8") if line.strip()]

    # --- llama-server ---------------------------------------------------------
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(os.path.realpath(args.binary)))
    cmd = [args.binary, "-m", args.model, "--host", "127.0.0.1", "--port", str(args.port),
           "-c", str(args.ctx), "-ngl", "0", "-t", str(args.threads), "--jinja", "-np", "1"]
    cmd += shlex.split(args.llama_extra)
    with open(os.path.join(args.out, "llama_cmd.txt"), "w") as fh:
        fh.write(" ".join(shlex.quote(c) for c in cmd) + "\n")
    llog = open(os.path.join(args.out, "llama-server.log"), "w")
    t_spawn = time.time()
    proc = subprocess.Popen(cmd, stdout=llog, stderr=subprocess.STDOUT, env=env)
    base = f"http://127.0.0.1:{args.port}"
    while True:
        if proc.poll() is not None:
            raise SystemExit(f"llama-server exited {proc.returncode}")
        try:
            with urllib.request.urlopen(base + "/health", timeout=2) as r:
                if r.status == 200:
                    break
        except (urllib.error.URLError, OSError):
            pass
        if time.time() - t_spawn > 300:
            raise SystemExit("llama-server not healthy in 300 s")
        time.sleep(0.5)
    ready_s = round(time.time() - t_spawn, 2)
    log(f"llama-server ready in {ready_s} s, cmd: {' '.join(cmd)}")

    # --- product path with stage instrumentation -------------------------------
    import demo.pipeline as P
    import demo.llm as L
    import demo.render as R
    import demo.tools as T
    from demo.llm import LlamaClient
    from demo.pipeline import Pipeline

    stage = {}

    def acc(key, ms):
        stage[key] = stage.get(key, 0.0) + ms

    orig_apply = LlamaClient.apply_template
    orig_complete = LlamaClient.complete

    def apply_t(self, messages):
        t = time.perf_counter()
        out = orig_apply(self, messages)
        acc("prompt_build", (time.perf_counter() - t) * 1000)
        return out

    def complete_t(self, prompt, grammar, n_predict):
        t = time.perf_counter()
        content, tm = orig_complete(self, prompt, grammar, n_predict)
        acc("model_http", (time.perf_counter() - t) * 1000)
        acc("prefill_ms", float(tm.get("prompt_ms") or 0.0))
        acc("prefill_tokens", float(tm.get("prompt_n") or 0))
        acc("cache_tokens", float(tm.get("cache_n") or 0))
        acc("decode_ms", float(tm.get("predicted_ms") or 0.0))
        acc("decode_tokens", float(tm.get("predicted_n") or 0))
        acc("model_calls", 1.0)
        if "first_step_ms" not in stage:  # TTFT estimate: prefill plus one decode step
            stage["first_step_ms"] = float(tm.get("prompt_ms") or 0.0) + float(tm.get("predicted_per_token_ms") or 0.0)
        return content, tm

    LlamaClient.apply_template = apply_t
    LlamaClient.complete = complete_t

    def wrap(mod, name, key):
        fn = getattr(mod, name)

        def inner(*a, **k):
            t = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                acc(key, (time.perf_counter() - t) * 1000)
        setattr(mod, name, inner)

    wrap(T, "run", "tool_sql")
    wrap(R, "render", "render")
    orig_route = Pipeline._route_family

    def route_t(self, question):
        t = time.perf_counter()
        try:
            return orig_route(self, question)
        finally:
            acc("router", (time.perf_counter() - t) * 1000)
    Pipeline._route_family = route_t
    orig_slots = Pipeline._extract_slots_with_dates

    def slots_t(self, *a, **k):
        t = time.perf_counter()
        try:
            return orig_slots(self, *a, **k)
        finally:
            acc("slots", (time.perf_counter() - t) * 1000)
    Pipeline._extract_slots_with_dates = slots_t

    llm = LlamaClient(base, timeout=120)
    pipe = Pipeline(args.db, llm=llm, use_trained_router=True, use_vss_retriever=True)

    def run_one(q):
        stage.clear()
        before = device_state()
        import datetime as dt
        ref = dt.datetime.fromisoformat(q["reference_time"].replace("Z", "+00:00")) if q.get("reference_time") else None
        t0 = time.perf_counter()
        res = pipe.ask(q["question"], vehicle=q.get("vehicle", "synthetic"), reference_time=ref)
        total = (time.perf_counter() - t0) * 1000
        after = device_state()
        path = res.get("path") or {}
        model_calls = int(stage.get("model_calls", 0))
        if model_calls:
            ttft = stage.get("first_step_ms", total)
        else:
            ttft = total
        rec = {
            "category": q["category"], "qid": q["qid"], "question": q["question"],
            "expected_family": q["expected_family"], "family": res.get("family"),
            "status": res.get("status"), "route": path.get("kind"),
            "fallback": path.get("fallback"), "answer": res.get("spoken"),
            "total_ms": round(total, 2), "ttft_ms": round(ttft, 2),
            "model_calls": model_calls,
            "stages": {k: round(v, 2) for k, v in stage.items() if k not in ("model_calls",)},
            "temp_before": before["temp_c"], "temp_after": after["temp_c"],
            "clock_mhz_before": before["clock_mhz"], "clock_mhz_after": after["clock_mhz"],
            "throttled_after": after["throttled"],
        }
        return rec

    # warm-up: one query per category, unrecorded
    seen_cat = set()
    warm = []
    for q in queries:
        if q["category"] not in seen_cat and len(warm) < args.warmup:
            seen_cat.add(q["category"])
            warm.append(q)
    for q in warm:
        run_one(q)
    log(f"warm-up done ({len(warm)} queries)")

    records = []
    run_t0 = time.time()
    todo = queries[: args.limit] if args.limit else queries
    rec_path = os.path.join(args.out, "records.jsonl")
    aborted = None
    with open(rec_path, "w", encoding="utf-8") as out:
        for i, q in enumerate(todo):
            pause = thermal_guard(log)
            try:
                rec = run_one(q)
            except Exception as exc:  # one bad query must not stop the run
                rec = {"category": q["category"], "qid": q["qid"], "question": q["question"],
                       "error": f"{type(exc).__name__}: {exc}"[:300], "total_ms": None}
            if pause:
                rec["thermal_pause_s"] = pause["paused_s"]
            records.append(rec)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            log(f"{i + 1}/{len(todo)} {q['qid']} total={rec.get('total_ms')} status={rec.get('status')} "
                f"temp={rec.get('temp_after')} clk={rec.get('clock_mhz_after')}")

    # --- http-check: the real HTTP handler against the same pipeline ----------
    http_rows = []
    if args.http_check:
        from http.server import ThreadingHTTPServer
        import demo.server as S

        class _Pipe:
            def ask(self, question, vehicle="synthetic", reference_time=None):
                return pipe.ask(question, vehicle, reference_time)

        httpd = ThreadingHTTPServer(("127.0.0.1", args.port + 1), S.make_handler(_Pipe(), args.db))
        import threading as th
        th.Thread(target=httpd.serve_forever, daemon=True).start()
        for q in queries[: args.http_check]:
            body = json.dumps({"question": q["question"], "vehicle": "synthetic"}).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{args.port + 1}/api/ask", data=body,
                                         headers={"Content-Type": "application/json"})
            t = time.perf_counter()
            with urllib.request.urlopen(req, timeout=120) as r:
                payload = json.loads(r.read())
            http_rows.append({"qid": q["qid"], "http_ms": round((time.perf_counter() - t) * 1000, 2),
                              "pipeline_total_ms": payload.get("timings", {}).get("total_ms")})
        httpd.shutdown()

    hwm = proc_hwm_kb(proc.pid)
    proc.terminate()
    proc.wait(timeout=30)
    sampler.stop_ev.set()

    # --- summary ----------------------------------------------------------------
    def pct(vals, p):
        vals = sorted(vals)
        if not vals:
            return None
        k = (len(vals) - 1) * p / 100.0
        lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
        return round(vals[lo] + (vals[hi] - vals[lo]) * (k - lo), 1)

    summ = {"label": args.label, "tree": tree, "model": os.path.basename(args.model), "threads": args.threads,
            "cpus": "2,3", "llama_cmd": cmd, "env": args.env, "ready_s": ready_s,
            "cap_mhz_at_start": cap_mhz(), "llama_peak_rss_kb": hwm,
            "self_peak_rss_kb": int(next((l.split()[1] for l in open("/proc/self/status") if l.startswith("VmHWM:")), 0)),
            "run_wall_s": round(time.time() - run_t0, 1), "categories": {}}
    for c in CATS:
        rs = [r for r in records if r.get("category") == c and r.get("total_ms") is not None]
        tot = [r["total_ms"] for r in rs]
        ttft = [r["ttft_ms"] for r in rs]
        summ["categories"][c] = {
            "n": len(rs), "errors": sum(1 for r in records if r.get("category") == c and r.get("error")),
            "p50_ms": pct(tot, 50), "p95_ms": pct(tot, 95), "p99_ms": pct(tot, 99),
            "mean_ms": round(statistics.mean(tot), 1) if tot else None,
            "ttft_p50_ms": pct(ttft, 50), "ttft_p95_ms": pct(ttft, 95),
            "answered": sum(1 for r in rs if r.get("status") in ("ok", "partial_coverage")),
            "model_calls_mean": round(statistics.mean([r.get("model_calls", 0) for r in rs]), 2) if rs else None,
            "f_keep_median": round(statistics.median(
                [r["stages"]["cache_tokens"] / (r["stages"]["cache_tokens"] + r["stages"]["prefill_tokens"])
                 for r in rs if r.get("stages", {}).get("cache_tokens") is not None
                 and (r["stages"]["cache_tokens"] + r["stages"]["prefill_tokens"]) > 0]), 3)
            if any(r.get("stages", {}).get("cache_tokens") is not None for r in rs) else None,
            "decode_tokens_p50": pct([r.get("stages", {}).get("decode_tokens", 0) for r in rs], 50),
            "decode_tokens_max": max([r.get("stages", {}).get("decode_tokens", 0) for r in rs] or [0]),
        }
    from collections import Counter
    for c in CATS:
        rs = [r for r in records if r.get("category") == c]
        summ["categories"][c]["routes"] = dict(Counter(str(r.get("route")) for r in rs))

    summ["route_share"] = {k: round(v / max(1, len(records)), 3)
                           for k, v in Counter(str(r.get("route")) for r in records).items()}
    allt = [r["total_ms"] for r in records if r.get("total_ms") is not None]
    summ["all"] = {"n": len(allt), "p50_ms": pct(allt, 50), "p95_ms": pct(allt, 95), "p99_ms": pct(allt, 99)}
    summ["http_check"] = http_rows
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    log("SUMMARY " + json.dumps({c: (summ["categories"][c]["p50_ms"], summ["categories"][c]["p95_ms"])
                                  for c in CATS}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
