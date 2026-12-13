#!/usr/bin/env python3
"""Run bench/robust_r2 variants through the real demo pipeline in-process and score them.

Modes:
  --mode llm    llama-server (CPU, MiniCPM5-1B Q8_0) started from the local teliport-s4 build
  --mode rules  no model; the pipeline's rules path only

Pipeline config matches demo/server.py defaults: trained intent router + VSS retriever.
Scoring uses the bench/Gold checks: route (tool), slots (arguments, canonical JSON) and answer
(status ok and value equal to the gold result; unit variants compare the converted gold value
within 0.05). Turn-2 multi-turn rows are scored on route and slots only (no value gold).

Guard: reads `sensors` Tctl before starting and every 50 questions; stops at >= 85 C.

Usage:
  python3 bench/robust_r2/run_robust.py --mode rules
  python3 bench/robust_r2/run_robust.py --mode llm --threads 4
Writes: results/robust_r2/<mode>_results.jsonl, <mode>_summary.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from demo import pipeline as pl  # noqa: E402
from demo import llm as llmlib  # noqa: E402
from demo import store  # noqa: E402

VARIANTS = os.path.join(ROOT, "bench", "robust_r2", "robust_variants.jsonl")
OUT_DIR = os.path.join(ROOT, "results", "robust_r2")
BINARY = "/home/maadhav/Documents/Development/teliport-s4/round2/llamacpp-laptop/src/build/bin/llama-server"
MODEL = "/home/maadhav/Documents/Development/teliport-s4/round2/models/MiniCPM5-1B-Q8_0.gguf"
ABSTAIN_STATUS = ("unsupported", "ambiguous")
VTYPE_ORDER = ("seed", "paraphrase", "indian_english", "hinglish", "asr", "dm_date", "units", "time12",
               "multi_turn_t2")


def read_tctl():
    try:
        out = subprocess.run(["sensors"], capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"Tctl:\s*\+?(-?[\d.]+)", out)
    return float(m.group(1)) if m else None


def canon(x):
    return json.loads(json.dumps(x, sort_keys=True))


def values_close(got, want, tol):
    if tol is None:
        return canon(got) == canon(want)

    def close(a, b):
        if isinstance(b, bool) or b is None:
            return a == b
        if isinstance(b, (int, float)):
            return isinstance(a, (int, float)) and not isinstance(a, bool) and abs(a - b) <= tol
        if isinstance(b, list):
            return isinstance(a, list) and len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
        if isinstance(b, dict):
            return isinstance(a, dict) and set(a) == set(b) and all(close(a[k], b[k]) for k in b)
        return a == b

    return close(got, want)


def start_server(port: int, threads: int, ctx: int, log_path: str):
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(os.path.realpath(BINARY)))
    log = open(log_path, "w", encoding="utf-8")
    cmd = [BINARY, "-m", MODEL, "--host", "127.0.0.1", "--port", str(port), "-c", str(ctx),
           "-ngl", "0", "-t", str(threads), "--jinja", "-np", "1"]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 300
    while time.time() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"llama-server exited early, code {proc.returncode}; see {log_path}")
        try:
            with urllib.request.urlopen(base + "/health", timeout=2) as resp:
                if resp.status == 200:
                    return proc, base
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(1)
    proc.kill()
    raise SystemExit("llama-server not healthy after 300 s")


def file_hash(rel: str) -> str:
    with open(os.path.join(ROOT, rel), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:12]


def score(v: dict, res: dict) -> dict:
    status = res["status"]
    env = res["envelope"]
    abstain = res["path"].get("kind") == "none" or status in ABSTAIN_STATUS
    tool_ok = res["family"] == v["gold_tool"]
    args_ok = canon(res.get("args") or {}) == canon(v["gold_args"])
    if v["gold_value"] is None:
        value_ok = None
        answer_ok = tool_ok and args_ok
    else:
        value_ok = status == "ok" and values_close(env.get("value"), v["gold_value"], v["value_tol"])
        answer_ok = tool_ok and args_ok and value_ok
    if answer_ok:
        stage = "ok"
    elif abstain:
        stage = "abstain"
    elif not tool_ok:
        stage = "route"
    elif not args_ok:
        stage = "slots"
    else:
        stage = "value"
    return {"tool_ok": tool_ok, "args_ok": args_ok, "value_ok": value_ok, "answer_ok": answer_ok,
            "abstain": abstain, "stage": stage}


def run(mode: str, threads: int, port: int, limit: int | None, db: str):
    os.makedirs(OUT_DIR, exist_ok=True)
    variants = [json.loads(line) for line in open(VARIANTS, encoding="utf-8") if line.strip()]
    if limit:
        variants = variants[:limit]
    hashes_start = {f: file_hash(f) for f in ("demo/pipeline.py", "demo/intent_router.py", "demo/llm.py")}
    proc = None
    client = None
    if mode == "llm":
        t = read_tctl()
        print(f"Tctl before start: {t}", flush=True)
        if t is not None and t >= 85:
            raise SystemExit("Tctl >= 85 C: not starting heavy local work")
        proc, base = start_server(port, threads, 2048, os.path.join(OUT_DIR, "llama-server.log"))
        client = llmlib.LlamaClient(base, timeout=120)
    try:
        pipe = pl.Pipeline(db, llm=client, model_name="MiniCPM5-1B-Q8_0",
                           use_trained_router=True, use_vss_retriever=True)
        rows = []
        t_run = time.time()
        for i, v in enumerate(variants):
            if i and i % 50 == 0 and mode == "llm":
                t = read_tctl()
                if t is not None and t >= 85:
                    print(f"STOP: Tctl {t} C at question {i}", flush=True)
                    break
            t0 = time.perf_counter()
            try:
                res = pipe.ask(v["question"], "synthetic")
            except Exception as exc:  # record, never hide: an exception is a failed answer
                rows.append({**v, "error": repr(exc), "answer_ok": False, "stage": "error"})
                continue
            s = score(v, res)
            rows.append({
                "id": v["id"], "seed_id": v["seed_id"], "family": v["family"], "vtype": v["vtype"],
                "turn": v["turn"], "dialogue_id": v.get("dialogue_id"), "question": v["question"],
                "gold_tool": v["gold_tool"], "gold_args": v["gold_args"], "got_tool": res["family"],
                "got_args": res.get("args"), "status": res["status"], "path": res["path"],
                "spoken": res["spoken"][:240], "model_ms": res["timings"]["model_ms"],
                "total_ms": round((time.perf_counter() - t0) * 1000, 1), **s,
            })
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(variants)} done, {time.time() - t_run:.0f}s", flush=True)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
    hashes_end = {f: file_hash(f) for f in hashes_start}
    write_outputs(mode, rows, hashes_start, hashes_end, threads if mode == "llm" else None)


def route_kind(r: dict) -> str:
    kind = r["path"].get("kind")
    if kind == "model":
        return "model"
    if kind == "rules":
        return "rules"
    return "none"


def pct(a, b):
    return round(100.0 * a / b, 1) if b else None


def write_outputs(mode, rows, h0, h1, threads):
    res_path = os.path.join(OUT_DIR, f"{mode}_results.jsonl")
    with open(res_path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    by = collections.defaultdict(list)
    for r in rows:
        by[r["vtype"]].append(r)
    table = {}
    for vt in VTYPE_ORDER:
        rs = by.get(vt, [])
        if not rs:
            continue
        n = len(rs)
        table[vt] = {
            "n": n,
            "route_acc": pct(sum(r["tool_ok"] for r in rs), n),
            "slot_acc": pct(sum(r["args_ok"] for r in rs), n),
            "answer_acc": pct(sum(bool(r["answer_ok"]) for r in rs), n),
            "abstain": pct(sum(r["abstain"] for r in rs), n),
            "wrong_silent": pct(sum((not r["abstain"]) and not r["answer_ok"] for r in rs), n),
            "route_model": pct(sum(route_kind(r) == "model" for r in rs), n),
            "route_rules": pct(sum(route_kind(r) == "rules" for r in rs), n),
            "route_none": pct(sum(route_kind(r) == "none" for r in rs), n),
        }
    fam_seed = {}
    for fam in sorted({r["family"] for r in by.get("seed", [])}):
        rs = [r for r in by["seed"] if r["family"] == fam]
        fam_seed[fam] = pct(sum(bool(r["answer_ok"]) for r in rs), len(rs))
    fails = collections.Counter()
    examples = {}
    for r in rows:
        if r["answer_ok"] or r["vtype"] == "seed":
            continue
        key = (r["vtype"], r["stage"], r["family"], route_kind(r))
        fails[key] += 1
        examples.setdefault(key, {"question": r["question"], "gold_tool": r["gold_tool"],
                                  "gold_args": r["gold_args"], "got_tool": r["got_tool"],
                                  "got_args": r["got_args"], "status": r["status"],
                                  "path": r["path"], "spoken": r["spoken"][:160]})
    top = [{"count": c, "vtype": k[0], "stage": k[1], "family": k[2], "route": k[3], "example": examples[k]}
           for k, c in fails.most_common(25)]
    model_ms = sorted(r["model_ms"] for r in rows if route_kind(r) == "model")
    summary = {
        "mode": mode, "threads": threads, "n": len(rows),
        "pipeline": {"use_trained_router": True, "use_vss_retriever": True},
        "code_sha256_start": h0, "code_sha256_end": h1, "code_changed_during_run": h0 != h1,
        "table": table, "seed_answer_acc_by_family": fam_seed,
        "model_ms_median": round(statistics.median(model_ms), 1) if model_ms else None,
        "model_ms_max": round(max(model_ms), 1) if model_ms else None,
        "top_failure_patterns": top,
    }
    with open(os.path.join(OUT_DIR, f"{mode}_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(f"\n== {mode} ==  n={len(rows)}")
    print(f"{'variant':<15}{'n':>5}{'route%':>8}{'slot%':>8}{'answer%':>9}{'abstain%':>10}"
          f"{'silentWrong%':>14}{'model%':>8}{'rules%':>8}")
    for vt, t in table.items():
        print(f"{vt:<15}{t['n']:>5}{t['route_acc']:>8}{t['slot_acc']:>8}{t['answer_acc']:>9}"
              f"{t['abstain']:>10}{t['wrong_silent']:>14}{t['route_model']:>8}{t['route_rules']:>8}")
    print("seed answer acc by family:", fam_seed)
    print("model ms median/max:", summary["model_ms_median"], summary["model_ms_max"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("llm", "rules"), required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--port", type=int, default=8093)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--db", default=store.DEFAULT_DB)
    args = ap.parse_args(argv)
    run(args.mode, args.threads, args.port, args.limit, args.db)


if __name__ == "__main__":
    main()
