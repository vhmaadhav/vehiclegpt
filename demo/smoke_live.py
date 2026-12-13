"""Live smoke test: real llama-server, 10 benchmark questions (two per family), gold scoring.

Starts one llama-server (CPU, -t 2), waits for /health, runs the pipeline on each question,
stops the server. Scores tool, arguments and the answer value against the bench gold results.

Usage:
  python3 -m demo.smoke_live --binary /path/to/llama-server \
      --model /path/to/MiniCPM5-1B-Q8_0.gguf --out /path/to/result.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

from . import catalogue as cat  # noqa: F401  (imports the bench path)
from .llm import LlamaClient
from .pipeline import Pipeline
from .store import DEFAULT_DB

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUERIES = os.path.join(ROOT, "data", "queries.jsonl")
FAMILIES = ("signal_daily_mean", "largest_daily_drop", "find_events", "signal_before_event", "compare_modes")


def pick_questions(per_family: int = 2):
    picked = {f: [] for f in FAMILIES}
    with open(QUERIES, encoding="utf-8") as fh:
        for line in fh:
            q = json.loads(line)
            fam = q["family"]
            if fam in picked and len(picked[fam]) < per_family:
                picked[fam].append(q)
    return [q for f in FAMILIES for q in picked[f]]


def start_server(binary, model, port, threads, ctx, *, load_mode: str | None = None,
                 batch_size: int | None = None, flash_attn: str | None = None,
                 slot_save_path: str | None = None, extra_args: list[str] | None = None):
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(os.path.realpath(binary)))
    log = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "llama-server.log"), "w")
    cmd = [binary, "-m", model, "--host", "127.0.0.1", "--port", str(port), "-c", str(ctx),
           "-ngl", "0", "-t", str(threads), "--jinja", "-np", "1"]
    if load_mode:
        cmd.extend(["-lm", load_mode])
    if flash_attn:
        cmd.extend(["-fa", flash_attn])
    if slot_save_path:
        os.makedirs(slot_save_path, exist_ok=True)
        cmd.extend(["--slot-save-path", slot_save_path])
    if batch_size is not None:
        cmd.extend(["-b", str(batch_size), "-ub", str(batch_size)])
    if extra_args:
        cmd.extend(list(extra_args))
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 300
    while time.time() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"llama-server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(base + "/health", timeout=2) as resp:
                if resp.status == 200:
                    if load_mode in ("none", "dio") and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                        try:
                            fd = os.open(model, os.O_RDONLY)
                            try:
                                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                            finally:
                                os.close(fd)
                        except OSError:
                            pass
                    return proc, base
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(1)
    proc.kill()
    raise SystemExit("llama-server did not become healthy in 300 s")


def canon(x):
    return json.loads(json.dumps(x, sort_keys=True))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    questions = pick_questions()
    proc, base = start_server(args.binary, args.model, args.port, args.threads, args.ctx)
    rows = []
    try:
        # bos_text stays None: the template's leading BOS is sent as-is, as in bench/run_eval.py.
        # Stripping it dropped this smoke set from 10/10 to 3/10 in development.
        client = LlamaClient(base, timeout=120)
        pipe = Pipeline(args.db, llm=client, model_name=os.path.basename(args.model))
        for q in questions:
            res = pipe.ask(q["question"], "synthetic")
            env = res["envelope"]
            gold = q["gold"]
            tool_ok = res["family"] == gold["tool"]
            args_ok = canon(res["args"]) == canon(gold["arguments"])
            value_ok = env["status"] == "ok" and canon(env["value"]) == canon(q["gold_result"])
            rows.append({
                "id": q["id"], "family_gold": gold["tool"], "family_pred": res["family"],
                "path": res["path"]["kind"], "fallback": res["path"].get("fallback"),
                "status": res["status"], "tool_ok": tool_ok, "args_ok": args_ok,
                "answer_ok": tool_ok and args_ok and value_ok,
                "model_ms": res["timings"]["model_ms"], "query_ms": res["timings"]["query_ms"],
                "question": q["question"], "spoken": res["spoken"],
            })
            print(json.dumps({k: rows[-1][k] for k in ("id", "answer_ok", "tool_ok", "args_ok",
                                                       "path", "model_ms", "query_ms")}), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()

    n = len(rows)
    ok = sum(r["answer_ok"] for r in rows)
    model_ms = sorted(r["model_ms"] for r in rows if r["path"] == "model")
    summary = {
        "n": n, "answer_correct": ok, "answer_correct_pct": round(100.0 * ok / n, 1),
        "tool_correct": sum(r["tool_ok"] for r in rows),
        "args_correct": sum(r["args_ok"] for r in rows),
        "model_path": sum(r["path"] == "model" for r in rows),
        "model_ms_median": round(statistics.median(model_ms), 1) if model_ms else None,
        "model_ms_max": round(max(model_ms), 1) if model_ms else None,
        "query_ms_median": round(statistics.median(r["query_ms"] for r in rows), 2),
        "rows": rows,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
