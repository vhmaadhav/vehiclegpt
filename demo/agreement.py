"""Run the demo pipeline on every bench question with a real llama-server and compare its model
answers with a reference run (default: the Pi 5 arm F run, results/pi5/day1d).

Agreement means the demo's model path produced the same tool and arguments as the reference
record for that question id. Accuracy is scored as in demo/smoke_live.py (tool, arguments and the
returned value all match the bench gold).

Usage:
  python3 -m demo.agreement --binary /path/to/llama-server \
      --model /path/to/MiniCPM5-1B-Q8_0.gguf --out /path/to/agreement.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys

from . import smoke_live
from .llm import LlamaClient
from .pipeline import Pipeline
from .store import DEFAULT_DB

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUERIES = os.path.join(ROOT, "data", "queries.jsonl")
REFERENCE = os.path.join(ROOT, "results", "pi5", "day1d", "raw", "run1", "MiniCPM5-1B-Q8_0.jsonl")


def load_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def canon(x):
    return json.loads(json.dumps(x, sort_keys=True))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--queries", default=QUERIES)
    ap.add_argument("--reference", default=REFERENCE)
    ap.add_argument("--port", type=int, default=8082)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--trained-router", action="store_true",
                    help="Enable TrainedRouter instead of bench keyword router")
    ap.add_argument("--arm-g", action="store_true",
                    help="Enable VSS SignalRetriever + Arm G candidate-narrowed scaffold")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    queries = load_jsonl(args.queries)
    ref = {r["id"]: r for r in load_jsonl(args.reference) if r.get("arm") == "F" and "id" in r}
    proc, base = smoke_live.start_server(args.binary, args.model, args.port, args.threads, args.ctx)
    rows = []
    try:
        client = LlamaClient(base, timeout=120)  # bos_text stays None, as in arm F
        pipe = Pipeline(args.db, llm=client, model_name=os.path.basename(args.model),
                        use_trained_router=args.trained_router, use_vss_retriever=args.arm_g)
        for q in queries:
            res = pipe.ask(q["question"], "synthetic")
            gold, env = q["gold"], res["envelope"]
            # An answer counts for agreement when the model chose the arguments, or when the keyword
            # rule chose the event type and nothing else needed the model (find_events, no fallback).
            demo_model = res["path"]["kind"] == "model" or (
                res["path"].get("event_type_source") == "rule" and "fallback" not in res["path"])
            demo_pred = {"tool": res["family"], "arguments": res["args"]} if demo_model else None
            ref_pred = ref[q["id"]]["pred"]
            agree = demo_pred is not None and canon(demo_pred) == canon(ref_pred)
            answer_ok = (res["family"] == gold["tool"] and canon(res["args"]) == canon(gold["arguments"])
                         and env["status"] == "ok" and canon(env["value"]) == canon(q["gold_result"]))
            rows.append({"id": q["id"], "path": res["path"]["kind"],
                         "fallback": res["path"].get("fallback"), "agree": agree,
                         "event_type_source": res["path"].get("event_type_source"),
                         "answer_ok": answer_ok, "ref_answer_ok": bool(ref[q["id"]]["answer_ok"]),
                         "demo_pred": demo_pred, "ref_pred": ref_pred,
                         "model_ms": res["timings"]["model_ms"],
                         "total_ms": res["timings"]["total_ms"]})
            print(json.dumps({"id": q["id"], "agree": agree, "answer_ok": answer_ok,
                              "path": res["path"]["kind"]}), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()

    model_ms = sorted(r["model_ms"] for r in rows if r["path"] == "model")
    total_ms = sorted(r["total_ms"] for r in rows)
    summary = {
        "n": len(rows),
        "trained_router": args.trained_router,
        "arm_g": args.arm_g,
        "agree": sum(r["agree"] for r in rows),
        "demo_answer_correct": sum(r["answer_ok"] for r in rows),
        "reference_answer_correct": sum(r["ref_answer_ok"] for r in rows),
        "model_path": sum(r["path"] == "model" for r in rows),
        "event_rule_fired": sum(r["event_type_source"] == "rule" for r in rows),
        "find_events_no_model_call": sum(r["event_type_source"] == "rule" and r["path"] == "rules"
                                         and r["fallback"] is None for r in rows),
        "answer_correct_ids_worse_than_reference": [r["id"] for r in rows
                                                    if r["ref_answer_ok"] and not r["answer_ok"]],
        "answer_correct_ids_better_than_reference": [r["id"] for r in rows
                                                     if r["answer_ok"] and not r["ref_answer_ok"]],
        "model_ms_median": round(statistics.median(model_ms), 1) if model_ms else None,
        "model_ms_p95": round(model_ms[min(len(model_ms) - 1, int(0.95 * len(model_ms)))], 1) if model_ms else None,
        "total_ms_median": round(statistics.median(total_ms), 1) if total_ms else None,
        "disagreements": [r for r in rows if not r["agree"]],
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "disagreements"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
