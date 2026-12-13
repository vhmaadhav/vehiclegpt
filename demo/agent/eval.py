"""Eval for the model-first path (LLM_CONTRACT.md s.4 and the #30 acceptance list).

For each question, runs the model path (llama-server, grammar CALL, FACTS, verified ANSWER) and the
rules router (no model) on the same store, then reports:
  - CALL accuracy: the tool and every gold argument match (model CALL vs gold, and rules vs gold);
  - verifier pass rate: verified model answers / (verified + verifier failures);
  - latency: card, CALL, TTFT, full answer, p50 and p95 per family.

Usage:
  python3 -m demo.agent.eval --set data/queries.jsonl --url http://127.0.0.1:8801 --out results/agent_r2/x.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "bench")]

from demo import llm as llmlib  # noqa: E402
from demo import pipeline as pl  # noqa: E402
from demo import store  # noqa: E402


def load_set(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            gold = r.get("gold") or {}
            tool = gold.get("tool") or r.get("gold_tool") or r.get("expected_tool")
            args = gold.get("arguments") or gold.get("args") or r.get("gold_args") or r.get("expected_args") or {}
            rows.append({"id": r["id"], "family": r.get("family", tool), "question": r["question"],
                         "gold_tool": tool, "gold_args": args, "vehicle": r.get("vehicle", "synthetic")})
    return rows


def args_match(got_tool, got_args: dict, gold_tool: str, gold_args: dict) -> bool:
    if got_tool != gold_tool:
        return False
    return all(got_args.get(k) == v for k, v in gold_args.items())


def parse_ok(call_text: str, row: dict) -> bool:
    """True when a CALL text (canonical or raw) names the gold tool with every gold argument."""
    text = (call_text or "").strip()
    if not text.startswith("CALL "):
        return False
    try:
        obj = json.loads(text[5:])
    except ValueError:
        return False
    return args_match(obj.get("tool"), obj.get("args") or {}, row["gold_tool"], row["gold_args"])


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    k = max(0, min(len(values) - 1, int(round(q * (len(values) - 1)))))
    return round(values[k], 1)


def run(args) -> dict:
    rows = load_set(args.set)
    if args.limit:
        rows = rows[: args.limit]
    db = args.db or store.DEFAULT_DB
    client = llmlib.LlamaClient(args.url, timeout=120) if args.url else None
    model_pl = pl.Pipeline(db, llm=client, model_name="MiniCPM5-1B-Q8_0")
    rules_pl = pl.Pipeline(db, llm=None, model_name="MiniCPM5-1B-Q8_0")
    out_rows = []
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for i, r in enumerate(rows):
            model_pl._agent_loop = None  # each eval question is its own session (no inherited window)
            t = time.perf_counter()
            m = model_pl.ask(r["question"], r["vehicle"])
            m_ms = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            ru = rules_pl.ask(r["question"], r["vehicle"])
            r_ms = (time.perf_counter() - t) * 1000
            row = {
                "id": r["id"], "family": r["family"], "question": r["question"],
                "gold_tool": r["gold_tool"], "gold_args": r["gold_args"],
                "model_call": m.get("model_call", ""),
                "model_raw": m.get("model_raw", ""),
                "model_call_ok": parse_ok(m.get("model_raw", ""), r),
                "effective_call_ok": parse_ok(m.get("model_call", ""), r),
                "guard": m.get("guard") or {},
                "call_candidates": m.get("call_candidates"),
                "candidate_ok": m.get("call_candidates") is None or r["gold_tool"] in m.get("call_candidates"),
                "model_path": m["path"].get("kind"), "model_mode": m.get("mode"),
                "model_reason": m.get("model_reason", ""),
                "answer": m.get("answer", ""),
                "rules_tool": ru.get("family"), "rules_args": ru.get("args", {}),
                "rules_ok": args_match(ru.get("family"), ru.get("args", {}), r["gold_tool"], r["gold_args"]),
                "timings": m.get("model_timings", {}), "ms_total": round(m_ms, 1), "ms_rules": round(r_ms, 1),
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            out_rows.append(row)
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(rows)}", file=sys.stderr, flush=True)
    return summarise(out_rows)


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    with_call = [r for r in rows if r["model_call"]]
    verified = [r for r in rows if r["model_mode"] == "model"]
    vfail = [r for r in rows if r["model_reason"].startswith("verifier")]
    refused = [r for r in rows if r["model_mode"] == "refused"]
    fam = {}
    for r in rows:
        t = r["timings"]          # every question that ran the model (verified or not) has latency
        if not t or t.get("call_ms") is None:
            continue
        d = fam.setdefault(r["family"], {"card": [], "call": [], "ttft": [], "answer": [], "total": []})
        for key, src in (("card", "card_ms"), ("call", "call_ms"), ("ttft", "ttft_ms"),
                         ("answer", "answer_ms"), ("total", "total_ms")):
            if t.get(src) is not None:
                d[key].append(float(t[src]))
    latency = {f: {k: {"p50": pct(v, 0.5), "p95": pct(v, 0.95)} for k, v in d.items()} for f, d in fam.items()}
    allv = {k: [] for k in ("card", "call", "ttft", "answer", "total")}
    for d in fam.values():
        for k in allv:
            allv[k].extend(d[k])
    return {
        "n": n,
        # raw: the model's own CALL, whatever the guard did. effective: the CALL the answer was built on.
        "call_acc_raw": round(100 * sum(r["model_call_ok"] for r in rows) / n, 1) if n else None,
        "call_acc_effective": round(100 * sum(r["effective_call_ok"] for r in rows) / n, 1) if n else None,
        "guard_applied": sum(1 for r in rows if (r.get("guard") or {}).get("applied")),
        # CALL candidate narrowing (VGPT_CALL_TOPK): narrowed = the grammar allowed a candidate set.
        "narrowed": sum(1 for r in rows if r.get("call_candidates") is not None),
        "candidate_recall": round(100 * sum(r["candidate_ok"] for r in rows) / n, 1) if n else None,
        "rules_acc": round(100 * sum(r["rules_ok"] for r in rows) / n, 1) if n else None,
        "call_valid": len(with_call),
        "model_path": len(verified),
        "refused": len(refused),
        "verifier_fail": len(vfail),
        "verifier_pass_rate": round(100 * (len(verified)) / (len(verified) + len(vfail)), 1)
        if (verified or vfail) else None,
        "latency_all": {k: {"p50": pct(v, 0.5), "p95": pct(v, 0.95)} for k, v in allv.items()},
        "latency_by_family": latency,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--url", default=None)
    ap.add_argument("--db", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    summary = run(args)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    with open(args.out.replace(".jsonl", "_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
