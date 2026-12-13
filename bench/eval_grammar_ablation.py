#!/usr/bin/env python3
"""Stage 2c: Grammar ON vs OFF ablation on the exact same dev inputs.

Runs llama-server on Pi 5 with the exact same `fast_call` prompts twice:
  - grammar_on:  GBNF grammar from `demo.agent.fast_call.build_fast_gbnf()`
  - grammar_off: empty grammar `""` (unconstrained greedy decode, same max_tokens=18)

Counts invalid outputs (fail `parse_fast_call`), truncated outputs (hit max_tokens without
EOS / incomplete slot), tool_exact, slot_exact, and p50/p95 latency, and writes a sibling
`.run-manifest.json`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import run_manifest  # noqa: E402
from demo import smoke_live  # noqa: E402
from demo.agent import backend as backend_mod  # noqa: E402
from demo.agent import fast_call as fc  # noqa: E402
from demo.llm import LlamaClient  # noqa: E402


def _quantile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    pos = max(0.0, min(1.0, q)) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    return round(s[lo] + (pos - lo) * (s[hi] - s[lo]), 1)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_ablation(
    items: list[dict[str, Any]],
    model: backend_mod.LlamaAgentModel,
    *,
    use_grammar: bool,
) -> dict[str, Any]:
    grammar = fc.build_fast_gbnf() if use_grammar else ""
    model.warm(fast_call=True)
    latencies: list[float] = []
    n_invalid = 0
    n_truncated = 0
    n_tool_ok = 0
    n_slot_ok = 0
    records = []

    for it in items:
        msgs = it["messages"]
        gold = it["target"].strip()
        gold_parts = gold.split()
        gold_tool = gold_parts[0]
        model.client.reset_request_timings()
        t0 = time.perf_counter()
        raw = model.call(msgs, grammar, fc.FAST_CALL_MAX_TOKENS)
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        latencies.append(ms)
        tim = model.client.request_timings_summary()
        pred_n = int(tim.get("predicted_n") or 0)
        first_line = (raw or "").strip().splitlines()[0].strip() if (raw or "").strip() else ""

        valid = False
        tool_ok = False
        slot_ok = False
        err = ""
        try:
            t_pred, _args, _canon = fc.parse_fast_call(first_line, ["2026-10-01", "2026-10-05"], "")
            valid = True
            tool_ok = t_pred == gold_tool
            slot_ok = first_line == gold
        except Exception as exc:  # noqa: BLE001
            err = str(exc)

        truncated = (pred_n >= fc.FAST_CALL_MAX_TOKENS) and (not slot_ok)
        if not valid:
            n_invalid += 1
        if truncated:
            n_truncated += 1
        if tool_ok:
            n_tool_ok += 1
        if slot_ok:
            n_slot_ok += 1
        records.append({
            "id": it["id"], "gold": gold, "pred": first_line, "valid": valid,
            "truncated": truncated, "tool_ok": tool_ok, "slot_ok": slot_ok,
            "predicted_n": pred_n, "ms": ms, "err": err,
        })

    n = len(records)
    return {
        "grammar": "on" if use_grammar else "off",
        "n": n,
        "invalid_count": n_invalid,
        "invalid_rate": round(n_invalid / n, 4) if n else 0.0,
        "truncated_count": n_truncated,
        "truncated_rate": round(n_truncated / n, 4) if n else 0.0,
        "tool_exact": round(n_tool_ok / n, 4) if n else 0.0,
        "slot_exact": round(n_slot_ok / n, 4) if n else 0.0,
        "latency_p50_ms": _quantile(latencies, 0.50),
        "latency_p95_ms": _quantile(latencies, 0.95),
        "records": records,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dev-jsonl", required=True, help="dev_fast_eval.jsonl")
    ap.add_argument("--limit", type=int, default=60, help="Number of evenly-spaced dev items (0 = all)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--load-mode", default="dio")
    ap.add_argument("--flash-attn", default="on")
    ap.add_argument("--port", type=int, default=8094)
    ap.add_argument("--ambient-c", type=float, default=None)
    ap.add_argument("--cooler", default="none")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    dev_path = Path(args.dev_jsonl)
    all_rows = [json.loads(ln) for ln in dev_path.open(encoding="utf-8") if ln.strip()]
    if args.limit and 0 < args.limit < len(all_rows):
        step = len(all_rows) / args.limit
        items = [all_rows[int(i * step)] for i in range(args.limit)]
    else:
        items = all_rows

    model_path = Path(args.model)
    proc, llm_base = smoke_live.start_server(
        args.binary, str(model_path), args.port, args.threads, args.ctx,
        load_mode=args.load_mode, flash_attn=args.flash_attn,
    )
    try:
        cli = LlamaClient(llm_base, id_slot=0)
        am = backend_mod.LlamaAgentModel(cli)
        res_on = run_ablation(items, am, use_grammar=True)
        res_off = run_ablation(items, am, use_grammar=False)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()

    rep = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_name": model_path.name,
        "model_sha256": _sha256_file(model_path),
        "dev_jsonl": str(dev_path),
        "dev_sha256": _sha256_file(dev_path),
        "n_items": len(items),
        "grammar_on": res_on,
        "grammar_off": res_off,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    run_manifest.write_manifest(
        out_p.with_name(out_p.stem + ".run-manifest.json"),
        harness_path=Path(__file__),
        binary_path=args.binary,
        model_path=model_path,
        grammar_text=fc.build_fast_gbnf(),
        dataset_path=dev_path,
        ambient_c=args.ambient_c,
        cooler=args.cooler,
        extra={"threads": args.threads, "ctx": args.ctx, "load_mode": args.load_mode, "flash_attn": args.flash_attn},
    )
    for tag, r in (("grammar_on", res_on), ("grammar_off", res_off)):
        print(
            f"[{tag:11s}] n={r['n']} invalid={r['invalid_count']} ({r['invalid_rate']*100:.1f}%) "
            f"truncated={r['truncated_count']} ({r['truncated_rate']*100:.1f}%) "
            f"tool_exact={r['tool_exact']*100:.1f}% slot_exact={r['slot_exact']*100:.1f}% "
            f"p50={r['latency_p50_ms']}ms p95={r['latency_p95_ms']}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
