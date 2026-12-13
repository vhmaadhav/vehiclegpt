#!/usr/bin/env python3
"""Measure unaided and guarded `fast_call` accuracy + latency on a fixed gold-labelled set.

Samples a deterministic stratified set from `bench/robust_r2/robust_variants.jsonl`
(default: 10 items x 6 slices = 60 questions across seed, paraphrase, indian_english,
hinglish, asr, dm_date) and evaluates TWO passes on the exact same questions:
  1. `unaided`: VGPT_CALL_GUARD=off, VGPT_CALL_CONSTRAINT=free, VGPT_CALL_TOPK=0
     -> measures TRUE raw model tool_exact, slot_exact, call_exact + Wilson 95% CIs + latency.
  2. `guarded`: VGPT_CALL_GUARD=on, VGPT_CALL_CONSTRAINT=hint
     -> measures call_exact alongside exact `model_chosen_rate` vs `guard_override_rate`.

Usage:
  python3 -m bench.eval_fast_call_accuracy \
    --binary /path/to/llama-server --model /path/to/model.gguf \
    --db demo/data/vehicle_demo.sqlite --out results/pi5/fast_call_acc.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import run_manifest  # noqa: E402
from demo import smoke_live, store  # noqa: E402
from demo.llm import LlamaClient  # noqa: E402
from demo.pipeline import Pipeline  # noqa: E402

ROBUST_PATH = ROOT / "bench" / "robust_r2" / "robust_variants.jsonl"
DEFAULT_SLICES = ("seed", "paraphrase", "indian_english", "hinglish", "asr", "dm_date")


def _wilson95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _quantile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    pos = max(0.0, min(1.0, q)) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    return round(s[lo] + (pos - lo) * (s[hi] - s[lo]), 1)


def select_stratified(path: Path = ROBUST_PATH, slices: tuple[str, ...] = DEFAULT_SLICES,
                      per_slice: int = 10) -> list[dict[str, Any]]:
    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with path.open(encoding="utf-8") as fh:
        for ln in fh:
            row = json.loads(ln)
            vt = row.get("vtype")
            if vt in slices:
                by_slice[vt].append(row)
    selected: list[dict[str, Any]] = []
    for vt in slices:
        pool = by_slice[vt]
        # Deterministic even spacing across families within each slice
        if len(pool) <= per_slice:
            selected.extend(pool)
        else:
            step = len(pool) / per_slice
            for i in range(per_slice):
                selected.append(pool[int(i * step)])
    return selected


def load_all_items(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def _slot_match(gold_tool: str, gold_args: dict, pred_tool: str, pred_args: dict) -> tuple[bool, bool, bool, bool]:
    tool_ok = pred_tool == gold_tool
    slot_ok = tool_ok
    if tool_ok:
        for k in ("signal", "event_type"):
            if k in gold_args and pred_args.get(k) != gold_args.get(k):
                slot_ok = False
    date_keys = [k for k in ("start_day", "end_day", "day") if k in gold_args]
    dates_ok = all(pred_args.get(k) == gold_args.get(k) for k in date_keys) if date_keys else True
    call_ok = slot_ok and all(pred_args.get(k) == v for k, v in gold_args.items())
    return tool_ok, slot_ok, dates_ok, call_ok


def run_pass(
    items: list[dict[str, Any]],
    db_path: str,
    llm: LlamaClient,
    *,
    fast_call: bool,
    unaided: bool,
    ref_dt: dt.datetime,
) -> dict[str, Any]:
    old_env = {k: os.environ.get(k) for k in ("VGPT_CALL_GUARD", "VGPT_CALL_CONSTRAINT", "VGPT_CALL_TOPK")}
    if unaided:
        os.environ["VGPT_CALL_GUARD"] = "off"
        os.environ["VGPT_CALL_CONSTRAINT"] = "free"
        os.environ["VGPT_CALL_TOPK"] = "0"
    else:
        os.environ["VGPT_CALL_GUARD"] = "on"
        os.environ["VGPT_CALL_CONSTRAINT"] = "hint"
        os.environ["VGPT_CALL_TOPK"] = "0"

    try:
        pipe = Pipeline(db_path, llm=llm, mode="model", fast_call=fast_call)
        pipe.warm_agent()
        # 2 warmup queries (discarded)
        for w in items[:2]:
            pipe.ask(w["question"], "synthetic", reference_time=ref_dt, session_id="warmup")

        records = []
        latencies: list[float] = []
        by_slice: dict[str, dict[str, int]] = defaultdict(
            lambda: {
                "n": 0, "tool_ok": 0, "slot_ok": 0, "call_ok": 0,
                "refused": 0, "silent_wrong": 0, "date_err": 0, "tool_err": 0, "slot_err": 0,
                "model_chosen": 0, "guard_applied": 0,
            }
        )
        for idx, it in enumerate(items):
            llm.reset_request_timings()
            t0 = time.perf_counter()
            res = pipe.ask(it["question"], "synthetic", reference_time=ref_dt, session_id=f"eval-{idx}")
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            latencies.append(ms)
            mode = str(res.get("mode") or "")
            refused = mode == "refused"
            clarified = mode == "clarify"
            pred_tool = "" if refused else str(res.get("family") or "")
            pred_args = {} if refused else dict(res.get("args") or {})
            gold_tool = str(it["gold_tool"])
            gold_args = dict(it["gold_args"])
            tool_ok, slot_ok, dates_ok, call_ok = _slot_match(gold_tool, gold_args, pred_tool, pred_args)
            g = res.get("guard") or {}
            guard_applied = bool(g.get("applied"))
            model_chosen = (mode == "model") and (not guard_applied)

            reason = str(res.get("model_reason") or (res.get("path") or {}).get("reason") or "")
            date_refused = refused and ("date" in reason.lower() or "window" in reason.lower() or "yyyy-mm-dd" in reason.lower())
            date_err = date_refused or ((not refused) and (not dates_ok))
            tool_err = (not refused) and (not tool_ok)
            slot_err = (not refused) and tool_ok and (not slot_ok)
            silent_wrong = (not refused) and (not clarified) and (not call_ok)

            vt = it.get("vtype") or "all"
            st = by_slice[vt]
            st["n"] += 1
            st["tool_ok"] += int(tool_ok)
            st["slot_ok"] += int(slot_ok)
            st["call_ok"] += int(call_ok)
            st["refused"] += int(refused)
            st["silent_wrong"] += int(silent_wrong)
            st["date_err"] += int(date_err)
            st["tool_err"] += int(tool_err)
            st["slot_err"] += int(slot_err)
            st["model_chosen"] += int(model_chosen)
            st["guard_applied"] += int(guard_applied)
            records.append({
                "id": it["id"], "vtype": vt, "gold_tool": gold_tool, "pred_tool": pred_tool,
                "gold_args": gold_args, "pred_args": pred_args,
                "tool_ok": tool_ok, "slot_ok": slot_ok, "dates_ok": dates_ok, "call_ok": call_ok,
                "refused": refused, "silent_wrong": silent_wrong, "date_err": date_err, "tool_err": tool_err, "slot_err": slot_err,
                "model_chosen": model_chosen, "guard_applied": guard_applied,
                "mode": mode, "reason": reason, "model_raw": res.get("model_raw", ""),
                "ms": ms,
            })

        n = len(records)
        t_ok = sum(r["tool_ok"] for r in records)
        s_ok = sum(r["slot_ok"] for r in records)
        c_ok = sum(r["call_ok"] for r in records)
        ref_n = sum(r["refused"] for r in records)
        sw_n = sum(r["silent_wrong"] for r in records)
        d_err = sum(r["date_err"] for r in records)
        t_err = sum(r["tool_err"] for r in records)
        sl_err = sum(r["slot_err"] for r in records)
        mc = sum(r["model_chosen"] for r in records)
        ga = sum(r["guard_applied"] for r in records)
        u2 = sum(1 for v in latencies if v < 2000.0)
        return {
            "pass_name": "unaided" if unaided else "guarded_hint",
            "fast_call": fast_call,
            "n": n,
            "tool_exact": round(t_ok / n, 4) if n else 0.0,
            "tool_exact_wilson95": _wilson95(t_ok, n),
            "slot_exact": round(s_ok / n, 4) if n else 0.0,
            "slot_exact_wilson95": _wilson95(s_ok, n),
            "call_exact": round(c_ok / n, 4) if n else 0.0,
            "call_exact_wilson95": _wilson95(c_ok, n),
            "refusal_rate": round(ref_n / n, 4) if n else 0.0,
            "silent_wrong_count": sw_n,
            "silent_wrong_rate": round(sw_n / n, 4) if n else 0.0,
            "date_error_rate": round(d_err / n, 4) if n else 0.0,
            "tool_error_rate": round(t_err / n, 4) if n else 0.0,
            "slot_error_rate": round(sl_err / n, 4) if n else 0.0,
            "model_chosen_rate": round(mc / n, 4) if n else 0.0,
            "guard_override_rate": round(ga / n, 4) if n else 0.0,
            "latency_p50_ms": _quantile(latencies, 0.50),
            "latency_p95_ms": _quantile(latencies, 0.95),
            "under_2s_rate": round(u2 / n, 4) if n else 0.0,
            "by_slice": {
                k: {
                    "n": v["n"],
                    "tool_exact": round(v["tool_ok"] / v["n"], 4),
                    "slot_exact": round(v["slot_ok"] / v["n"], 4),
                    "call_exact": round(v["call_ok"] / v["n"], 4),
                    "call_exact_wilson95": _wilson95(v["call_ok"], v["n"]),
                    "refusal_rate": round(v["refused"] / v["n"], 4),
                    "silent_wrong_count": v["silent_wrong"],
                    "silent_wrong_rate": round(v["silent_wrong"] / v["n"], 4),
                    "date_error_rate": round(v["date_err"] / v["n"], 4),
                    "tool_error_rate": round(v["tool_err"] / v["n"], 4),
                    "slot_error_rate": round(v["slot_err"] / v["n"], 4),
                    "model_chosen_rate": round(v["model_chosen"] / v["n"], 4),
                    "guard_override_rate": round(v["guard_applied"] / v["n"], 4),
                }
                for k, v in sorted(by_slice.items())
            },
            "records": records,
        }
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--db", default=store.DEFAULT_DB)
    ap.add_argument("--items", default=None, help="JSONL file to evaluate ALL items (no stratified sampling)")
    ap.add_argument("--per-slice", type=int, default=10, help="Items per slice when --items is absent (10 x 6 = 60)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--load-mode", default="dio")
    ap.add_argument("--flash-attn", default="on")
    ap.add_argument("--port", type=int, default=8093)
    ap.add_argument("--full-prompt", action="store_true", help="Evaluate full 2-turn prompt instead of fast_call")
    ap.add_argument("--unaided-only", action="store_true")
    ap.add_argument("--ambient-c", type=float, default=None)
    ap.add_argument("--cooler", default="none")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    if args.items:
        items_path = Path(args.items)
        items = load_all_items(items_path)
        slices_used = sorted({str(it.get("vtype") or "all") for it in items})
    else:
        items_path = ROBUST_PATH
        items = select_stratified(per_slice=args.per_slice)
        slices_used = list(DEFAULT_SLICES)
    model_path = Path(args.model)
    ref_dt = dt.datetime(2026, 10, 21, 12, 0, tzinfo=dt.timezone.utc)
    with run_manifest.SystemTelemetrySampler(repack=True, threads=args.threads) as sampler:
        proc, llm_base = smoke_live.start_server(
            args.binary, str(model_path), args.port, args.threads, args.ctx,
            load_mode=args.load_mode, flash_attn=args.flash_attn,
        )
        try:
            llm = LlamaClient(llm_base, id_slot=0)
            fast_call = not args.full_prompt
            passes = [run_pass(items, args.db, llm, fast_call=fast_call, unaided=True, ref_dt=ref_dt)]
            if not args.unaided_only:
                passes.append(run_pass(items, args.db, llm, fast_call=fast_call, unaided=False, ref_dt=ref_dt))
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
    tel = sampler.summary()

    report = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_name": model_path.name,
        "model_sha256": _sha256_file(model_path),
        "fast_call": not args.full_prompt,
        "dataset": str(items_path.resolve().relative_to(ROOT)) if items_path.resolve().is_relative_to(ROOT) else str(items_path.resolve()),
        "dataset_sha256": _sha256_file(items_path),
        "slices": slices_used,
        "n_items": len(items),
        "telemetry": tel,
        "passes": passes,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    grammar_path = ROOT / "demo" / "agent" / ("fast_call.py" if not args.full_prompt else "grammar.py")
    manifest_p = out_p.with_name(out_p.stem + ".run-manifest.json")
    run_manifest.write_manifest(
        manifest_p,
        harness_path=Path(__file__),
        binary_path=args.binary,
        model_path=model_path,
        grammar_path=grammar_path,
        dataset_path=items_path,
        ambient_c=args.ambient_c,
        cooler=args.cooler,
        repack=True,
        threads=args.threads,
        telemetry=tel,
        extra={
            "threads": args.threads,
            "ctx": args.ctx,
            "load_mode": args.load_mode,
            "flash_attn": args.flash_attn,
            "fast_call": not args.full_prompt,
            "n_items": len(items),
        },
    )
    for p in passes:
        print(
            f"[{p['pass_name']}] n={p['n']} tool_exact={p['tool_exact']*100:.1f}% "
            f"slot_exact={p['slot_exact']*100:.1f}% call_exact={p['call_exact']*100:.1f}% "
            f"(CI {p['call_exact_wilson95']}) refused={p['refusal_rate']*100:.1f}% "
            f"date_err={p['date_error_rate']*100:.1f}% tool_err={p['tool_error_rate']*100:.1f}% "
            f"model_chosen={p['model_chosen_rate']*100:.1f}% guard_override={p['guard_override_rate']*100:.1f}% "
            f"p50={p['latency_p50_ms']}ms p95={p['latency_p95_ms']}ms <2s={p['under_2s_rate']*100:.1f}%"
        )
        for sl, s in p["by_slice"].items():
            print(
                f"   {sl:15s}: tool={s['tool_exact']*100:5.1f}% call={s['call_exact']*100:5.1f}% "
                f"ref={s['refusal_rate']*100:4.1f}% d_err={s['date_error_rate']*100:4.1f}% "
                f"t_err={s['tool_error_rate']*100:4.1f}% mc={s['model_chosen_rate']*100:5.1f}% "
                f"go={s['guard_override_rate']*100:4.1f}% (n={s['n']})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
