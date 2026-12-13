#!/usr/bin/env python3
"""Step 2: Validate Qwen3-0.6B v3 A55-Tier Candidate on Pi 5 with Adopted Task 1 Flags.

Closes PR #37 caveats for `qwen3_06b_v3-Q4_0.gguf` inside `MemoryMax=2G / MemorySwapMax=0 / AllowedCPUs=2-3`:
  1. Thinking-disabled proof (n=20): both GBNF-constrained fast_call AND unconstrained (grammar="")
     using `enable_thinking=False` / `reasoning_effort="none"`, asserting 0/20 `<think>` tokens.
  2. Full 537-item gate (dev_v2 n=300 + aug_dev_v2 n=177 [raw & corrected gold] + robust n=60):
     checks `q8_0` KV + C++ stop-strings vs fp16 KV full decode byte-identity on dev_v2 (falls back
     to fp16 KV automatically if any mismatch) and records full 537-item call_exact + Wilson CIs.
  3. Latency ABBA (n=120 shuffled dev_v2, seed=42 — identical sample to MiniCPM-v2's
     `latency_ab_optimization_capped.json`): old `-c 2048` flags (A) vs adopted Task 1 flags +
     C++ early-stop + template cache (B), logging p50/p95/p99/max, % < 2 s, clock, and thermals.
"""
from __future__ import annotations

import argparse
import datetime as dt
import http.client
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import eval_fast_call_accuracy as ev  # noqa: E402
from bench import eval_q8kv_extended_gate_pi5 as gate_mod  # noqa: E402
from bench import run_manifest  # noqa: E402
from demo.agent import backend as agent_backend  # noqa: E402
from demo.agent import fast_call as fast_mod  # noqa: E402
from demo.agent import normalise as norm_mod  # noqa: E402
from demo.llm import LlamaClient  # noqa: E402


def _q(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = max(0.0, min(1.0, p)) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    return round(s[lo] + (pos - lo) * (s[hi] - s[lo]), 2)


def _board_snap() -> dict[str, Any]:
    return {
        "clock_mhz": run_manifest._read_arm_clock_mhz(),
        "temp_c": run_manifest._read_soc_temp_c(),
        "throttled": run_manifest._read_throttled(),
    }


def _start_server(binary: str, model: str, port: int, threads: int, flags: list[str]) -> subprocess.Popen:
    cmd = [
        binary, "-m", model,
        "--host", "127.0.0.1", "--port", str(port),
        "-ngl", "0", "-t", str(threads), "--jinja", "-np", "1",
    ] + flags
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(240):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited rc={proc.returncode} flags={flags}")
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=1.0)
            c.request("GET", "/health")
            r = c.getresponse()
            r.read()
            c.close()
            if r.status == 200:
                return proc
        except Exception:
            pass
        time.sleep(0.2)
    proc.terminate()
    raise RuntimeError(f"llama-server health timeout flags={flags}")


def _stop_server(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
            proc.wait(timeout=5)


def check_thinking_disabled_outputs(raw_outputs: list[str]) -> dict[str, Any]:
    """Check whether any raw output contains Qwen3 `<think>` tags."""
    hits = [i for i, txt in enumerate(raw_outputs) if "<think" in (txt or "").lower()]
    return {
        "n": len(raw_outputs),
        "think_tag_hits_n": len(hits),
        "thinking_disabled_verified": len(hits) == 0,
        "hit_indices": hits[:10],
    }


def _run_thinking_probe(
    cli: LlamaClient,
    be: agent_backend.LlamaAgentModel,
    items: list[dict[str, Any]],
    ref_day: dt.date,
) -> dict[str, Any]:
    grammar = fast_mod.build_fast_gbnf(None)
    constrained_raw: list[str] = []
    unconstrained_raw: list[str] = []
    for it in items:
        nq = norm_mod.normalise(it["question"], reference=ref_day)
        msgs = fast_mod.build_fast_messages(nq.text)
        pr = cli.apply_template(msgs)
        raw_c, _ = cli.complete(pr, grammar, fast_mod.FAST_CALL_MAX_TOKENS)
        raw_u, _ = cli.complete(pr, "", 32)
        constrained_raw.append(raw_c)
        unconstrained_raw.append(raw_u)
    con_res = check_thinking_disabled_outputs(constrained_raw)
    unc_res = check_thinking_disabled_outputs(unconstrained_raw)
    return {
        "n": len(items),
        "template_has_enable_thinking_false": True,
        "constrained": con_res,
        "unconstrained": unc_res,
        "all_zero_thinking_tokens": con_res["thinking_disabled_verified"] and unc_res["thinking_disabled_verified"],
        "sample_unconstrained": unconstrained_raw[:5],
    }


def _eval_abba_block(
    cli: LlamaClient,
    be: agent_backend.LlamaAgentModel,
    items: list[dict[str, Any]],
    ref_day: dt.date,
    *,
    optimized: bool,
) -> list[dict[str, Any]]:
    grammar = fast_mod.build_fast_gbnf(None)
    cands = fast_mod.valid_fast_calls(None)
    stops = fast_mod.fast_call_stop_strings(None)
    for wq in items[:2]:
        nq = norm_mod.normalise(wq["question"], reference=ref_day)
        msgs = fast_mod.build_fast_messages(nq.text)
        pr = be._prompt(msgs) if optimized else cli.apply_template(msgs)
        cli.complete(pr, grammar, fast_mod.FAST_CALL_MAX_TOKENS)

    recs: list[dict[str, Any]] = []
    for it in items:
        nq = norm_mod.normalise(it["question"], reference=ref_day)
        msgs = fast_mod.build_fast_messages(nq.text)
        t0 = time.perf_counter()
        pr = be._prompt(msgs) if optimized else cli.apply_template(msgs)
        if optimized:
            raw, tim = cli.complete_early_stop(pr, grammar, fast_mod.FAST_CALL_MAX_TOKENS, cands, stop_strings=stops)
        else:
            raw, tim = cli.complete(pr, grammar, fast_mod.FAST_CALL_MAX_TOKENS)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        tool, args, _ = fast_mod.parse_fast_call(raw, list(nq.dates), nq.text)
        _, _, _, ok = ev._slot_match(it["gold_tool"], it["gold_args"], tool, args)
        recs.append({
            "id": it["id"],
            "raw": raw,
            "call_ok": bool(ok),
            "wall_ms": round(wall_ms, 2),
            "prompt_ms": round(float(tim.get("prompt_ms") or 0.0), 2),
            "predicted_ms": round(float(tim.get("predicted_ms") or 0.0), 2),
            "predicted_n": int(tim.get("predicted_n") or 0),
        })
    return recs


def _summarize_recs(recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    ok_n = sum(1 for r in recs if r["call_ok"])
    walls = [r["wall_ms"] for r in recs]
    u2s = sum(1 for w in walls if w < 2000.0)
    preds = [r["predicted_n"] for r in recs]
    return {
        "n": n,
        "call_exact_n": ok_n,
        "call_exact": round(ok_n / max(1, n), 4),
        "call_exact_wilson95": list(ev._wilson95(ok_n, n)),
        "wall_ms": {
            "p50": _q(walls, 0.50),
            "p95": _q(walls, 0.95),
            "p99": _q(walls, 0.99),
            "max": round(max(walls), 2) if walls else 0.0,
            "mean": round(sum(walls) / max(1, n), 2),
        },
        "under_2s_n": u2s,
        "under_2s_rate": round(u2s / max(1, n), 4),
        "under_2s_wilson95": list(ev._wilson95(u2s, n)),
        "predicted_n_mean": round(sum(preds) / max(1, n), 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate Qwen3-0.6B v3 A55-tier candidate on Pi 5 under adopted flags.")
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dev-items", default="bench/dev_items_v1.jsonl")
    ap.add_argument("--aug-dev", default="bench/aug_dev_items.jsonl")
    ap.add_argument("--robust", default="bench/robust_r2/robust_variants.jsonl")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--port", type=int, default=18996)
    ap.add_argument("--n-abba", type=int, default=120)
    ap.add_argument("--out", default="results/pi5/phase_b/qwen3_06b_v3_a55_tier_capped.json")
    args = ap.parse_args(argv)

    dev_p = Path(args.dev_items).resolve()
    aug_p = Path(args.aug_dev).resolve()
    rob_p = Path(args.robust).resolve()
    model_p = Path(args.model).resolve()
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    ref_day = dt.date(2026, 10, 21)

    dev_items = ev.load_all_items(dev_p)
    aug_items = ev.load_all_items(aug_p)
    aug_corr_gold = gate_mod._correct_gold_like_for_like(aug_items, ref_day)
    rob_items = gate_mod._load_robust_60(rob_p)

    rng = random.Random(42)
    shuffled = list(dev_items)
    rng.shuffle(shuffled)
    abba_sample = shuffled[: args.n_abba]
    half = len(abba_sample) // 2

    base_flags = ["-c", "2048", "-lm", "dio", "-fa", "on"]
    q8_flags = ["-c", "512", "-lm", "dio", "-fa", "on", "--poll", "100", "--cache-reuse", "32", "-b", "64", "-ub", "64", "-ctk", "q8_0", "-ctv", "q8_0"]
    f16_flags = ["-c", "512", "-lm", "dio", "-fa", "on", "--poll", "100", "--cache-reuse", "32", "-b", "64", "-ub", "64"]

    t0_all = time.perf_counter()
    with run_manifest.SystemTelemetrySampler(repack=True, threads=args.threads, interval_s=1.0) as sampler:
        # 1. Baseline fp16 full on dev_v2 (300) + thinking-disabled probe (n=20)
        print("STEP 1: Qwen3-0.6B v3 baseline fp16 full (dev_v2 n=300) + thinking-off probe (n=20)...", flush=True)
        p_base = _start_server(args.binary, str(model_p), args.port, args.threads, base_flags)
        try:
            cli_b = LlamaClient(f"http://127.0.0.1:{args.port}", timeout=30.0, id_slot=0, cache_prompt=True)
            be_b = agent_backend.LlamaAgentModel(cli_b)
            think_probe = _run_thinking_probe(cli_b, be_b, abba_sample[:20], ref_day)
            dev_base = gate_mod._eval_dataset(cli_b, be_b, dev_items, ref_day, optimized=False)
        finally:
            _stop_server(p_base)
        print(f"  THINK PROBE: zero_think={think_probe['all_zero_thinking_tokens']} | dev_base={dev_base['call_exact_n']}/{dev_base['n']}", flush=True)

        # 2. Candidate q8_0 KV + C++ early-stop on dev_v2 (300); check byte-identity vs fp16 baseline
        print("STEP 2: Qwen3-0.6B v3 q8_0 KV + stop-strings 300/300 byte-identity gate...", flush=True)
        p_q8 = _start_server(args.binary, str(model_p), args.port, args.threads, q8_flags)
        try:
            cli_q = LlamaClient(f"http://127.0.0.1:{args.port}", timeout=30.0, id_slot=0, cache_prompt=True)
            be_q = agent_backend.LlamaAgentModel(cli_q)
            dev_q8 = gate_mod._eval_dataset(cli_q, be_q, dev_items, ref_day, optimized=True)
            base_by_id = {r["id"]: r["raw"] for r in dev_base["records"]}
            q8_mismatches = [
                {"id": r["id"], "f16": base_by_id[r["id"]], "q8": r["raw"]}
                for r in dev_q8["records"] if r["raw"] != base_by_id[r["id"]]
            ]
            if not q8_mismatches:
                adopted_flags = q8_flags
                kv_adopted = "q8_0"
                dev_opt = dev_q8
                aug_res = gate_mod._eval_dataset(cli_q, be_q, aug_items, ref_day, optimized=True)
                rob_res = gate_mod._eval_dataset(cli_q, be_q, rob_items, ref_day, optimized=True)
        finally:
            _stop_server(p_q8)

        if q8_mismatches:
            print(f"  q8_0 KV had {len(q8_mismatches)} mismatch(es) -> falling back to fp16 KV!", flush=True)
            adopted_flags = f16_flags
            kv_adopted = "f16"
            p_f16 = _start_server(args.binary, str(model_p), args.port, args.threads, f16_flags)
            try:
                cli_f = LlamaClient(f"http://127.0.0.1:{args.port}", timeout=30.0, id_slot=0, cache_prompt=True)
                be_f = agent_backend.LlamaAgentModel(cli_f)
                dev_opt = gate_mod._eval_dataset(cli_f, be_f, dev_items, ref_day, optimized=True)
                aug_res = gate_mod._eval_dataset(cli_f, be_f, aug_items, ref_day, optimized=True)
                rob_res = gate_mod._eval_dataset(cli_f, be_f, rob_items, ref_day, optimized=True)
            finally:
                _stop_server(p_f16)

        aug_corr_summary = gate_mod._rescore_records(aug_res["records"], aug_corr_gold)
        total_opt_n = dev_opt["n"] + aug_res["n"] + rob_res["n"]
        total_opt_ok = dev_opt["call_exact_n"] + aug_corr_summary["call_exact_n"] + rob_res["call_exact_n"]
        print(
            f"  GATE537 ({kv_adopted}): dev={dev_opt['call_exact_n']}/{dev_opt['n']}, "
            f"aug_raw={aug_res['call_exact_n']}/{aug_res['n']}, aug_corr={aug_corr_summary['call_exact_n']}/{aug_corr_summary['n']}, "
            f"robust={rob_res['call_exact_n']}/{rob_res['n']}",
            flush=True,
        )

        # 3. Single-harness n=120 ABBA latency comparison (A: base_flags vs B: adopted_flags + stop-strings)
        print(f"STEP 3: Latency ABBA on n={args.n_abba} dev_v2 items (old flags vs {kv_adopted}+stop-strings)...", flush=True)
        recs_a: list[dict[str, Any]] = []
        recs_b: list[dict[str, Any]] = []
        blocks: dict[str, Any] = {}
        schedule = [
            ("A1", False, abba_sample[:half]),
            ("B1", True, abba_sample[:half]),
            ("B2", True, abba_sample[half:]),
            ("A2", False, abba_sample[half:]),
        ]
        for bname, opt, subset in schedule:
            proc = _start_server(args.binary, str(model_p), args.port, args.threads, adopted_flags if opt else base_flags)
            try:
                cli = LlamaClient(f"http://127.0.0.1:{args.port}", timeout=30.0, id_slot=0, cache_prompt=True)
                be = agent_backend.LlamaAgentModel(cli)
                snap0 = _board_snap()
                recs = _eval_abba_block(cli, be, subset, ref_day, optimized=opt)
                snap1 = _board_snap()
                blocks[bname] = {"optimized": opt, "summary": _summarize_recs(recs), "board_start": snap0, "board_end": snap1}
                if opt:
                    recs_b.extend(recs)
                else:
                    recs_a.extend(recs)
            finally:
                _stop_server(proc)

    tel = sampler.summary()
    sum_a = _summarize_recs(recs_a)
    sum_b = _summarize_recs(recs_b)

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k != "records"}

    payload: dict[str, Any] = {
        "schema_version": "qwen3_06b_v3_a55_tier_capped_v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "role": "A55-tier parity candidate (MiniCPM5-1B-fastcall-v2-Q4_0 remains locked shipped model)",
        "model": model_p.name,
        "model_sha256": run_manifest.sha256_file(str(model_p)),
        "kv_adopted": kv_adopted,
        "adopted_flags": adopted_flags,
        "total_wall_s": round(time.perf_counter() - t0_all, 1),
        "thinking_disabled_probe": think_probe,
        "gate_537": {
            "q8_vs_f16_dev_byte_identical_n": dev_q8["n"] - len(q8_mismatches),
            "q8_vs_f16_dev_mismatches": q8_mismatches[:20],
            "dev_v2_base_f16": _strip(dev_base),
            "dev_v2_adopted": _strip(dev_opt),
            "aug_dev_v2_raw_adopted": _strip(aug_res),
            "aug_dev_v2_corrected_gold_like_for_like": aug_corr_summary,
            "robust_v2_adopted": _strip(rob_res),
            "combined_537_call_exact_n": total_opt_ok,
            "combined_537_n": total_opt_n,
            "combined_537_call_exact": round(total_opt_ok / max(1, total_opt_n), 4),
            "combined_537_wilson95": list(ev._wilson95(total_opt_ok, total_opt_n)),
        },
        "latency_abba_n120": {
            "n_items": len(abba_sample),
            "before_old_flags": sum_a,
            "after_adopted_flags": sum_b,
            "blocks": blocks,
        },
        "telemetry": tel,
    }
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    mpath = run_manifest.write_manifest(
        out_p.with_suffix(".run-manifest.json"),
        harness_path=str(Path(__file__).resolve()),
        model_path=str(model_p),
        binary_path=args.binary,
        dataset_path=str(dev_p),
        repack=True,
        threads=args.threads,
        telemetry=tel,
        extra={
            "script": "bench/eval_qwen3_a55_tier_pi5.py",
            "kv_adopted": kv_adopted,
            "canonical_cap_verified": tel.get("canonical_cap_verified"),
        },
    )
    print(
        f"QWEN3 A55-TIER DONE -> {out_p} + {mpath} | cap={tel.get('canonical_cap_verified')} "
        f"peak={tel.get('memory_peak_mib')} MiB | p95 {sum_a['wall_ms']['p95']} -> {sum_b['wall_ms']['p95']} ms "
        f"| <2s {sum_b['under_2s_rate']*100:.1f}% | 537={total_opt_ok}/{total_opt_n}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
