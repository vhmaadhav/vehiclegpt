#!/usr/bin/env python3
"""Task 1 Single-Harness ABBA Latency Optimization & 300/300 Byte-Identity Gate on Pi 5.

Must be run inside:
  systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 -p AllowedCPUs=2-3

Measures in ONE harness and ONE capped session:
  1. 300/300 byte-identity gate on ALL 300 `bench/dev_items_v1.jsonl` items (any mismatch rejects lever).
  2. Cold-start before -> after (`--slot-save-path` boot KV restore).
  3. Interleaved ABBA (A: 0..29, B: 0..59, A: 30..119, B: 60..119 — wait: clean A(0..59)->B(0..59)->B(60..119)->A(60..119))
     on n=120 shuffled dev_v2 items (seed=42, identical sample to `latency_breakdown_capped.json`).
  4. Reports exact `predicted_n` tokens saved per tool family (including `signal_before_event`),
     p50/p95/p99/max/%<2s, Wilson 95% CIs, and verified 2 GiB / 0-swap / 1.5 GHz telemetry.
"""
from __future__ import annotations

import argparse
import datetime as dt
import http.client
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import eval_fast_call_accuracy as ev  # noqa: E402
from bench import run_manifest  # noqa: E402
from cel import ledger as cel_ledger  # noqa: E402
from cel import verifier as cel_verifier  # noqa: E402
from demo import render as render_mod  # noqa: E402
from demo import store as store_mod  # noqa: E402
from demo import tools as T  # noqa: E402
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


def _gold_raw_call(item: dict[str, Any]) -> str:
    tool = item["gold_tool"]
    args = item["gold_args"]
    if tool in fast_mod.SIGNAL_TOOLS:
        return f"{tool} {args['signal']}"
    if tool in fast_mod.EVENT_TOOLS:
        return f"{tool} {args['event_type']}"
    if tool in fast_mod.PAIR_TOOLS:
        return f"{tool} {args['event_type']} {args['signal']}"
    return tool


def _start_server(binary: str, model: str, port: int, threads: int, extra_flags: list[str]) -> subprocess.Popen:
    cmd = [
        binary, "-m", model,
        "--host", "127.0.0.1", "--port", str(port),
        "-ngl", "0", "-t", str(threads), "--jinja", "-np", "1",
    ] + extra_flags
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(240):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited rc={proc.returncode} flags={extra_flags}")
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
            c.request("GET", "/health")
            r = c.getresponse()
            r.read()
            c.close()
            if r.status == 200:
                return proc
        except Exception:
            pass
        time.sleep(0.25)
    proc.terminate()
    raise RuntimeError(f"llama-server health timeout flags={extra_flags}")


def _stop_server(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except Exception:
        proc.kill()


def _run_300_gate(binary: str, model: str, port: int, threads: int, flags: list[str],
                  all_items: list[dict[str, Any]], ref_day: dt.date) -> dict[str, Any]:
    """Run all 300 dev items with C++ stop-strings and verify 300/300 byte-identity vs full gold calls."""
    grammar = fast_mod.build_fast_gbnf(None)
    cands = fast_mod.valid_fast_calls(None)
    stops = fast_mod.fast_call_stop_strings(None)
    proc = _start_server(binary, model, port, threads, flags)
    mismatches: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    try:
        cli = LlamaClient(f"http://127.0.0.1:{port}", timeout=30.0, id_slot=0, cache_prompt=True)
        be = agent_backend.LlamaAgentModel(cli)
        be.warm(fast_call=True)
        for it in all_items:
            nq = norm_mod.normalise(it["question"], reference=ref_day)
            prompt = be._prompt(fast_mod.build_fast_messages(nq.text))
            raw, _tim = cli.complete_early_stop(prompt, grammar, fast_mod.FAST_CALL_MAX_TOKENS, cands, stop_strings=stops)
            expected = _gold_raw_call(it)
            if raw != expected:
                mismatches.append({"id": it["id"], "expected": expected, "got": raw})
    finally:
        _stop_server(proc)
    return {
        "n": len(all_items),
        "byte_identical_n": len(all_items) - len(mismatches),
        "byte_identical_all": len(mismatches) == 0,
        "mismatches": mismatches[:20],
        "flags": flags,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def _eval_block(cli: LlamaClient, be: agent_backend.LlamaAgentModel, reader: store_mod.Reader,
                items: list[dict[str, Any]], ref_day: dt.date, *, optimized: bool) -> list[dict[str, Any]]:
    grammar = fast_mod.build_fast_gbnf(None)
    cands = fast_mod.valid_fast_calls(None)
    stops = fast_mod.fast_call_stop_strings(None)
    recs: list[dict[str, Any]] = []

    # Warmup 2 calls on slot 0 so static prefix is warm
    for wq in items[:2]:
        nq = norm_mod.normalise(wq["question"], reference=ref_day)
        msgs = fast_mod.build_fast_messages(nq.text)
        pr = be._prompt(msgs) if optimized else cli.apply_template(msgs)
        cli.complete(pr, grammar, fast_mod.FAST_CALL_MAX_TOKENS)

    for it in items:
        t_tot0 = time.perf_counter()
        t0 = time.perf_counter()
        nq = norm_mod.normalise(it["question"], reference=ref_day)
        norm_ms = (time.perf_counter() - t0) * 1000.0
        dates = list(nq.dates)
        msgs = fast_mod.build_fast_messages(nq.text)

        t0 = time.perf_counter()
        prompt = be._prompt(msgs) if optimized else cli.apply_template(msgs)
        tpl_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        if optimized:
            raw, tim = cli.complete_early_stop(prompt, grammar, fast_mod.FAST_CALL_MAX_TOKENS, cands, stop_strings=stops)
        else:
            raw, tim = cli.complete(prompt, grammar, fast_mod.FAST_CALL_MAX_TOKENS)
        http_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        tool, args, _canon = fast_mod.parse_fast_call(raw, dates, nq.text)
        parse_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        env = T.run(reader, tool, args, "synthetic")
        tool_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        ren = render_mod.render(env, {"kind": "model"})
        render_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        ev_rec = cel_ledger.build_evidence_record(env)
        card_obj = ren.get("card")
        card_rows = card_obj if isinstance(card_obj, list) else (card_obj.get("rows") if isinstance(card_obj, dict) else None)
        _ver = cel_verifier.verify_claim(ev_rec, ren.get("spoken", ""), card_rows, envelope=env)
        ver_ms = (time.perf_counter() - t0) * 1000.0

        tot_ms = (time.perf_counter() - t_tot0) * 1000.0
        _, _, _, call_ok = ev._slot_match(it["gold_tool"], it["gold_args"], tool, args)
        recs.append({
            "id": it["id"],
            "gold_tool": it["gold_tool"],
            "call_ok": bool(call_ok),
            "raw": raw,
            "norm_ms": round(norm_ms, 2),
            "apply_template_ms": round(tpl_ms, 2),
            "http_completion_ms": round(http_ms, 2),
            "prompt_n": int(tim.get("prompt_n") or 0),
            "cache_n": int(tim.get("cache_n") or 0),
            "prompt_ms": round(float(tim.get("prompt_ms") or 0.0), 2),
            "predicted_n": int(tim.get("predicted_n") or 0),
            "predicted_ms": round(float(tim.get("predicted_ms") or 0.0), 2),
            "parse_ms": round(parse_ms, 2),
            "tool_ms": round(tool_ms, 2),
            "render_ms": round(render_ms, 2),
            "verifier_ms": round(ver_ms, 2),
            "total_ms": round(tot_ms, 2),
        })
    return recs


def _summarize_arm(recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    ok_n = sum(1 for r in recs if r["call_ok"])
    tot = [r["total_ms"] for r in recs]
    pred_n = [r["predicted_n"] for r in recs]
    prompt_ms = [r["prompt_ms"] for r in recs]
    pred_ms = [r["predicted_ms"] for r in recs]
    u2s_n = sum(1 for x in tot if x < 2000.0)
    return {
        "n": n,
        "call_exact_n": ok_n,
        "call_exact": round(ok_n / max(1, n), 4),
        "call_exact_wilson95": list(ev._wilson95(ok_n, n)),
        "total_ms": {
            "p50": _q(tot, 0.50),
            "p95": _q(tot, 0.95),
            "p99": _q(tot, 0.99),
            "max": round(max(tot), 2) if tot else 0.0,
            "mean": round(sum(tot) / max(1, n), 2),
        },
        "under_2s_n": u2s_n,
        "under_2s_rate": round(u2s_n / max(1, n), 4),
        "under_2s_wilson95": list(ev._wilson95(u2s_n, n)),
        "prompt_ms_p50": _q(prompt_ms, 0.50),
        "prompt_ms_p95": _q(prompt_ms, 0.95),
        "predicted_ms_p50": _q(pred_ms, 0.50),
        "predicted_ms_p95": _q(pred_ms, 0.95),
        "predicted_n_mean": round(sum(pred_n) / max(1, n), 2),
        "predicted_n_p50": _q(pred_n, 0.50),
        "predicted_n_p95": _q(pred_n, 0.95),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Single-harness ABBA Task 1 latency optimization + 300/300 gate.")
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", default="bench/dev_items_v1.jsonl")
    ap.add_argument("--db", default="demo/data/vehicle_demo.sqlite")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--port", type=int, default=18995)
    ap.add_argument("--n-abba", type=int, default=120)
    ap.add_argument("--out", default="results/pi5/phase_b/latency_ab_optimization_capped.json")
    args = ap.parse_args(argv)

    items_p = Path(args.items).resolve()
    model_p = Path(args.model).resolve()
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    db_p = Path(args.db)
    if not db_p.is_file():
        db_p.parent.mkdir(parents=True, exist_ok=True)
        store_mod.build_store(str(db_p))

    all_items = ev.load_all_items(items_p)
    rng = random.Random(42)
    shuffled = list(all_items)
    rng.shuffle(shuffled)
    sample = shuffled[: args.n_abba]
    half = len(sample) // 2
    ref_day = dt.date(2026, 10, 21)

    base_flags = ["-c", "2048", "-lm", "dio", "-fa", "on"]
    cand_q8kv_flags = ["-c", "512", "-lm", "dio", "-fa", "on", "--poll", "100", "--cache-reuse", "32", "-b", "64", "-ub", "64", "-ctk", "q8_0", "-ctv", "q8_0"]
    cand_f16kv_flags = ["-c", "512", "-lm", "dio", "-fa", "on", "--poll", "100", "--cache-reuse", "32", "-b", "64", "-ub", "64"]

    with run_manifest.SystemTelemetrySampler(repack=True, threads=args.threads, interval_s=1.0) as sampler:
        # 1. 300/300 byte-identity gate on Candidate 1 (q8_0 KV + C++ stop-strings)
        print("STEP 1: 300/300 byte-identity gate on q8_0 KV + C++ stop-strings...", flush=True)
        gate_q8 = _run_300_gate(args.binary, str(model_p), args.port, args.threads, cand_q8kv_flags, all_items, ref_day)
        print(f"  GATE q8_0 KV: {gate_q8['byte_identical_n']}/{gate_q8['n']} byte-identical ({gate_q8['elapsed_s']}s)", flush=True)

        gate_f16 = None
        if gate_q8["byte_identical_all"]:
            opt_flags = list(cand_q8kv_flags)
            kv_adopted = "q8_0"
        else:
            print("  q8_0 KV had mismatch -> REJECTED! Running 300/300 gate on fp16 KV + C++ stop-strings...", flush=True)
            gate_f16 = _run_300_gate(args.binary, str(model_p), args.port, args.threads, cand_f16kv_flags, all_items, ref_day)
            print(f"  GATE fp16 KV: {gate_f16['byte_identical_n']}/{gate_f16['n']} byte-identical ({gate_f16['elapsed_s']}s)", flush=True)
            opt_flags = list(cand_f16kv_flags)
            kv_adopted = "f16"

        # 2. Cold-start before -> after (--slot-save-path boot KV restore)
        print("STEP 2: Cold-start --slot-save-path measurement...", flush=True)
        with tempfile.TemporaryDirectory() as sdir:
            s_flags = opt_flags + ["--slot-save-path", sdir]
            grammar = fast_mod.build_fast_gbnf(None)
            cands = fast_mod.valid_fast_calls(None)
            stops = fast_mod.fast_call_stop_strings(None)
            nq0 = norm_mod.normalise(sample[0]["question"], reference=ref_day)
            msgs0 = fast_mod.build_fast_messages(nq0.text)

            p_cold = _start_server(args.binary, str(model_p), args.port, args.threads, base_flags)
            try:
                cli_c = LlamaClient(f"http://127.0.0.1:{args.port}", timeout=30.0, id_slot=0, cache_prompt=True)
                t0 = time.perf_counter()
                pr0 = cli_c.apply_template(msgs0)
                raw_cold, _ = cli_c.complete(pr0, grammar, fast_mod.FAST_CALL_MAX_TOKENS)
                cold_no_restore_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            finally:
                _stop_server(p_cold)

            p_save = _start_server(args.binary, str(model_p), args.port, args.threads, s_flags)
            try:
                cli_s = LlamaClient(f"http://127.0.0.1:{args.port}", timeout=30.0, id_slot=0, cache_prompt=True)
                be_s = agent_backend.LlamaAgentModel(cli_s)
                be_s.warm(fast_call=True)
                t_sv = time.perf_counter()
                be_s.save_slot("vgpt_fast_prefix.bin")
                slot_save_ms = round((time.perf_counter() - t_sv) * 1000.0, 1)
            finally:
                _stop_server(p_save)

            p_rest = _start_server(args.binary, str(model_p), args.port, args.threads, s_flags)
            try:
                cli_r = LlamaClient(f"http://127.0.0.1:{args.port}", timeout=30.0, id_slot=0, cache_prompt=True)
                be_r = agent_backend.LlamaAgentModel(cli_r)
                t_rs = time.perf_counter()
                restored_ok = be_r.restore_slot("vgpt_fast_prefix.bin")
                slot_restore_ms = round((time.perf_counter() - t_rs) * 1000.0, 1)
                t0 = time.perf_counter()
                pr0_r = be_r._prompt(msgs0)
                raw_rest, _ = cli_r.complete_early_stop(pr0_r, grammar, fast_mod.FAST_CALL_MAX_TOKENS, cands, stop_strings=stops)
                first_q_after_restore_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            finally:
                _stop_server(p_rest)

        cold_start_info = {
            "cold_first_q_no_restore_ms": cold_no_restore_ms,
            "slot_save_ms": slot_save_ms,
            "boot_slot_restore_ok": restored_ok,
            "boot_slot_restore_ms": slot_restore_ms,
            "first_q_after_restore_ms": first_q_after_restore_ms,
            "cold_first_q_saved_ms": round(cold_no_restore_ms - first_q_after_restore_ms, 1),
            "byte_identical": raw_cold == raw_rest,
        }
        print("  COLD_START:", json.dumps(cold_start_info), flush=True)

        # 3. Single-harness ABBA (A1: 0..half, B1: 0..half, B2: half..n, A2: half..n)
        print(f"STEP 3: Single-harness ABBA (n={len(sample)}, blocks of {half})...", flush=True)
        reader = store_mod.Reader(str(db_p))
        a_recs: list[dict[str, Any]] = []
        b_recs: list[dict[str, Any]] = []
        per_arm_telemetry: dict[str, Any] = {}
        try:
            for tag, is_opt, blk_flags, blk_items in (
                ("A1", False, base_flags, sample[:half]),
                ("B1", True, opt_flags, sample[:half]),
                ("B2", True, opt_flags, sample[half:]),
                ("A2", False, base_flags, sample[half:]),
            ):
                p = _start_server(args.binary, str(model_p), args.port, args.threads, blk_flags)
                try:
                    clk0 = run_manifest._read_arm_clock_mhz()
                    tmp0 = run_manifest._read_soc_temp_c()
                    cli = LlamaClient(f"http://127.0.0.1:{args.port}", timeout=30.0, id_slot=0, cache_prompt=True)
                    be = agent_backend.LlamaAgentModel(cli)
                    recs = _eval_block(cli, be, reader, blk_items, ref_day, optimized=is_opt)
                    clk1 = run_manifest._read_arm_clock_mhz()
                    tmp1 = run_manifest._read_soc_temp_c()
                    th1 = run_manifest._read_throttled()
                    if is_opt:
                        b_recs.extend(recs)
                    else:
                        a_recs.extend(recs)
                    s_blk = _summarize_arm(recs)
                    per_arm_telemetry[tag] = {
                        "arm": "after" if is_opt else "before",
                        "n": len(recs),
                        "p50_ms": s_blk["total_ms"]["p50"],
                        "p95_ms": s_blk["total_ms"]["p95"],
                        "p99_ms": s_blk["total_ms"]["p99"],
                        "max_ms": s_blk["total_ms"]["max"],
                        "under_2s_rate": s_blk["under_2s_rate"],
                        "clock_mhz_start": clk0,
                        "clock_mhz_end": clk1,
                        "temp_c_start": tmp0,
                        "temp_c_end": tmp1,
                        "throttled": th1,
                    }
                    print(f"  [{tag}] p50={s_blk['total_ms']['p50']}ms p95={s_blk['total_ms']['p95']}ms max={s_blk['total_ms']['max']}ms (<2s={s_blk['under_2s_rate']:.1%}) tok={s_blk['predicted_n_mean']} clk={clk0}->{clk1}MHz temp={tmp0}->{tmp1}C", flush=True)
                finally:
                    _stop_server(p)
        finally:
            reader.close()

    tel = sampler.summary()
    by_id_a = {r["id"]: r for r in a_recs}
    by_id_b = {r["id"]: r for r in b_recs}
    abba_ident = sum(1 for k in by_id_a if by_id_a[k]["raw"] == by_id_b[k]["raw"])

    # Per-tool-family breakdown (tokens saved + latency delta)
    by_family: dict[str, Any] = {}
    fams = sorted(set(r["gold_tool"] for r in a_recs))
    for fam in fams:
        fa = [r for r in a_recs if r["gold_tool"] == fam]
        fb = [r for r in b_recs if r["gold_tool"] == fam]
        tok_a = sum(r["predicted_n"] for r in fa) / len(fa)
        tok_b = sum(r["predicted_n"] for r in fb) / len(fb)
        by_family[fam] = {
            "n": len(fa),
            "before_predicted_n_mean": round(tok_a, 2),
            "after_predicted_n_mean": round(tok_b, 2),
            "tokens_saved_mean": round(tok_a - tok_b, 2),
            "before_p50_ms": _q([r["total_ms"] for r in fa], 0.50),
            "after_p50_ms": _q([r["total_ms"] for r in fb], 0.50),
            "before_p95_ms": _q([r["total_ms"] for r in fa], 0.95),
            "after_p95_ms": _q([r["total_ms"] for r in fb], 0.95),
            "delta_p95_ms": round(_q([r["total_ms"] for r in fb], 0.95) - _q([r["total_ms"] for r in fa], 0.95), 2),
        }

    sum_a = _summarize_arm(a_recs)
    sum_b = _summarize_arm(b_recs)
    out = {
        "schema": "vehiclegpt.latency_ab_optimization.v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model": str(model_p),
        "model_sha256": run_manifest.sha256_file(model_p),
        "dataset": str(items_p),
        "dataset_sha256": run_manifest.sha256_file(items_p),
        "dataset_note": "dev_v2 (in-distribution, fix diagnosed on this set; headline accuracy comes only from sealed ood_v2 on 8 Dec)",
        "abba_order": "A1(0..59) -> B1(0..59) -> B2(60..119) -> A2(60..119)",
        "before_flags": base_flags,
        "after_flags": opt_flags,
        "kv_cache_adopted": kv_adopted,
        "byte_identity_gate_300": {
            "q8_0_kv": gate_q8,
            "f16_kv": gate_f16,
            "adopted_gate_passed": (gate_q8["byte_identical_all"] if kv_adopted == "q8_0" else bool(gate_f16 and gate_f16["byte_identical_all"])),
        },
        "cold_start": cold_start_info,
        "abba_summary": {
            "n": len(sample),
            "abba_byte_identical_n": abba_ident,
            "before": sum_a,
            "after": sum_b,
            "delta_p50_ms": round(sum_b["total_ms"]["p50"] - sum_a["total_ms"]["p50"], 2),
            "delta_p95_ms": round(sum_b["total_ms"]["p95"] - sum_a["total_ms"]["p95"], 2),
            "delta_p99_ms": round(sum_b["total_ms"]["p99"] - sum_a["total_ms"]["p99"], 2),
            "tokens_saved_mean": round(sum_a["predicted_n_mean"] - sum_b["predicted_n_mean"], 2),
        },
        "by_tool_family": by_family,
        "per_arm_telemetry": per_arm_telemetry,
        "telemetry": tel,
        "records_before": a_recs,
        "records_after": b_recs,
    }
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    run_manifest.write_manifest(
        out_p.with_name(out_p.stem + ".run-manifest.json"),
        harness_path=Path(__file__),
        binary_path=args.binary,
        model_path=model_p,
        grammar_path=ROOT / "demo" / "agent" / "fast_call.py",
        dataset_path=items_p,
        repack=True,
        threads=args.threads,
        telemetry=tel,
        extra={
            "stage": "task1_latency_abba_capped",
            "kv_cache_adopted": kv_adopted,
            "before_p95_ms": sum_a["total_ms"]["p95"],
            "after_p95_ms": sum_b["total_ms"]["p95"],
            "before_p50_ms": sum_a["total_ms"]["p50"],
            "after_p50_ms": sum_b["total_ms"]["p50"],
            "after_under_2s_rate": sum_b["under_2s_rate"],
            "gate_300_passed": out["byte_identity_gate_300"]["adopted_gate_passed"],
        },
    )
    print("\n=== TASK 1 ABBA SUMMARY ===", flush=True)
    print(f"BEFORE: p50={sum_a['total_ms']['p50']}ms p95={sum_a['total_ms']['p95']}ms p99={sum_a['total_ms']['p99']}ms (<2s={sum_a['under_2s_rate']:.1%}) tok={sum_a['predicted_n_mean']}", flush=True)
    print(f"AFTER : p50={sum_b['total_ms']['p50']}ms p95={sum_b['total_ms']['p95']}ms p99={sum_b['total_ms']['p99']}ms (<2s={sum_b['under_2s_rate']:.1%}) tok={sum_b['predicted_n_mean']} (kv={kv_adopted}, ident={abba_ident}/{len(sample)})", flush=True)
    print(f"CAP={tel.get('canonical_cap_verified')} PEAK={tel.get('memory_peak_mib')}MiB CLK_MED={tel.get('clock_mhz_median')}MHz", flush=True)
    print("BY_FAMILY:", json.dumps(by_family, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
