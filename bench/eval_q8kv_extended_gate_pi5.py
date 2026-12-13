#!/usr/bin/env python3
"""Extended q8_0 KV Gate (aug_dev_v2 n=177 + robust n=60), Task 7 Corrected-Gold Re-score,
10-phrasing pre_event_replay raw-emission probe, and warm-cache grammar overhead on Pi 5.

Must be launched inside:
  systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 -p AllowedCPUs=2-3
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
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import eval_fast_call_accuracy as ev  # noqa: E402
from bench import run_manifest  # noqa: E402
from demo import store as store_mod  # noqa: E402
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
    raise RuntimeError("llama-server health timeout")


def _stop_server(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except Exception:
        proc.kill()


def _eval_dataset(cli: LlamaClient, be: agent_backend.LlamaAgentModel,
                  items: list[dict[str, Any]], ref_day: dt.date, *, optimized: bool) -> dict[str, Any]:
    grammar = fast_mod.build_fast_gbnf(None)
    cands = fast_mod.valid_fast_calls(None)
    stops = fast_mod.fast_call_stop_strings(None)
    # Warmup 2 items
    for wq in items[:2]:
        nq = norm_mod.normalise(wq["question"], reference=ref_day)
        pr = be._prompt(fast_mod.build_fast_messages(nq.text))
        cli.complete(pr, grammar, fast_mod.FAST_CALL_MAX_TOKENS)

    clk_start = run_manifest._read_arm_clock_mhz()
    temp_start = run_manifest._read_soc_temp_c()
    recs: list[dict[str, Any]] = []
    ms_list: list[float] = []
    ok_n = 0
    tool_ok_n = 0
    slot_ok_n = 0
    for it in items:
        nq = norm_mod.normalise(it["question"], reference=ref_day)
        dates = list(nq.dates)
        pr = be._prompt(fast_mod.build_fast_messages(nq.text))
        t0 = time.perf_counter()
        if optimized:
            raw, tim = cli.complete_early_stop(pr, grammar, fast_mod.FAST_CALL_MAX_TOKENS, cands, stop_strings=stops)
        else:
            raw, tim = cli.complete(pr, grammar, fast_mod.FAST_CALL_MAX_TOKENS)
        ms = (time.perf_counter() - t0) * 1000.0
        ms_list.append(ms)
        try:
            tool, args, _ = fast_mod.parse_fast_call(raw, dates, nq.text)
            tok, sok, dok, cok = ev._slot_match(it["gold_tool"], it["gold_args"], tool, args)
        except Exception as exc:
            tool, args = "", {}
            tok, sok, dok, cok = False, False, False, False
        if tok:
            tool_ok_n += 1
        if sok:
            slot_ok_n += 1
        if cok:
            ok_n += 1
        recs.append({
            "id": it.get("id", ""),
            "vtype": it.get("vtype", ""),
            "gold_tool": it["gold_tool"],
            "pred_tool": tool,
            "gold_args": it["gold_args"],
            "pred_args": args,
            "raw": raw,
            "tool_ok": bool(tok),
            "slot_ok": bool(sok),
            "dates_ok": bool(dok),
            "call_ok": bool(cok),
            "ms": round(ms, 2),
            "predicted_n": int(tim.get("predicted_n") or 0),
        })
    n = len(items)
    u2s_n = sum(1 for x in ms_list if x < 2000.0)
    return {
        "n": n,
        "tool_exact_n": tool_ok_n,
        "tool_exact": round(tool_ok_n / max(1, n), 4),
        "slot_exact_n": slot_ok_n,
        "slot_exact": round(slot_ok_n / max(1, n), 4),
        "call_exact_n": ok_n,
        "call_exact": round(ok_n / max(1, n), 4),
        "call_exact_wilson95": list(ev._wilson95(ok_n, n)),
        "latency_p50_ms": _q(ms_list, 0.50),
        "latency_p95_ms": _q(ms_list, 0.95),
        "latency_p99_ms": _q(ms_list, 0.99),
        "latency_max_ms": round(max(ms_list), 2) if ms_list else 0.0,
        "under_2s_n": u2s_n,
        "under_2s_rate": round(u2s_n / max(1, n), 4),
        "under_2s_wilson95": list(ev._wilson95(u2s_n, n)),
        "arm_telemetry": {
            "clock_mhz_start": clk_start,
            "clock_mhz_end": run_manifest._read_arm_clock_mhz(),
            "temp_c_start": temp_start,
            "temp_c_end": run_manifest._read_soc_temp_c(),
            "throttled": run_manifest._read_throttled(),
        },
        "records": recs,
    }


def _load_robust_60(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Filter to items with valid gold_tool + gold_args (non-refusal) and stratify by vtype/tool
    valid = [r for r in rows if r.get("gold_tool") in (
        set(fast_mod.SIGNAL_TOOLS) | set(fast_mod.EVENT_TOOLS) | set(fast_mod.PAIR_TOOLS) | set(fast_mod.NO_SLOT_TOOLS)
    ) and isinstance(r.get("gold_args"), dict)]
    rng = random.Random(42)
    rng.shuffle(valid)
    return valid[:60]


def _correct_gold_like_for_like(items: list[dict[str, Any]], ref_day: dt.date) -> list[dict[str, Any]]:
    """Keep all 177 original questions verbatim; fix ONLY gold_args.window_s on pre_event_replay items."""
    out = []
    for it in items:
        cp = json.loads(json.dumps(it))
        if cp.get("gold_tool") == "pre_event_replay" and isinstance(cp.get("gold_args"), dict):
            nq = norm_mod.normalise(cp["question"], reference=ref_day)
            m_sec = fast_mod._SECONDS_RE.search(nq.text)
            m_min = fast_mod._MINUTES_RE.search(nq.text)
            if not m_sec and m_min:
                cp["gold_args"]["window_s"] = max(10, min(3600, int(m_min.group(1)) * 60))
        out.append(cp)
    return out


def _rescore_records(records: list[dict[str, Any]], gold_items: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {it["id"]: it for it in gold_items}
    ok_n = 0
    for r in records:
        g = by_id[r["id"]]
        _, _, _, cok = ev._slot_match(g["gold_tool"], g["gold_args"], r["pred_tool"], r["pred_args"])
        if cok:
            ok_n += 1
    n = len(records)
    return {
        "n": n,
        "call_exact_n": ok_n,
        "call_exact": round(ok_n / max(1, n), 4),
        "call_exact_wilson95": list(ev._wilson95(ok_n, n)),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Extended q8_0 KV gate (aug_dev 177 + robust 60) + raw probe + grammar overhead.")
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--aug-dev", default="bench/aug_dev_items.jsonl")
    ap.add_argument("--aug-dev-v21", default="bench/aug_dev_v2_1_items.jsonl")
    ap.add_argument("--robust", default="bench/robust_r2/robust_variants.jsonl")
    ap.add_argument("--dev-items", default="bench/dev_items_v1.jsonl")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--port", type=int, default=18994)
    ap.add_argument("--out-gate", default="results/pi5/phase_b/q8kv_extended_gate_capped.json")
    ap.add_argument("--out-aug", default="results/pi5/v2_eval/aug_dev_v2_corrected_gold.json")
    ap.add_argument("--out-grammar", default="results/pi5/phase_b/grammar_overhead_warm_capped.json")
    args = ap.parse_args(argv)

    model_p = Path(args.model).resolve()
    aug_p = Path(args.aug_dev).resolve()
    aug_v21_p = Path(args.aug_dev_v21).resolve()
    rob_p = Path(args.robust).resolve()
    dev_p = Path(args.dev_items).resolve()
    ref_day = dt.date(2026, 10, 21)

    aug_items = ev.load_all_items(aug_p)
    aug_items_corr_gold = _correct_gold_like_for_like(aug_items, ref_day)
    aug_v21_items = ev.load_all_items(aug_v21_p) if aug_v21_p.is_file() else []
    aug_v21_per_only = [it for it in aug_v21_items if it.get("gold_tool") == "pre_event_replay"]
    rob_items = _load_robust_60(rob_p)
    dev_items = ev.load_all_items(dev_p)
    rng = random.Random(42)
    dev_shuf = list(dev_items)
    rng.shuffle(dev_shuf)

    base_flags = ["-c", "2048", "-lm", "dio", "-fa", "on"]
    opt_flags = ["-c", "512", "-lm", "dio", "-fa", "on", "--poll", "100", "--cache-reuse", "32", "-b", "64", "-ub", "64", "-ctk", "q8_0", "-ctv", "q8_0"]

    ten_per_phrasings = [
        "Replay the 2 minutes leading into the thermal warning on 2026-10-14.",
        "Freeze-frame style replay of the 3-minute pre-trigger buffer before the overheat warning on 2026-10-12.",
        "2026-10-15 ko ADAS takeover ke pehle 2 minute ka replay dikhao.",
        "Don't give me the daily average; replay the 5 minutes before the cruise state change on 2026-10-11.",
        "What happened in the 180 seconds before the battery overheating warning on 2026-10-14?",
        "Replay the 1 minute before the driver takeover on 2026-10-18.",
        "Show pre-event replay for 120 minutes before the overheat warning on 2026-10-12.",
        "Replay the 60 minutes leading into the HVIL overtemp event on 2026-10-10.",
        "Replay the 3 mins before the ACC state transition on 2026-10-16.",
        "2026-10-19 ko overheat warning ke pehle 180 minute ka replay dikhao.",
    ]

    with run_manifest.SystemTelemetrySampler(repack=True, threads=args.threads, interval_s=1.0) as sampler:
        # 1. Baseline fp16 KV full decode on aug_dev (177) + robust (60) + warm-cache grammar overhead (15)
        print("ARM A (fp16 KV, full decode): aug_dev (177) + robust (60) + warm grammar AB (15)...", flush=True)
        p_a = _start_server(args.binary, str(model_p), args.port, args.threads, base_flags)
        try:
            cli_a = LlamaClient(f"http://127.0.0.1:{args.port}", timeout=30.0, id_slot=0, cache_prompt=True)
            be_a = agent_backend.LlamaAgentModel(cli_a)
            aug_a = _eval_dataset(cli_a, be_a, aug_items, ref_day, optimized=False)
            rob_a = _eval_dataset(cli_a, be_a, rob_items, ref_day, optimized=False)

            # Warm-cache paired grammar overhead (n=15, ABBA ON/OFF on pre-warmed identical prompt)
            grammar = fast_mod.build_fast_gbnf(None)
            g_samples = []
            for idx, it in enumerate(dev_shuf[:15]):
                nq = norm_mod.normalise(it["question"], reference=ref_day)
                pr = be_a._prompt(fast_mod.build_fast_messages(nq.text))
                cli_a.complete(pr, "", 1)  # pre-warm exact prompt in slot 0
                if idx % 2 == 0:
                    _, ton = cli_a.complete(pr, grammar, fast_mod.FAST_CALL_MAX_TOKENS)
                    ntok = max(1, int(ton.get("predicted_n") or 6))
                    _, toff = cli_a.complete(pr, "", ntok)
                else:
                    _, ton_ref = cli_a.complete(pr, grammar, fast_mod.FAST_CALL_MAX_TOKENS)
                    ntok = max(1, int(ton_ref.get("predicted_n") or 6))
                    _, toff = cli_a.complete(pr, "", ntok)
                    _, ton = cli_a.complete(pr, grammar, fast_mod.FAST_CALL_MAX_TOKENS)
                on_ms = float(ton.get("predicted_ms") or 0.0)
                off_ms = float(toff.get("predicted_ms") or 0.0)
                g_samples.append({
                    "id": it["id"], "n_tok": ntok,
                    "grammar_on_predicted_ms": round(on_ms, 2),
                    "grammar_off_predicted_ms": round(off_ms, 2),
                    "diff_ms": round(on_ms - off_ms, 2),
                })

            # 10-phrasing pre_event_replay raw emission check (grammar ON vs unconstrained OFF)
            raw_probe = []
            for q_txt in ten_per_phrasings:
                nq = norm_mod.normalise(q_txt, reference=ref_day)
                pr = be_a._prompt(fast_mod.build_fast_messages(nq.text))
                raw_g, _ = cli_a.complete(pr, grammar, fast_mod.FAST_CALL_MAX_TOKENS)
                raw_free, _ = cli_a.complete(pr, "", 24)
                tool_p, args_p, _ = fast_mod.parse_fast_call(raw_g, list(nq.dates), nq.text)
                raw_probe.append({
                    "question": q_txt,
                    "raw_grammar": raw_g,
                    "raw_unconstrained": raw_free.strip(),
                    "parsed_tool": tool_p,
                    "parsed_args": args_p,
                    "emitted_any_digit_in_unconstrained": any(ch.isdigit() for ch in raw_free),
                })
        finally:
            _stop_server(p_a)

        # 2. Candidate q8_0 KV + C++ stop-strings on aug_dev (177) + robust (60)
        print("ARM B (q8_0 KV + C++ stop-strings): aug_dev (177) + robust (60)...", flush=True)
        p_b = _start_server(args.binary, str(model_p), args.port, args.threads, opt_flags)
        try:
            cli_b = LlamaClient(f"http://127.0.0.1:{args.port}", timeout=30.0, id_slot=0, cache_prompt=True)
            be_b = agent_backend.LlamaAgentModel(cli_b)
            aug_b = _eval_dataset(cli_b, be_b, aug_items, ref_day, optimized=True)
            rob_b = _eval_dataset(cli_b, be_b, rob_items, ref_day, optimized=True)
            aug_v21_per_b = _eval_dataset(cli_b, be_b, aug_v21_per_only, ref_day, optimized=True) if aug_v21_per_only else None
        finally:
            _stop_server(p_b)

    tel = sampler.summary()
    aug_ident = sum(a["raw"] == b["raw"] for a, b in zip(aug_a["records"], aug_b["records"]))
    rob_ident = sum(a["raw"] == b["raw"] for a, b in zip(rob_a["records"], rob_b["records"]))
    aug_call_same = aug_a["call_exact_n"] == aug_b["call_exact_n"]
    rob_call_same = rob_a["call_exact_n"] == rob_b["call_exact_n"]
    aug_a_corr = _rescore_records(aug_a["records"], aug_items_corr_gold)
    aug_b_corr = _rescore_records(aug_b["records"], aug_items_corr_gold)
    aug_v21_summary = None
    if aug_v21_per_b is not None:
        non_per_ok = sum(1 for r in aug_b["records"] if r["gold_tool"] != "pre_event_replay" and r["call_ok"])
        v21_ok = non_per_ok + aug_v21_per_b["call_exact_n"]
        aug_v21_summary = {
            "dataset": str(aug_v21_p),
            "dataset_sha256": run_manifest.sha256_file(aug_v21_p),
            "note": "aug_dev_v2.1 (unit-fixed regeneration: 163 non-pre_event_replay items byte-identical to aug_dev_v2 + 14 unit-fixed pre_event_replay items with 1/2/3/5 minutes <-> 60/120/180/300 s)",
            "n": len(aug_v21_items),
            "pre_event_replay_14_call_exact_n": aug_v21_per_b["call_exact_n"],
            "call_exact_n": v21_ok,
            "call_exact": round(v21_ok / max(1, len(aug_v21_items)), 4),
            "call_exact_wilson95": list(ev._wilson95(v21_ok, len(aug_v21_items))),
        }

    # 1. Write extended gate JSON + manifest
    gate_out = {
        "schema": "vehiclegpt.q8kv_extended_gate.v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model": str(model_p),
        "model_sha256": run_manifest.sha256_file(model_p),
        "before_flags": base_flags,
        "after_flags": opt_flags,
        "aug_dev_v2_corrected_177": {
            "before_call_exact_n": aug_a["call_exact_n"],
            "after_call_exact_n": aug_b["call_exact_n"],
            "n": aug_a["n"],
            "before_call_exact": aug_a["call_exact"],
            "after_call_exact": aug_b["call_exact"],
            "call_exact_unchanged": aug_call_same,
            "byte_identical_n": aug_ident,
            "before_p50_ms": aug_a["latency_p50_ms"],
            "after_p50_ms": aug_b["latency_p50_ms"],
            "before_p95_ms": aug_a["latency_p95_ms"],
            "after_p95_ms": aug_b["latency_p95_ms"],
            "after_p99_ms": aug_b["latency_p99_ms"],
            "after_max_ms": aug_b["latency_max_ms"],
            "after_under_2s_rate": aug_b["under_2s_rate"],
            "after_under_2s_wilson95": aug_b["under_2s_wilson95"],
            "before_arm_telemetry": aug_a["arm_telemetry"],
            "after_arm_telemetry": aug_b["arm_telemetry"],
        },
        "robust_60": {
            "before_call_exact_n": rob_a["call_exact_n"],
            "after_call_exact_n": rob_b["call_exact_n"],
            "n": rob_a["n"],
            "before_call_exact": rob_a["call_exact"],
            "after_call_exact": rob_b["call_exact"],
            "call_exact_unchanged": rob_call_same,
            "byte_identical_n": rob_ident,
            "before_p50_ms": rob_a["latency_p50_ms"],
            "after_p50_ms": rob_b["latency_p50_ms"],
            "before_p95_ms": rob_a["latency_p95_ms"],
            "after_p95_ms": rob_b["latency_p95_ms"],
            "after_p99_ms": rob_b["latency_p99_ms"],
            "after_max_ms": rob_b["latency_max_ms"],
            "after_under_2s_rate": rob_b["under_2s_rate"],
            "after_under_2s_wilson95": rob_b["under_2s_wilson95"],
            "before_arm_telemetry": rob_a["arm_telemetry"],
            "after_arm_telemetry": rob_b["arm_telemetry"],
        },
        "extended_gate_passed": bool(aug_call_same and rob_call_same and aug_ident == aug_a["n"] and rob_ident == rob_a["n"]),
        "pre_event_replay_10_phrasing_raw_probe": raw_probe,
        "telemetry": tel,
    }
    out_g = Path(args.out_gate)
    out_g.parent.mkdir(parents=True, exist_ok=True)
    out_g.write_text(json.dumps(gate_out, indent=2) + "\n", encoding="utf-8")
    run_manifest.write_manifest(
        out_g.with_name(out_g.stem + ".run-manifest.json"),
        harness_path=Path(__file__),
        binary_path=args.binary,
        model_path=model_p,
        grammar_path=ROOT / "demo" / "agent" / "fast_call.py",
        dataset_path=aug_p,
        repack=True,
        threads=args.threads,
        telemetry=tel,
        extra={"stage": "q8kv_extended_gate_aug177_robust60", "extended_gate_passed": gate_out["extended_gate_passed"]},
    )

    # 2. Write Task 7 corrected-gold aug_dev_v2 JSON + manifest
    aug_out = {
        "schema": "vehiclegpt.aug_dev_v2_corrected_gold.v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_name": model_p.name,
        "model_sha256": run_manifest.sha256_file(model_p),
        "dataset": str(aug_p),
        "dataset_sha256": run_manifest.sha256_file(aug_p),
        "dataset_note": "Original 177 aug_dev_v2 questions scored against raw gold (unit bug) and like-for-like corrected gold (window_s=min(3600, m*60) on 14 pre_event_replay items), plus aug_dev_v2.1 reported separately (diagnosed on this set).",
        "raw_gold_fp16_full": {
            "call_exact_n": aug_a["call_exact_n"], "n": aug_a["n"],
            "call_exact": aug_a["call_exact"], "call_exact_wilson95": aug_a["call_exact_wilson95"],
        },
        "corrected_gold_like_for_like_fp16_full": aug_a_corr,
        "corrected_gold_like_for_like_q8kv_stop": aug_b_corr,
        "aug_dev_v2_1_unit_fixed_regeneration": aug_v21_summary,
        "records_fp16_full": aug_a["records"],
        "records_q8kv_stop": aug_b["records"],
        "telemetry": tel,
    }
    out_a = Path(args.out_aug)
    out_a.parent.mkdir(parents=True, exist_ok=True)
    out_a.write_text(json.dumps(aug_out, indent=2) + "\n", encoding="utf-8")
    run_manifest.write_manifest(
        out_a.with_name(out_a.stem + ".run-manifest.json"),
        harness_path=Path(__file__),
        binary_path=args.binary,
        model_path=model_p,
        grammar_path=ROOT / "demo" / "agent" / "fast_call.py",
        dataset_path=aug_p,
        repack=True,
        threads=args.threads,
        telemetry=tel,
        extra={"stage": "task7_aug_dev_corrected_gold", "call_exact_raw": aug_a["call_exact"], "call_exact_corrected_like_for_like": aug_a_corr["call_exact"]},
    )

    # 3. Write clean script-generated warm-cache grammar overhead JSON + manifest
    diffs = [s["diff_ms"] for s in g_samples]
    gram_out = {
        "schema": "vehiclegpt.grammar_overhead_warm.v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "method": "pre_warmed_prompt_paired_predicted_ms_abba_on_minus_off",
        "n": len(g_samples),
        "p50_ms": _q(diffs, 0.50),
        "p95_ms": _q(diffs, 0.95),
        "mean_ms": round(sum(diffs) / max(1, len(diffs)), 2),
        "samples": g_samples,
        "telemetry": tel,
    }
    out_gr = Path(args.out_grammar)
    out_gr.parent.mkdir(parents=True, exist_ok=True)
    out_gr.write_text(json.dumps(gram_out, indent=2) + "\n", encoding="utf-8")
    run_manifest.write_manifest(
        out_gr.with_name(out_gr.stem + ".run-manifest.json"),
        harness_path=Path(__file__),
        binary_path=args.binary,
        model_path=model_p,
        grammar_path=ROOT / "demo" / "agent" / "fast_call.py",
        dataset_path=dev_p,
        repack=True,
        threads=args.threads,
        telemetry=tel,
        extra={"stage": "grammar_overhead_warm_capped", "p50_ms": gram_out["p50_ms"], "p95_ms": gram_out["p95_ms"]},
    )

    print(
        f"EXTENDED GATE DONE | aug177: {aug_a['call_exact_n']}->{aug_b['call_exact_n']}/{aug_a['n']} (ident={aug_ident}/{aug_a['n']}) "
        f"| robust60: {rob_a['call_exact_n']}->{rob_b['call_exact_n']}/{rob_a['n']} (ident={rob_ident}/{rob_a['n']}) "
        f"| passed={gate_out['extended_gate_passed']} | gram_p50={gram_out['p50_ms']}ms | cap={tel.get('canonical_cap_verified')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
