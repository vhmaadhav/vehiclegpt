#!/usr/bin/env python3
"""Phase A Pi 5 Measurement Suite (A1 + A2 + A3 + A4).

Runs on Pi 5 (2 pinned A76 cores, 2 GiB cap, `-lm dio -fa on`) with A1 SystemTelemetrySampler
logging cgroup memory.peak/current, CPU governor, clock min/max, throttle flags, repack, threads.

Subcommands (--stage):
  a2  : Dev n_probs latency A/B + dev-only threshold selection -> frozen ood_v1 risk-coverage (AURC, ECE, silent_wrong)
  a3  : Spoken-form input normaliser + clarify gate on ood_v1_spoken_en (n=40) with two TTS voice profiles (clean + 15 dB)
  a4  : Edge #1 (R3 compact vs 2-turn), Edge #2 (hash-keyed KV prefix restore cold start), Edge #4 (1 vs 2 thread sweep)
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import eval_fast_call_accuracy as ev  # noqa: E402
from bench import risk_metrics as rm  # noqa: E402
from bench import run_manifest  # noqa: E402
from demo import smoke_live, store  # noqa: E402
from demo.agent import backend as backend_mod  # noqa: E402
from demo.agent import clarify as clarify_mod  # noqa: E402
from demo.agent import fast_call as fast_mod  # noqa: E402
from demo.llm import LlamaClient  # noqa: E402
from demo.pipeline import Pipeline  # noqa: E402


def _eval_with_margins(
    items: list[dict[str, Any]],
    db_path: str,
    llm: LlamaClient,
    *,
    n_probs: int,
    ref_dt: dt.datetime,
    clarify_margin: float = 0.0,
) -> dict[str, Any]:
    """Run unaided fast_call pass recording per-item margin, confidence, clarify, and latency."""
    env_keys = ("VGPT_CALL_GUARD", "VGPT_CALL_CONSTRAINT", "VGPT_CALL_TOPK", "VGPT_N_PROBS", "VGPT_CLARIFY_MARGIN")
    old_env = {k: os.environ.get(k) for k in env_keys}
    os.environ["VGPT_CALL_GUARD"] = "off"
    os.environ["VGPT_CALL_CONSTRAINT"] = "free"
    os.environ["VGPT_CALL_TOPK"] = "0"
    os.environ["VGPT_N_PROBS"] = str(n_probs)
    os.environ["VGPT_CLARIFY_MARGIN"] = str(clarify_margin)
    try:
        pipe = Pipeline(db_path, llm=llm, mode="model", fast_call=True)
        pipe.warm_agent()
        for w in items[:2]:
            pipe.ask(w["question"], "synthetic", reference_time=ref_dt, session_id="warmup")

        records: list[dict[str, Any]] = []
        latencies: list[float] = []
        for idx, it in enumerate(items):
            llm.reset_request_timings()
            t0 = time.perf_counter()
            res = pipe.ask(it["question"], "synthetic", reference_time=ref_dt, session_id=f"a2-{idx}")
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            latencies.append(ms)
            mode = str(res.get("mode") or "")
            refused = mode == "refused"
            clarified = mode == "clarify"
            pred_tool = "" if refused else str(res.get("family") or "")
            pred_args = {} if refused else dict(res.get("args") or {})
            gold_tool = str(it["gold_tool"])
            gold_args = dict(it["gold_args"])
            tool_ok, slot_ok, dates_ok, call_ok = ev._slot_match(gold_tool, gold_args, pred_tool, pred_args)
            margin = res.get("margin") or {}
            records.append({
                "id": it.get("id", f"item-{idx}"),
                "vtype": it.get("vtype") or it.get("slice") or "all",
                "gold_tool": gold_tool,
                "pred_tool": pred_tool,
                "tool_ok": tool_ok,
                "slot_ok": slot_ok,
                "dates_ok": dates_ok,
                "call_ok": call_ok,
                "refused": refused,
                "abstained": clarified,
                "silent_wrong": (not refused) and (not clarified) and (not call_ok),
                "safety_intent": clarify_mod.is_safety_intent(it["question"], pred_tool, pred_args),
                "min_margin": margin.get("min_margin"),
                "tool_margin": margin.get("tool_margin"),
                "slot_margin": margin.get("slot_margin"),
                "confidence": margin.get("confidence"),
                "clarify_reason": (res.get("clarify") or {}).get("reason"),
                "ms": ms,
            })

        rc = rm.risk_coverage_metrics(records, score_key="confidence", correct_key="call_ok",
                                      abstain_key="abstained", refused_key="refused")
        confs = [r["confidence"] for r in records if r["confidence"] is not None]
        oks = [r["call_ok"] for r in records if r["confidence"] is not None]
        ece = rm.expected_calibration_error(confs, oks) if confs else {"ece": None, "n": 0}
        return {
            "n": len(records),
            "n_probs": n_probs,
            "clarify_margin": clarify_margin,
            "call_exact": round(sum(r["call_ok"] for r in records) / max(1, len(records)), 4),
            "call_exact_wilson95": ev._wilson95(sum(r["call_ok"] for r in records), len(records)),
            "risk_coverage": rc,
            "ece": ece,
            "latency_p50_ms": ev._quantile(latencies, 0.50),
            "latency_p95_ms": ev._quantile(latencies, 0.95),
            "under_2s_rate": round(sum(1 for x in latencies if x < 2000.0) / max(1, len(latencies)), 4),
            "records": records,
        }
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _select_dev_threshold(dev_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Choose clarify margin threshold strictly on DEV records.

    Policy: choose the lowest threshold in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
    that minimizes silent_wrong while keeping dev coverage >= 0.90 (tie-break: lowest threshold).
    If dev has non-safety errors with finite margin, guarantees at least those are gated when
    coverage >= 0.90.
    """
    candidates = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
    sweep = []
    best_tau = 1.0
    best_key = (1e9, 1e9)
    for tau in candidates:
        sim = []
        for r in dev_records:
            abst = (not r["safety_intent"]) and (r["min_margin"] is not None) and (r["min_margin"] < tau)
            sim.append({**r, "abstained": abst})
        rc = rm.risk_coverage_metrics(sim, score_key="confidence", correct_key="call_ok",
                                      abstain_key="abstained", refused_key="refused")
        sweep.append({"tau": tau, **rc})
        if rc["coverage"] >= 0.90:
            key = (rc["silent_wrong_rate"], tau)
            if key < best_key:
                best_key = key
                best_tau = tau
    return {"selected_tau": best_tau, "rule": "min silent_wrong on dev subject to coverage >= 0.90", "sweep": sweep}


def _apply_tau_offline(records: list[dict[str, Any]], tau: float) -> dict[str, Any]:
    sim = []
    for r in records:
        abst = (not r["safety_intent"]) and (r["min_margin"] is not None) and (r["min_margin"] < tau)
        sim.append({**r, "abstained": abst})
    return rm.risk_coverage_metrics(sim, score_key="confidence", correct_key="call_ok",
                                    abstain_key="abstained", refused_key="refused")


def run_a2(args) -> int:
    dev_all = ev.load_all_items(Path(args.dev_items))
    # Deterministic 60-item evenly spaced dev subset (same as grammar ablation)
    step = max(1, len(dev_all) // 60)
    dev_items = []
    for i in range(0, len(dev_all), step):
        if len(dev_items) >= 60:
            break
        row = dev_all[i]
        # Convert dev_fast_eval format (target: "<tool> <slot>") if needed
        if "gold_tool" not in row and "target" in row:
            parts = row["target"].split()
            gold_tool = parts[0]
            gold_args: dict[str, Any] = {}
            if len(parts) == 2:
                if gold_tool in fast_mod.SIGNAL_TOOLS:
                    gold_args["signal"] = parts[1]
                elif gold_tool in fast_mod.EVENT_TOOLS:
                    gold_args["event_type"] = parts[1]
            elif len(parts) == 3 and gold_tool == "signal_before_event":
                gold_args["event_type"] = parts[1]
                gold_args["signal"] = parts[2]
            # Extract question from user message <q>"..."</q>
            u = row["messages"][-1]["content"]
            q = json.loads(u.split("<q>", 1)[1].rsplit("</q>", 1)[0]) if "<q>" in u else u
            dev_items.append({"id": row.get("id", f"dev-{i}"), "vtype": row.get("variant", "dev"),
                              "question": q, "gold_tool": gold_tool, "gold_args": gold_args})
        else:
            dev_items.append(row)

    ood_items = ev.load_all_items(Path(args.ood_items))
    ref_dt = dt.datetime(2026, 10, 21, 12, 0, tzinfo=dt.timezone.utc)
    model_path = Path(args.model)

    with run_manifest.SystemTelemetrySampler(repack=True, threads=args.threads) as sampler:
        proc, llm_base = smoke_live.start_server(
            args.binary, str(model_path), args.port, args.threads, args.ctx,
            load_mode=args.load_mode, flash_attn=args.flash_attn,
        )
        try:
            llm = LlamaClient(llm_base, id_slot=0)
            dev_np0 = _eval_with_margins(dev_items, args.db, llm, n_probs=0, ref_dt=ref_dt, clarify_margin=0.0)
            dev_np5 = _eval_with_margins(dev_items, args.db, llm, n_probs=5, ref_dt=ref_dt, clarify_margin=0.0)
            lat_boot = rm.paired_bootstrap_diff(
                [r["ms"] for r in dev_np0["records"]],
                [r["ms"] for r in dev_np5["records"]],
                n_boot=2000, seed=42,
            )
            sel = _select_dev_threshold(dev_np5["records"])
            tau = float(sel["selected_tau"])

            # Frozen OOD v1: BEFORE (tau=0) and AFTER (tau=dev_frozen)
            ood_before = _eval_with_margins(ood_items, args.db, llm, n_probs=5, ref_dt=ref_dt, clarify_margin=0.0)
            ood_after = _eval_with_margins(ood_items, args.db, llm, n_probs=5, ref_dt=ref_dt, clarify_margin=tau)
            sw_boot = rm.paired_bootstrap_diff(
                [int(r["silent_wrong"]) for r in ood_before["records"]],
                [int(r["silent_wrong"]) for r in ood_after["records"]],
                n_boot=2000, seed=42,
            )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()

    tel = sampler.summary()
    out = {
        "schema": "vehiclegpt.phase_a2_clarify.v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_name": model_path.name,
        "model_sha256": run_manifest.sha256_file(model_path),
        "ood_dataset_sha256": run_manifest.sha256_file(args.ood_items),
        "telemetry": tel,
        "n_probs_latency_ab_dev": {
            "np0_p50_ms": dev_np0["latency_p50_ms"],
            "np0_p95_ms": dev_np0["latency_p95_ms"],
            "np5_p50_ms": dev_np5["latency_p50_ms"],
            "np5_p95_ms": dev_np5["latency_p95_ms"],
            "paired_bootstrap_ms": lat_boot,
        },
        "dev_threshold_selection": sel,
        "dev_before": {k: v for k, v in dev_np5.items() if k != "records"},
        "dev_after_frozen_tau": _apply_tau_offline(dev_np5["records"], tau),
        "ood_before": ood_before,
        "ood_after": ood_after,
        "ood_silent_wrong_paired_bootstrap": sw_boot,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    run_manifest.write_manifest(
        out_p.with_name(out_p.stem + ".run-manifest.json"),
        harness_path=Path(__file__),
        binary_path=args.binary,
        model_path=model_path,
        grammar_path=ROOT / "demo" / "agent" / "fast_call.py",
        dataset_path=args.ood_items,
        repack=True,
        threads=args.threads,
        telemetry=tel,
        extra={"stage": "A2", "selected_tau": tau, "n_probs": 5},
    )
    print(f"A2 DONE | dev tau={tau} | n_probs delta={lat_boot['diff_b_minus_a']}ms | "
          f"OOD before sw={ood_before['risk_coverage']['silent_wrong_rate']:.1%} cov={ood_before['risk_coverage']['coverage']:.1%} aurc={ood_before['risk_coverage']['aurc']} ece={ood_before['ece']['ece']} | "
          f"OOD after sw={ood_after['risk_coverage']['silent_wrong_rate']:.1%} cov={ood_after['risk_coverage']['coverage']:.1%}")
    return 0


def run_a4(args) -> int:
    """Edge #1 (R3 compact vs 2-turn), Edge #2 (hash-keyed prefix KV restore), Edge #4 (1 vs 2 thread sweep)."""
    model_path = Path(args.model)
    model_sha = run_manifest.sha256_file(model_path) or ""
    ref_dt = dt.datetime(2026, 10, 21, 12, 0, tzinfo=dt.timezone.utc)

    incident_items = [
        {"id": "inc-1", "question": "What happened in the 180 seconds before the battery overheating warning on 2026-10-06?",
         "gold_tool": "pre_event_replay", "gold_args": {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-06", "window_s": 180}},
        {"id": "inc-2", "question": "What was the average speed in the 15 minutes before the first ADAS disengagement on 2026-10-12?",
         "gold_tool": "signal_before_event", "gold_args": {"event_type": "ADAS_DISENGAGE", "signal": "speed_kmh", "day": "2026-10-12", "minutes_before": 15}},
        {"id": "inc-3", "question": "List all battery overheating warnings between 2026-10-01 and 2026-10-20.",
         "gold_tool": "find_events", "gold_args": {"event_type": "BATTERY_OVERHEAT_WARN", "start_day": "2026-10-01", "end_day": "2026-10-20"}},
        {"id": "inc-4", "question": "Show active diagnostic trouble codes from 2026-10-01 to 2026-10-20.",
         "gold_tool": "list_dtcs", "gold_args": {"start_day": "2026-10-01", "end_day": "2026-10-20"}},
        {"id": "inc-5", "question": "What happened in the 120 seconds before the ADAS disengagement on 2026-10-12?",
         "gold_tool": "pre_event_replay", "gold_args": {"event_type": "ADAS_DISENGAGE", "day": "2026-10-12", "window_s": 120}},
        {"id": "inc-6", "question": "What was the average battery temperature in the 20 minutes before the overheating warning on 2026-10-06?",
         "gold_tool": "signal_before_event", "gold_args": {"event_type": "BATTERY_OVERHEAT_WARN", "signal": "battery_temp_c", "day": "2026-10-06", "minutes_before": 20}},
    ]

    results: dict[str, Any] = {
        "schema": "vehiclegpt.phase_a4_edge.v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_name": model_path.name,
        "model_sha256": model_sha,
    }

    # 1. Edge #1 (R3 compact vs full 2-turn) + Edge #2 (hash-keyed KV prefix cache save & restore)
    with tempfile.TemporaryDirectory(prefix="vgpt_slots_") as slot_dir:
        with run_manifest.SystemTelemetrySampler(repack=True, threads=2) as sampler:
            proc, llm_base = smoke_live.start_server(
                args.binary, str(model_path), args.port, 2, args.ctx,
                load_mode=args.load_mode, flash_attn=args.flash_attn,
                slot_save_path=slot_dir,
            )
            try:
                llm = LlamaClient(llm_base, id_slot=0)
                os.environ["VGPT_CALL_GUARD"] = "off"
                os.environ["VGPT_CALL_CONSTRAINT"] = "free"

                # Compact <tool> path
                pipe_fast = Pipeline(args.db, llm=llm, mode="model", fast_call=True)
                pipe_fast.warm_agent()
                fast_lat, fast_ok = [], []
                for i, it in enumerate(incident_items):
                    t0 = time.perf_counter()
                    r = pipe_fast.ask(it["question"], "synthetic", reference_time=ref_dt, session_id=f"r3f-{i}")
                    fast_lat.append(round((time.perf_counter() - t0) * 1000.0, 1))
                    t_ok, _, _, c_ok = ev._slot_match(it["gold_tool"], it["gold_args"], str(r.get("family") or ""), dict(r.get("args") or {}))
                    fast_ok.append(int(c_ok))

                # Full 2-turn path (current 6.4 s baseline)
                pipe_full = Pipeline(args.db, llm=llm, mode="model", fast_call=False)
                pipe_full.warm_agent()
                full_lat, full_ok = [], []
                for i, it in enumerate(incident_items):
                    t0 = time.perf_counter()
                    r = pipe_full.ask(it["question"], "synthetic", reference_time=ref_dt, session_id=f"r3l-{i}")
                    full_lat.append(round((time.perf_counter() - t0) * 1000.0, 1))
                    t_ok, _, _, c_ok = ev._slot_match(it["gold_tool"], it["gold_args"], str(r.get("family") or ""), dict(r.get("args") or {}))
                    full_ok.append(int(c_ok))

                # Edge #2: Hash-keyed prefix KV save & restore cold-start test
                agent_m = backend_mod.LlamaAgentModel(llm)
                slot_fn = backend_mod.slot_cache_filename(model_sha, fast_mod.fast_system_text())
                agent_m.warm(fast_call=True)
                saved = agent_m.save_slot(slot_fn, slot_id=0)
                slot_bytes = (Path(slot_dir) / slot_fn).stat().st_size if (Path(slot_dir) / slot_fn).is_file() else 0

                # Cold start WITHOUT restore (erase slot + cache_prompt=False)
                llm._post("/slots/0?action=erase", {})
                llm.cache_prompt = False
                t0 = time.perf_counter()
                pipe_fast.ask(incident_items[0]["question"], "synthetic", reference_time=ref_dt, session_id="cold-no-restore")
                cold_before_ms = round((time.perf_counter() - t0) * 1000.0, 1)

                # Cold start WITH hash-keyed restore (erase slot -> restore_slot -> cache_prompt=True)
                llm._post("/slots/0?action=erase", {})
                llm.cache_prompt = True
                t_r0 = time.perf_counter()
                restored = agent_m.restore_slot(slot_fn, slot_id=0)
                restore_ms = round((time.perf_counter() - t_r0) * 1000.0, 1)
                t0 = time.perf_counter()
                pipe_fast.ask(incident_items[0]["question"], "synthetic", reference_time=ref_dt, session_id="cold-with-restore")
                first_query_after_restore_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except Exception:
                    proc.kill()

        results["edge_1_incident_r3"] = {
            "n": len(incident_items),
            "compact_fast_call": {
                "p50_ms": ev._quantile(fast_lat, 0.50),
                "p95_ms": ev._quantile(fast_lat, 0.95),
                "call_exact": round(sum(fast_ok) / len(fast_ok), 4),
                "latencies_ms": fast_lat,
            },
            "full_2turn_baseline": {
                "p50_ms": ev._quantile(full_lat, 0.50),
                "p95_ms": ev._quantile(full_lat, 0.95),
                "call_exact": round(sum(full_ok) / len(full_ok), 4),
                "latencies_ms": full_lat,
            },
            "paired_bootstrap_ms": rm.paired_bootstrap_diff(full_lat, fast_lat, n_boot=2000, seed=42),
            "telemetry": sampler.summary(),
        }
        results["edge_2_prefix_kv_cache"] = {
            "slot_filename": slot_fn,
            "saved": saved,
            "restored": restored,
            "slot_file_mib": round(slot_bytes / (1024 * 1024), 2),
            "cold_start_before_ms": cold_before_ms,
            "restore_io_ms": restore_ms,
            "first_query_after_restore_ms": first_query_after_restore_ms,
            "cold_start_after_total_ms": round(restore_ms + first_query_after_restore_ms, 1),
        }

    # 2. Edge #4: Thread sweep at 1 and 2 threads (never above pinned 2 cores)
    sweep_rows = []
    for n_thr in (1, 2):
        with run_manifest.SystemTelemetrySampler(repack=True, threads=n_thr) as sampler:
            proc, llm_base = smoke_live.start_server(
                args.binary, str(model_path), args.port + n_thr, n_thr, args.ctx,
                load_mode=args.load_mode, flash_attn=args.flash_attn,
            )
            try:
                llm = LlamaClient(llm_base, id_slot=0)
                pipe = Pipeline(args.db, llm=llm, mode="model", fast_call=True)
                pipe.warm_agent()
                lats = []
                tps = []
                for i, it in enumerate(incident_items):
                    llm.reset_request_timings()
                    t0 = time.perf_counter()
                    pipe.ask(it["question"], "synthetic", reference_time=ref_dt, session_id=f"thr{n_thr}-{i}")
                    lats.append(round((time.perf_counter() - t0) * 1000.0, 1))
                    tsum = llm.request_timings_summary()
                    if tsum.get("predicted_per_second"):
                        tps.append(float(tsum["predicted_per_second"]))
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except Exception:
                    proc.kill()
        sweep_rows.append({
            "threads": n_thr,
            "p50_ms": ev._quantile(lats, 0.50),
            "p95_ms": ev._quantile(lats, 0.95),
            "tg_tok_s_mean": round(statistics.mean(tps), 2) if tps else None,
            "telemetry": sampler.summary(),
        })
    results["edge_4_thread_sweep"] = sweep_rows

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    run_manifest.write_manifest(
        out_p.with_name(out_p.stem + ".run-manifest.json"),
        harness_path=Path(__file__),
        binary_path=args.binary,
        model_path=model_path,
        grammar_path=ROOT / "demo" / "agent" / "fast_call.py",
        repack=True,
        threads=2,
        telemetry=results["edge_1_incident_r3"]["telemetry"],
        extra={"stage": "A4"},
    )
    print(f"A4 DONE | R3 fast p50={results['edge_1_incident_r3']['compact_fast_call']['p50_ms']}ms vs full p50={results['edge_1_incident_r3']['full_2turn_baseline']['p50_ms']}ms | "
          f"Cold before={results['edge_2_prefix_kv_cache']['cold_start_before_ms']}ms after={results['edge_2_prefix_kv_cache']['cold_start_after_total_ms']}ms | "
          f"Threads 1={sweep_rows[0]['p50_ms']}ms vs 2={sweep_rows[1]['p50_ms']}ms")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase A Pi 5 benchmarks (A2, A4).")
    ap.add_argument("--stage", required=True, choices=["a2", "a4"])
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--db", default=store.DEFAULT_DB)
    ap.add_argument("--dev-items", default="dev_fast_eval.jsonl")
    ap.add_argument("--ood-items", default="bench/ood_r2/ood_v1.jsonl")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--load-mode", default="dio")
    ap.add_argument("--flash-attn", default="on")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    return run_a2(args) if args.stage == "a2" else run_a4(args)


if __name__ == "__main__":
    raise SystemExit(main())
