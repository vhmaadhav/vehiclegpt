#!/usr/bin/env python3
"""Phase B4 (Edge #3): Q4_0 repack trade-off inside 2 GiB / 0-swap cgroup on Pi 5.

Measures cgroup `memory.peak`, `memory.current`, `p50/p95`, and `tok/s` with repack ON (default)
vs repack OFF (`--no-repack` / `-nr`), logging governor, clock min/median/max, and throttle flags.
Run inside:
  systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 -p AllowedCPUs=2-3 \
    python3 -m bench.eval_b4_repack --binary ... --model ... --out results/pi5/phase_b/b4_repack_tradeoff.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics
import sys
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
from demo.llm import LlamaClient  # noqa: E402
from demo.pipeline import Pipeline  # noqa: E402


def _run_one(
    *,
    binary: str,
    model_path: Path,
    db_path: str,
    port: int,
    threads: int,
    ctx: int,
    load_mode: str,
    flash_attn: str,
    repack: bool,
    questions: list[str],
) -> dict[str, Any]:
    extra = [] if repack else ["--no-repack"]
    ref_dt = dt.datetime(2026, 10, 21, 12, 0, tzinfo=dt.timezone.utc)
    with run_manifest.SystemTelemetrySampler(repack=repack, threads=threads) as sampler:
        proc, llm_base = smoke_live.start_server(
            binary, str(model_path), port, threads, ctx,
            load_mode=load_mode, flash_attn=flash_attn,
            extra_args=extra if hasattr(smoke_live, "start_server") else None,
        )
        try:
            llm = LlamaClient(llm_base, id_slot=0)
            os.environ["VGPT_CALL_GUARD"] = "off"
            os.environ["VGPT_CALL_CONSTRAINT"] = "free"
            pipe = Pipeline(db_path, llm=llm, mode="model", fast_call=True)
            pipe.warm_agent()
            lats, tps = [], []
            for i, q in enumerate(questions):
                llm.reset_request_timings()
                t0 = time.perf_counter()
                pipe.ask(q, "synthetic", reference_time=ref_dt, session_id=f"b4-{repack}-{i}")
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
    return {
        "repack": repack,
        "n": len(questions),
        "p50_ms": ev._quantile(lats, 0.50),
        "p95_ms": ev._quantile(lats, 0.95),
        "tg_tok_s_mean": round(statistics.mean(tps), 2) if tps else None,
        "latencies_ms": lats,
        "telemetry": sampler.summary(),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase B4 Q4_0 repack ON vs OFF trade-off.")
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--db", default=store.DEFAULT_DB)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--load-mode", default="dio")
    ap.add_argument("--flash-attn", default="on")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    questions = [
        "What was the daily average battery temperature between 2026-10-03 and 2026-10-07?",
        "Show the daily average speed between 2026-10-01 and 2026-10-05.",
        "When did range show the largest drop between 2026-10-01 and 2026-10-15?",
        "Show all battery overheating warnings between 2026-10-01 and 2026-10-20.",
        "Compare energy consumption between city and highway driving from 2026-10-03 to 2026-10-12.",
        "Why did my range drop between 2026-10-01 and 2026-10-20?",
        "What happened in the 180 seconds before the battery overheating warning on 2026-10-06?",
        "Show active diagnostic trouble codes from 2026-10-01 to 2026-10-20.",
        "Summarize highway and urban trips from 2026-10-01 to 2026-10-20.",
        "Show detected anomalies from 2026-10-01 to 2026-10-20.",
    ]
    model_path = Path(args.model)
    r_on = _run_one(binary=args.binary, model_path=model_path, db_path=args.db, port=args.port,
                    threads=args.threads, ctx=args.ctx, load_mode=args.load_mode, flash_attn=args.flash_attn,
                    repack=True, questions=questions)
    r_off = _run_one(binary=args.binary, model_path=model_path, db_path=args.db, port=args.port + 1,
                     threads=args.threads, ctx=args.ctx, load_mode=args.load_mode, flash_attn=args.flash_attn,
                     repack=False, questions=questions)

    out = {
        "schema": "vehiclegpt.phase_b4_repack.v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_name": model_path.name,
        "model_sha256": run_manifest.sha256_file(model_path),
        "repack_on": r_on,
        "repack_off": r_off,
        "paired_bootstrap_ms": rm.paired_bootstrap_diff(r_on["latencies_ms"], r_off["latencies_ms"], n_boot=2000, seed=42),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    run_manifest.write_manifest(
        out_p.with_name(out_p.stem + ".run-manifest.json"),
        harness_path=Path(__file__),
        binary_path=args.binary,
        model_path=model_path,
        repack=False,
        threads=args.threads,
        telemetry=r_off["telemetry"],
        extra={"stage": "B4"},
    )
    print(f"B4 DONE | ON peak={r_on['telemetry']['memory_peak_mib']}MiB p50={r_on['p50_ms']}ms "
          f"| OFF peak={r_off['telemetry']['memory_peak_mib']}MiB p50={r_off['p50_ms']}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
