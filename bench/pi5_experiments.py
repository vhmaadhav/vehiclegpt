"""Pi 5 retune experiments behind results/pi5/retune. Run on the Pi from the repo root:

  CAP python3 -m bench.pi5_experiments grid --binary BIN --model SHIP --out OUT/fa_kv_grid.json
  CAP python3 -m bench.pi5_experiments v4 --binary BIN --model V4 --audit AUDIT --out OUT/v4_fa.json
  python3 -m bench.pi5_experiments bench --binary LLAMA_BENCH --model M1 --model M2 --out OUT

CAP is bench.pi5_ops.CAP (2 GiB, no swap, cores 2-3); `bench` applies it itself. `--dry-run`
prints the command lines and starts nothing. The voice stage-timing run (results/pi5/voice_stages)
is not reproduced here: it needed private sherpa-onnx builders from other bench modules.
"""

import argparse
import datetime as dt
import subprocess
import sys
import tempfile
from pathlib import Path

from bench import eval_fast_call_accuracy as ev
from bench import run_manifest
from bench.eval_v4_pi5_q4 import format_chat_prompt
from bench.pi5_ops import (
    HOST,
    Json,
    bench_cmd,
    complete,
    flags,
    loads,
    pct,
    serve,
    server_cmd,
    write_result,
)
from demo.llm import LlamaClient
from demo.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
GRID = (("on", "q8_0"), ("on", "f16"), ("off", "q8_0"), ("off", "f16"))  # fa x KV cache type
GRID_PORT, V4_PORT, SLOT = 18991, 18981, "vgpt_fast_prefix.bin"
DEV_ITEMS, DB = ROOT / "bench/dev_items_v1.jsonl", str(ROOT / "demo/data/vehicle_demo.sqlite")
REF = dt.datetime(2026, 10, 21)  # the demo store's "today"


class Args(argparse.Namespace):
    exp: str = ""
    binary: str = ""
    model: list[str] = []  # argparse copies this default before appending
    audit: str = ""
    out: str = ""
    dry_run: bool = False


def grid_cmd(a: Args, fa: str, kv: str, slot_dir: str) -> list[str]:
    extra = [*flags(fa, kv_q8=kv == "q8_0"), "--slot-save-path", slot_dir]
    return server_cmd(a.binary, a.model[0], GRID_PORT, extra)


def v4_cmd(a: Args, fa: str) -> list[str]:
    return server_cmd(a.binary, a.model[0], V4_PORT, flags(fa, ctx=1024, batch=False))


def commands(a: Args) -> list[list[str]]:
    if a.exp == "grid":
        return [grid_cmd(a, fa, kv, "<slot-dir>") for fa, kv in GRID]
    if a.exp == "v4":
        return [v4_cmd(a, fa) for fa in ("on", "off")]
    return [bench_cmd(a.binary, m) for m in a.model]


def grid_cell(a: Args, fa: str, kv: str) -> dict[str, object]:
    """Boot once to warm and save the prefix KV, reboot, restore it, then run the 300 dev items."""
    cell: dict[str, object] = {"cell": f"fa_{fa}__kv_{kv}", "fa": fa, "kv": kv}
    url = f"http://{HOST}:{GRID_PORT}"
    with tempfile.TemporaryDirectory() as slot_dir:
        cmd = grid_cmd(a, fa, kv, slot_dir)
        try:
            with serve(cmd, GRID_PORT):
                _ = Pipeline(DB, LlamaClient(url), mode="model", fast_call=True).warm_agent(
                    slot_file=SLOT
                )
        except RuntimeError as exc:  # e.g. a quantized V cache without flash attention
            return cell | {"status": "infeasible", "error": str(exc)}
        with (
            serve(cmd, GRID_PORT),
            run_manifest.SystemTelemetrySampler(repack=True, threads=2) as tel,
        ):
            pipe = Pipeline(DB, LlamaClient(url), mode="model", fast_call=True)
            restored = pipe.warm_agent(slot_file=SLOT)
            items = ev.load_all_items(DEV_ITEMS)
            summary = ev.run_pass(
                items, DB, LlamaClient(url), fast_call=True, unaided=False, ref_dt=REF
            )
    return cell | {
        "status": "ok",
        "prefix_restored": restored,
        "summary": summary,
        "telemetry": tel.summary(),
    }


def messages(row: Json) -> list[dict[str, str]]:
    msgs = row.get("messages") if isinstance(row, dict) else None
    turns = msgs if isinstance(msgs, list) else []
    return [{k: str(v) for k, v in m.items()} for m in turns if isinstance(m, dict)]


def v4_arm(a: Args, fa: str, rows: list[Json]) -> dict[str, object]:
    """2 discarded warm-up requests, then every audit row in file order; exact = line == target."""
    prompts = [format_chat_prompt(messages(r), family="qwen3") for r in rows]
    with (
        serve(v4_cmd(a, fa), V4_PORT),
        run_manifest.SystemTelemetrySampler(repack=True, threads=2) as tel,
    ):
        _ = [complete(V4_PORT, p) for p in prompts[:2]]
        out = [complete(V4_PORT, p) for p in prompts]
    golds = [str(r.get("target") or "").strip() if isinstance(r, dict) else "" for r in rows]
    walls, exact = [w for _, w in out], [pred == g for (pred, _), g in zip(out, golds, strict=True)]
    summary = {f"p{q}": pct(walls, q / 100) for q in (50, 95, 99)} | {
        "max": max(walls, default=None)
    }
    recs = [{"pred": p, "exact": e, "wall_ms": w} for (p, w), e in zip(out, exact, strict=True)]
    return {
        "fa": fa,
        "n": len(out),
        "exact_n": sum(exact),
        "wall_ms": summary,
        "telemetry": tel.summary(),
        "records": recs,
    }


def run(a: Args) -> dict[str, object]:
    if a.exp == "grid":
        return {
            "schema": "vehiclegpt.pi5_retune_fa_kv_grid.v2",
            "cells": [grid_cell(a, fa, kv) for fa, kv in GRID],
        }
    rows = [
        loads(ln) for ln in Path(a.audit).read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    arms = [v4_arm(a, fa, rows) for fa in ("on", "off")]
    return {"schema": "vehiclegpt.pi5_v4_fa_latency.v2", "audit": a.audit, "arms": arms}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    _ = ap.add_argument("exp", choices=("grid", "v4", "bench"))
    _ = ap.add_argument("--binary", required=True)
    _ = ap.add_argument("--model", action="append", required=True)
    _ = ap.add_argument("--out", required=True)
    _ = ap.add_argument("--audit")
    _ = ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv, namespace=Args())
    if a.dry_run:
        _ = sys.stdout.write("".join(" ".join(c) + "\n" for c in commands(a)))
        return 0
    if a.exp == "bench":
        for m, cmd in zip(a.model, commands(a), strict=True):
            out = Path(a.out) / f"llama_bench_{Path(m).stem}"  # .json gets stdout, .err stderr
            with open(f"{out}.json", "wb") as fh, open(f"{out}.err", "wb") as eh:
                _ = subprocess.run(cmd, stdout=fh, stderr=eh, check=False)
        return 0
    dataset = DEV_ITEMS if a.exp == "grid" else Path(a.audit)
    manifest = run_manifest.build_manifest(
        harness_path=Path(__file__),
        binary_path=a.binary,
        model_path=a.model[0],
        grammar_path=ROOT / "demo/agent/fast_call.py",
        dataset_path=dataset,
        repack=True,
        threads=2,
        extra={"stage": f"pi5_{a.exp}"},
    )
    payload = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "model": a.model[0]}
    write_result(Path(a.out), payload | run(a), manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
