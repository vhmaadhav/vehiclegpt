#!/usr/bin/env python3
"""Evaluate VehicleGPT on an adjudicated Human Gold CSV (Round 2).

Pure Python stdlib. Computes:
  - Pre-adjudication inter-annotator Cohen's kappa (tool_family + status)
  - Zero-leakage verification against data/queries.jsonl, data/stress_100.jsonl, data/why_queries.jsonl
  - End-to-end tool-family accuracy (answerable rows), signal/event exact match,
    refusal True Refusal Rate (TRR) & False Refusal Rate (FRR), NumberAudit pass rate,
    optional CEL verification pass rate, and latency p50/p95.

Usage:
  python3 gold/eval_gold.py gold/gold_200_adjudicated.csv --no-llm --out results/gold/rules.json
  python3 gold/eval_gold.py gold/gold_200_adjudicated.csv --binary /path/to/llama-server \
      --model /path/to/MiniCPM5-1B-Q4_K_M.gguf --qsig --cel \
      --out results/gold/q4km.json --summary results/gold/SUMMARY.md
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

GOLD_DIR = Path(__file__).resolve().parent
REPO_ROOT = GOLD_DIR.parent
for p in (str(REPO_ROOT), str(GOLD_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import kappa  # noqa: E402
import prepare_blind_sheets as pbs  # noqa: E402
from demo import llm as llmlib  # noqa: E402
from demo import pipeline, smoke_live, store  # noqa: E402
from demo.tests import helpers  # noqa: E402

REFUSAL_STATUSES = {"unsupported", "ambiguous", "outside_retention", "signal_unavailable", "signal_unreliable"}


def _parse_ref_time(val: str) -> dt.datetime | None:
    if not val:
        return None
    s = val.strip().replace("Z", "+00:00")
    parsed = dt.datetime.fromisoformat(s)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(s[idx], 1)


def evaluate_gold_csv(
    csv_path: Path,
    pipe: pipeline.Pipeline,
    *,
    allow_small: bool = False,
) -> dict:
    fields, rows = pbs.read_csv_rows(csv_path)
    if not rows:
        raise kappa.ScoreError(f"{csv_path}: no rows")

    # 1. Leakage check
    bench_qs = pbs.load_benchmark_questions(REPO_ROOT)
    leaks = []
    for r in rows:
        norm = pbs.normalize_question(r["question_text"])
        if norm in bench_qs:
            leaks.append({"question_id": r["question_id"], "overlap": bench_qs[norm]})

    # 2. Pre-adjudication Cohen's kappa (if both reviewer columns populated)
    kappa_info = None
    if "reviewer_1_label" in fields and "reviewer_2_label" in fields:
        l1, l2 = kappa.load_labels(csv_path, pbs.ROUND2_LABELS, allow_small=allow_small)
        k_val, p_o, p_e = kappa.cohens_kappa(l1, l2)
        kappa_info = {
            "tool_family_kappa": round(k_val, 4),
            "observed_agreement": round(p_o, 4),
            "expected_agreement": round(p_e, 4),
        }

    # 3. Run Pipeline on every adjudicated row
    n_ans = 0
    ans_tool_ok = 0
    ans_sig_checked = 0
    ans_sig_ok = 0
    n_refusal = 0
    true_refusal = 0
    false_refusal = 0
    num_audit_ok = 0
    cel_checked = 0
    cel_ok = 0
    latencies: list[float] = []
    by_family: dict[str, Counter[str]] = {}
    results = []

    for r in rows:
        qid = r["question_id"]
        veh = r.get("vehicle") or "synthetic"
        ref_dt = _parse_ref_time(r.get("reference_time", ""))
        gold_fam = r.get("tool_family", "")
        gold_status = r.get("expected_status", "")
        gold_slot = r.get("expected_signal_or_event", "")

        out = pipe.ask(r["question_text"], vehicle=veh, reference_time=ref_dt)
        latencies.append(float(out["timings"]["total_ms"]))
        bad_nums = helpers.unexplained_numbers(out["spoken"], out)
        if not bad_nums:
            num_audit_ok += 1

        cel_pass = None
        if "cel_verification" in out:
            cel_checked += 1
            cel_pass = bool(out["cel_verification"]["passed"])
            if cel_pass:
                cel_ok += 1

        got_status = out["status"]
        got_fam = out["family"]
        got_args = out.get("args") or {}
        got_slot = got_args.get("signal") or got_args.get("event_type") or ""

        is_gold_refusal = (gold_fam == "other") or (gold_status in REFUSAL_STATUSES)
        is_pred_refusal = got_status in REFUSAL_STATUSES

        bucket = by_family.setdefault(gold_fam or "unlabelled", Counter())
        bucket["total"] += 1

        if is_gold_refusal:
            n_refusal += 1
            passed = is_pred_refusal and (not gold_status or got_status == gold_status)
            if is_pred_refusal:
                true_refusal += 1
            if passed:
                bucket["ok"] += 1
        else:
            n_ans += 1
            if is_pred_refusal:
                false_refusal += 1
            fam_match = (got_fam == gold_fam) and (not is_pred_refusal)
            if fam_match:
                ans_tool_ok += 1
            slot_match = True
            if gold_slot:
                ans_sig_checked += 1
                slot_match = (got_slot == gold_slot)
                if slot_match:
                    ans_sig_ok += 1
            passed = fam_match and slot_match and (not bad_nums)
            if passed:
                bucket["ok"] += 1

        results.append({
            "question_id": qid,
            "vehicle": veh,
            "gold_family": gold_fam,
            "gold_status": gold_status,
            "gold_slot": gold_slot,
            "pred_family": got_fam,
            "pred_status": got_status,
            "pred_slot": got_slot,
            "passed": passed,
            "bad_numbers": bad_nums,
            "cel_passed": cel_pass,
            "total_ms": out["timings"]["total_ms"],
        })

    n = len(rows)
    total_passed = sum(1 for x in results if x["passed"])
    summary = {
        "n": n,
        "overall_passed": total_passed,
        "overall_accuracy": round(total_passed / max(1, n), 4),
        "answerable_n": n_ans,
        "answerable_tool_accuracy": round(ans_tool_ok / max(1, n_ans), 4) if n_ans else None,
        "slot_checked": ans_sig_checked,
        "slot_accuracy": round(ans_sig_ok / max(1, ans_sig_checked), 4) if ans_sig_checked else None,
        "refusal_n": n_refusal,
        "true_refusal_rate": round(true_refusal / max(1, n_refusal), 4) if n_refusal else None,
        "false_refusal_rate": round(false_refusal / max(1, n_ans), 4) if n_ans else None,
        "number_audit_pass": f"{num_audit_ok}/{n}",
        "cel_pass": f"{cel_ok}/{cel_checked}" if cel_checked else None,
        "total_ms_p50": round(statistics.median(latencies), 1) if latencies else 0.0,
        "total_ms_p95": _percentile(latencies, 95),
        "benchmark_leakage_count": len(leaks),
        "inter_annotator": kappa_info,
        "by_family": {k: {"ok": v["ok"], "total": v["total"]} for k, v in sorted(by_family.items())},
    }
    return {"summary": summary, "leaks": leaks, "rows": results}


def render_markdown_summary(report: dict, model_label: str) -> str:
    s = report["summary"]
    lines = [
        f"# Human Gold Evaluation Summary ({model_label})",
        "",
        f"- **Questions evaluated:** {s['n']} (benchmark leakage: `{s['benchmark_leakage_count']}`)",
        f"- **Overall pass rate:** `{s['overall_passed']}/{s['n']}` (`{s['overall_accuracy']*100:.1f}%`)",
        f"- **Answerable tool accuracy:** `{s['answerable_tool_accuracy']}` (`n={s['answerable_n']}`)",
        f"- **Signal/Event slot accuracy:** `{s['slot_accuracy']}` (`checked={s['slot_checked']}`)",
        f"- **True Refusal Rate (TRR):** `{s['true_refusal_rate']}` (`n={s['refusal_n']}`)",
        f"- **False Refusal Rate (FRR):** `{s['false_refusal_rate']}`",
        f"- **NumberAudit pass:** `{s['number_audit_pass']}`",
        f"- **CEL pass:** `{s['cel_pass']}`",
        f"- **Latency p50 / p95:** `{s['total_ms_p50']} ms` / `{s['total_ms_p95']} ms`",
    ]
    if s["inter_annotator"]:
        ia = s["inter_annotator"]
        lines.append(
            f"- **Pre-adjudication Cohen's $\\kappa$ (tool family):** `{ia['tool_family_kappa']:.3f}` "
            f"(observed `{ia['observed_agreement']:.3f}`, expected `{ia['expected_agreement']:.3f}`)"
        )
    lines.extend(["", "## Per-Family Breakdown", "", "| Family | Passed | Total |", "|---|---:|---:|"])
    for fam, counts in s["by_family"].items():
        lines.append(f"| `{fam}` | {counts['ok']} | {counts['total']} |")
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("gold_csv", type=Path)
    ap.add_argument("--db", default=store.DEFAULT_DB)
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--binary", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--port", type=int, default=18095)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--qsig", action="store_true")
    ap.add_argument("--cel", action="store_true")
    ap.add_argument("--allow-small", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--summary", type=Path, default=None)
    args = ap.parse_args(argv)

    proc = None
    client = None
    model_label = "rules-only"
    try:
        if not args.no_llm and args.binary and args.model:
            proc, base_url = smoke_live.start_server(args.binary, args.model, args.port, args.threads, args.ctx)
            client = llmlib.LlamaClient(base_url)
            model_label = os.path.basename(args.model)

        pipe = pipeline.Pipeline(
            args.db,
            llm=client,
            model_name=model_label,
            use_trained_router=True,
            use_vss_retriever=True,
            enable_qsig=args.qsig,
            enable_cel=args.cel,
        )
        report = evaluate_gold_csv(args.gold_csv, pipe, allow_small=args.allow_small)
        print(json.dumps(report["summary"], indent=2))
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        if args.summary:
            args.summary.parent.mkdir(parents=True, exist_ok=True)
            args.summary.write_text(render_markdown_summary(report, model_label), encoding="utf-8")
        return 0
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
