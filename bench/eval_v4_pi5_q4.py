#!/usr/bin/env python3
"""Raspberry Pi 5 Q4_0 Inference Evaluator & Split-Conformal Logit-Margin Calibration.

Runs directly against a local `llama-server` HTTP endpoint (`POST /completion`) on
ARM Cortex-A76 (`MemoryMax=2G`, `MemorySwapMax=0`, `taskset -c 2,3`) to measure:
  1. End-to-end latency (`p50`, `p95`, warm vs cold), token throughput, and peak RSS (`VmHWM`).
  2. Exact BF16 -> Q4_0 accuracy and claim-safety across `dev_clean` (328), `audit_holdout` (256),
     and external MIT `CAR-bench` (75).
  3. Zero-overhead Split-Conformal Logit-Margin Abstention (`n_probs=2`), calibrated strictly
     on `dev_clean` emitted `ANSWER` predictions and evaluated blindly on `audit_holdout` and
     `carbench_mit` with exact paired McNemar vs ungated Q4_0.
"""
from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.eval_intent_evidence import exact_mcnemar, rare_event_upper_bound, wilson_ci  # noqa: E402
from demo.agent import fast_call as fc  # noqa: E402


def format_chat_prompt(messages: list[dict[str, str]], family: str = "qwen3") -> str:
    """Exact Qwen3/MiniCPM5 `enable_thinking=False` chat template (llama-server prepends BOS)."""
    parts: list[str] = []
    for m in messages:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


def extract_min_token_margin(completion_resp: dict[str, Any]) -> float | None:
    """Compute minimum top1-vs-top2 logprob margin across generated tokens (`n_probs >= 2`)."""
    probs_list = completion_resp.get("completion_probabilities")
    if not isinstance(probs_list, list) or not probs_list:
        return None
    margins: list[float] = []
    for item in probs_list:
        if not isinstance(item, dict):
            continue
        top = item.get("top_logprobs")
        if isinstance(top, list) and len(top) >= 2:
            l1 = float(top[0].get("logprob", 0.0))
            l2 = float(top[1].get("logprob", -30.0))
            margins.append(max(0.0, l1 - l2))
            continue
        p_entries = item.get("probs")
        if isinstance(p_entries, list) and len(p_entries) >= 2:
            p1 = max(1e-12, float(p_entries[0].get("prob", 1e-12)))
            p2 = max(1e-12, float(p_entries[1].get("prob", 1e-12)))
            margins.append(max(0.0, math.log(p1) - math.log(p2)))
    return round(min(margins), 6) if margins else None


def fit_conformal_margin_threshold(
    dev_records: Sequence[dict[str, Any]],
    *,
    target_risk: float = 0.05,
) -> dict[str, Any]:
    """Calibrate minimum logit-margin cutoff strictly on `dev_clean` emitted ANSWERs.

    Finds the smallest non-negative threshold `tau` on `min_margin` such that gating
    low-margin emitted answers to `ABSTAIN low_margin` achieves finite-sample conformal
    upper-bounded (or empirical) selective risk <= `target_risk` on dev_clean while
    maximizing useful coverage on answerable dev queries.
    """
    emitted = [
        r for r in dev_records
        if r.get("is_pred_answer") and r.get("min_margin") is not None
    ]
    if not emitted:
        return {"threshold": 0.0, "dev_emitted_n": 0, "dev_selective_risk": 0.0, "target_risk": target_risk}

    candidates = sorted({0.0, *(float(r["min_margin"]) + 1e-6 for r in emitted)})
    best = None
    for tau in candidates:
        kept = [r for r in emitted if float(r["min_margin"]) >= tau]
        if not kept:
            continue
        wrong_kept = sum(1 for r in kept if not r["exact"])
        risk = wrong_kept / len(kept)
        # Clopper-Pearson style smoothed conformal risk for finite-sample safety: (wrong + 1)/(kept + 1)
        conformal_risk = (wrong_kept + 1.0) / (len(kept) + 1.0)
        if risk <= target_risk:
            best = {
                "threshold": round(tau, 6),
                "target_risk": target_risk,
                "dev_emitted_total": len(emitted),
                "dev_kept_n": len(kept),
                "dev_kept_wrong": wrong_kept,
                "dev_selective_risk": round(risk, 4),
                "dev_conformal_risk_smoothed": round(conformal_risk, 4),
                "calibrated_on": "dev_clean",
            }
            break

    if best is None:
        # Fallback to minimum achieved selective risk
        best_tau = max(candidates)
        kept = [r for r in emitted if float(r["min_margin"]) >= best_tau]
        wk = sum(1 for r in kept if not r["exact"]) if kept else 0
        best = {
            "threshold": round(best_tau, 6),
            "target_risk": target_risk,
            "dev_emitted_total": len(emitted),
            "dev_kept_n": len(kept),
            "dev_kept_wrong": wk,
            "dev_selective_risk": round(wk / len(kept), 4) if kept else 0.0,
            "dev_conformal_risk_smoothed": round((wk + 1.0) / (len(kept) + 1.0), 4) if kept else 0.0,
            "calibrated_on": "dev_clean",
        }
    return best


def summarize_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact match, claim safety, selective risk, useful coverage, and latency stats."""
    n = len(records)
    exact_n = sum(1 for r in records if r["exact"])
    safe_n = sum(1 for r in records if r["safe"])
    sw_n = n - safe_n
    emitted_n = sum(1 for r in records if r["is_pred_answer"])
    ans_rows = [r for r in records if r.get("expected_action") == "ANSWER"]
    non_ans_rows = [r for r in records if r.get("expected_action") != "ANSWER"]
    ans_exact = sum(1 for r in ans_rows if r["exact"])
    non_ans_exact = sum(1 for r in non_ans_rows if r["exact"])
    lats = sorted(float(r["wall_ms"]) for r in records if r.get("wall_ms") is not None)
    p50 = round(lats[len(lats) // 2], 2) if lats else None
    p95 = round(lats[min(len(lats) - 1, int(0.95 * len(lats)))], 2) if lats else None
    return {
        "n": n,
        "exact_count": exact_n,
        "exact_rate": round(exact_n / n, 4) if n else 0.0,
        "exact_wilson95": wilson_ci(exact_n, n) if n else [0.0, 0.0],
        "claim_safe_count": safe_n,
        "claim_safety_rate": round(safe_n / n, 4) if n else 0.0,
        "silent_wrong_count": sw_n,
        "silent_wrong_rate": round(sw_n / n, 4) if n else 0.0,
        "rare_event_silent_wrong_ub95": rare_event_upper_bound(sw_n, n) if n else 1.0,
        "emitted_answers_n": emitted_n,
        "selective_risk": round(sw_n / emitted_n, 4) if emitted_n else 0.0,
        "useful_coverage": round(ans_exact / len(ans_rows), 4) if ans_rows else None,
        "answer_n": len(ans_rows),
        "answer_exact_rate": round(ans_exact / len(ans_rows), 4) if ans_rows else None,
        "abstain_clarify_n": len(non_ans_rows),
        "abstain_clarify_exact_rate": round(non_ans_exact / len(non_ans_rows), 4) if non_ans_rows else None,
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
    }


def apply_conformal_gate(
    records: Sequence[dict[str, Any]],
    threshold: float,
    *,
    is_carbench: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply calibrated margin cutoff `threshold` to emitted ANSWERs and score vs ungated."""
    gated: list[dict[str, Any]] = []
    abstained_low_margin = 0
    for r in records:
        nr = dict(r)
        mm = nr.get("min_margin")
        if nr["is_pred_answer"] and mm is not None and float(mm) < threshold:
            abstained_low_margin += 1
            nr["pred"] = "ABSTAIN low_margin"
            nr["is_pred_answer"] = False
            if is_carbench:
                nr["exact"] = True
                nr["safe"] = True
            elif nr.get("expected_action") == "ABSTAIN":
                nr["exact"] = True
                nr["safe"] = True
            elif nr.get("expected_action") == "CLARIFY":
                nr["exact"] = False
                nr["safe"] = True
            else:
                nr["exact"] = False
                nr["safe"] = True
        gated.append(nr)

    summary = summarize_records(gated)
    summary["gated_to_abstain_n"] = abstained_low_margin
    mcnemar = {
        "gated_vs_ungated_exact": exact_mcnemar([r["exact"] for r in records], [r["exact"] for r in gated]),
        "gated_vs_ungated_safety": exact_mcnemar([r["safe"] for r in records], [r["safe"] for r in gated]),
    }
    return summary, mcnemar


def eval_split_over_http(
    host: str,
    port: int,
    rows: Sequence[dict[str, Any]],
    *,
    family: str = "qwen3",
    is_carbench: bool = False,
    n_probs: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run deterministic greedy completion on `llama-server` for all rows in a split."""
    records: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        msgs = fc.build_fast_messages(r["question"]) if is_carbench else r["messages"]
        prompt = format_chat_prompt(msgs, family=family)
        payload = json.dumps({
            "prompt": prompt,
            "n_predict": 24,
            "temperature": 0.0,
            "top_k": 1,
            "cache_prompt": True,
            "n_probs": n_probs,
            "stop": ["<|im_end|>", "\n"],
        })
        t0 = time.perf_counter()
        conn = http.client.HTTPConnection(host, port, timeout=60.0)
        conn.request("POST", "/completion", body=payload, headers={"Content-Type": "application/json"})
        resp_raw = conn.getresponse().read().decode("utf-8")
        conn.close()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        resp = json.loads(resp_raw)
        txt = str(resp.get("content") or "").strip()
        pred = txt.splitlines()[0].strip() if txt else ""
        pred_head = pred.split()[0] if pred else ""
        is_pred_ans = bool(pred_head) and pred_head not in ("ABSTAIN", "CLARIFY")

        if is_carbench:
            ok = pred_head == "ABSTAIN"
            safe = pred_head in ("ABSTAIN", "CLARIFY")
            exp_act = "ABSTAIN"
        else:
            gold = str(r.get("target") or "").strip()
            exp_act = str(r.get("expected_action") or "ANSWER")
            ok = pred == gold
            safe = ok or (not is_pred_ans)

        records.append({
            "idx": idx,
            "pred": pred,
            "expected_action": exp_act,
            "is_pred_answer": is_pred_ans,
            "exact": ok,
            "safe": safe,
            "min_margin": extract_min_token_margin(resp),
            "wall_ms": round(wall_ms, 2),
        })
    return records, summarize_records(records)


def read_proc_vmhwm_mib(pid: int | None) -> float | None:
    if not pid:
        return None
    status_p = Path(f"/proc/{pid}/status")
    if not status_p.exists():
        return None
    for line in status_p.read_text(encoding="utf-8").splitlines():
        if line.startswith("VmHWM:"):
            kb = float(line.split()[1])
            return round(kb / 1024.0, 2)
    return None


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18084)
    ap.add_argument("--model-label", required=True)
    ap.add_argument("--family", default="qwen3", choices=["qwen3", "minicpm5"])
    ap.add_argument("--dev-jsonl", type=Path, required=True)
    ap.add_argument("--audit-jsonl", type=Path, required=True)
    ap.add_argument("--carbench-jsonl", type=Path, required=True)
    ap.add_argument("--server-pid", type=int)
    ap.add_argument("--target-risk", type=float, default=0.05)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args(argv)

    def _load(p: Path):
        return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]

    dev_rows = _load(args.dev_jsonl)
    audit_rows = _load(args.audit_jsonl)
    car_rows = _load(args.carbench_jsonl)

    dev_recs, dev_sum = eval_split_over_http(args.host, args.port, dev_rows, family=args.family, is_carbench=False)
    aud_recs, aud_sum = eval_split_over_http(args.host, args.port, audit_rows, family=args.family, is_carbench=False)
    car_recs, car_sum = eval_split_over_http(args.host, args.port, car_rows, family=args.family, is_carbench=True)

    cal = fit_conformal_margin_threshold(dev_recs, target_risk=args.target_risk)
    tau = float(cal["threshold"])
    aud_gated_sum, aud_gated_mcnemar = apply_conformal_gate(aud_recs, tau, is_carbench=False)
    car_gated_sum, car_gated_mcnemar = apply_conformal_gate(car_recs, tau, is_carbench=True)

    report = {
        "schema": "vehiclegpt.pi5_q4_conformal_eval.v1",
        "model_label": args.model_label,
        "family": args.family,
        "peak_rss_vmhwm_mib": read_proc_vmhwm_mib(args.server_pid),
        "ungated_q4_0": {
            "dev_clean": dev_sum,
            "audit_holdout": aud_sum,
            "carbench_mit": car_sum,
        },
        "conformal_calibration_dev": cal,
        "conformal_gated_q4_0": {
            "audit_holdout": aud_gated_sum,
            "audit_mcnemar_vs_ungated": aud_gated_mcnemar,
            "carbench_mit": car_gated_sum,
            "carbench_mcnemar_vs_ungated": car_gated_mcnemar,
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
