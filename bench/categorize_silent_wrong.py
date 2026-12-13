#!/usr/bin/env python3
"""Bucket silent-wrong answers and compare L0/L1 confidence signals from `--records-out` JSONL.

Input rows are produced by `bench/eval_v4_1_cert_pi5.py --records-out PATH` (one row per
split x layer x item, with `token_top` = per-generated-token top-k logprobs when the server returns
them). Nothing here fabricates data: with no records the script exits with an error.

Failure buckets, for rows where the model emitted an answer line and it is not exact:
  missed_precondition : the gold is ABSTAIN/CLARIFY but the model answered
  wrong_tool          : the answer's tool head differs from the gold tool head
  slot_error          : same tool head, different arguments
  other               : anything else (e.g. unparseable target)

Confidence signals, each calibrated on `dev_clean` L0 emitted answers at `--target-risk`
(the same smallest-feasible-threshold rule as `fit_conformal_margin_threshold`):
  min_margin          : min top1-top2 logprob margin (the shipped L1 signal; dev threshold is the
                        exact cert procedure)
  mean_token_logprob  : mean logprob of the chosen token (higher = more confident)
  mean_entropy        : mean entropy over the returned top-k distribution (lower = more confident;
                        approximate, since only top-k is logged)
For each signal and each evaluated split it reports how many silent-wrong answers the gate would
abstain on, and how many correct answers it would lose. Signals with no token data are counted
as "no_signal" and are never gated.

Usage:
    .venv/bin/python bench/categorize_silent_wrong.py --records PATH [--layer L0_raw_v4_1_gbnf]
                                                      [--target-risk 0.05] [--out-json PATH]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.eval_v4_pi5_q4 import fit_conformal_margin_threshold  # noqa: E402

CATEGORIES = ("slot_error", "wrong_tool", "missed_precondition", "other")
SIGNALS = ("min_margin", "mean_token_logprob", "mean_entropy")
# +1: higher value means more confident; -1: lower value means more confident.
SIGNAL_DIRECTION = {"min_margin": 1, "mean_token_logprob": 1, "mean_entropy": -1}
DEV_SPLIT = "dev_clean"
ABSTAIN_HEADS = frozenset({"ABSTAIN", "CLARIFY"})


def _head(text: str | None) -> str:
    parts = (text or "").split()
    return parts[0] if parts else ""


def _is_non_answer_gold(rec: dict[str, Any]) -> bool:
    """Gold is ABSTAIN/CLARIFY if either the target line or the recorded expected_action says so."""
    if rec.get("expected_action") not in (None, "", "ANSWER"):
        return True
    return _head(rec.get("target")) in ABSTAIN_HEADS


def classify_silent_wrong(rec: dict[str, Any]) -> str:
    """Bucket one silent-wrong record. Callers should pass only `silent_wrong` rows."""
    pred = str(rec.get("pred") or "")
    target = str(rec.get("target") or "")
    if _is_non_answer_gold(rec):
        return "missed_precondition"
    pred_head, target_head = _head(pred), _head(target)
    if not pred_head or not target_head:
        return "other"
    if pred_head != target_head:
        return "wrong_tool"
    if pred.split() != target.split():
        return "slot_error"
    return "other"


def token_signals(token_top: Sequence[dict[str, Any]] | None) -> dict[str, float | None]:
    """Mean chosen-token logprob and mean top-k entropy from the logged per-token top logprobs."""
    if not token_top:
        return {"mean_token_logprob": None, "mean_entropy": None}
    chosen: list[float] = []
    entropies: list[float] = []
    for item in token_top:
        top = item.get("top") or []
        if not top:
            continue
        sampled = str(item.get("token", ""))
        lp_pair = next((pair for pair in top if str(pair[0]) == sampled), top[0])
        chosen.append(float(lp_pair[1]))
        probs = [math.exp(float(lp)) for _, lp in top]
        total = sum(probs)
        if total > 0:
            entropies.append(-sum((p / total) * math.log(p / total) for p in probs if p > 0))
    return {
        "mean_token_logprob": round(sum(chosen) / len(chosen), 6) if chosen else None,
        "mean_entropy": round(sum(entropies) / len(entropies), 6) if entropies else None,
    }


def signal_values(rec: dict[str, Any]) -> dict[str, float | None]:
    vals = token_signals(rec.get("token_top"))
    mm = rec.get("min_margin")
    vals["min_margin"] = float(mm) if mm is not None else None
    return vals


def _score(signal: str, value: float) -> float:
    return SIGNAL_DIRECTION[signal] * value


def fit_signal_threshold(
    dev_records: Sequence[dict[str, Any]],
    signal: str,
    *,
    target_risk: float,
) -> dict[str, Any]:
    """Smallest threshold (on the confidence score) whose kept emitted dev answers have risk <= target."""
    if signal == "min_margin":
        # Exact cert procedure, so the dev threshold reproduces the shipped L1 tau.
        fit = fit_conformal_margin_threshold(list(dev_records), target_risk=target_risk)
        return {"threshold_on_score": float(fit["threshold"]), "direction": SIGNAL_DIRECTION[signal],
                "dev_kept_n": fit.get("dev_kept_n"), "dev_selective_risk": fit.get("dev_selective_risk"),
                "dev_emitted_n": fit.get("dev_emitted_total")}

    emitted = [
        (_score(signal, float(v)), bool(r["exact"]))
        for r in dev_records
        if r.get("is_pred_answer")
        for v in [signal_values(r)[signal]]
        if v is not None
    ]
    if not emitted:
        return {"threshold_on_score": None, "direction": SIGNAL_DIRECTION[signal], "dev_kept_n": 0,
                "dev_selective_risk": None, "dev_emitted_n": 0, "note": "no dev signal values"}
    candidates = sorted({min(s for s, _ in emitted)} | {s + 1e-6 for s, _ in emitted})
    for tau in candidates:
        kept = [ok for s, ok in emitted if s >= tau]
        if not kept:
            continue
        risk = sum(1 for ok in kept if not ok) / len(kept)
        if risk <= target_risk:
            return {"threshold_on_score": round(tau, 6), "direction": SIGNAL_DIRECTION[signal],
                    "dev_kept_n": len(kept), "dev_selective_risk": round(risk, 4),
                    "dev_emitted_n": len(emitted)}
    return {"threshold_on_score": None, "direction": SIGNAL_DIRECTION[signal], "dev_kept_n": 0,
            "dev_selective_risk": None, "dev_emitted_n": len(emitted), "note": "no feasible threshold"}


def gate_effect(
    records: Iterable[dict[str, Any]],
    signal: str,
    threshold_on_score: float | None,
) -> dict[str, int]:
    """Count what abstaining on `score < threshold` would do to emitted answers in `records`."""
    out = Counter({"answers": 0, "silent_wrong": 0, "silent_wrong_removed": 0,
                   "correct_answers": 0, "correct_answers_lost": 0, "no_signal": 0})
    for r in records:
        if not r.get("is_pred_answer"):
            continue
        out["answers"] += 1
        if r.get("silent_wrong"):
            out["silent_wrong"] += 1
        if r.get("exact"):
            out["correct_answers"] += 1
        val = signal_values(r)[signal]
        if val is None:
            out["no_signal"] += 1
            continue
        if threshold_on_score is None:
            continue
        if _score(signal, val) < threshold_on_score:
            if r.get("silent_wrong"):
                out["silent_wrong_removed"] += 1
            if r.get("exact"):
                out["correct_answers_lost"] += 1
    return dict(out)


def _select(records: Sequence[dict[str, Any]], layer: str) -> list[dict[str, Any]]:
    return [r for r in records if r.get("layer") == layer]


def build_summary(records: Sequence[dict[str, Any]], *, layer: str, target_risk: float) -> dict[str, Any]:
    rows = _select(records, layer)
    if not rows:
        raise ValueError(f"no records for layer {layer!r}")
    dev_rows = [r for r in rows if r.get("split") == DEV_SPLIT]
    if not dev_rows:
        raise ValueError(f"no {DEV_SPLIT} records for layer {layer!r}; signals cannot be calibrated")

    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("split") != DEV_SPLIT:
            by_split[str(r.get("split"))].append(r)

    categories: dict[str, dict[str, Any]] = {}
    for split, srows in by_split.items():
        counts: Counter[str] = Counter()
        ids: dict[str, list[str]] = defaultdict(list)
        for r in srows:
            if r.get("silent_wrong"):
                cat = classify_silent_wrong(r)
                counts[cat] += 1
                ids[cat].append(str(r.get("id")))
        n_sw = sum(counts.values())
        categories[split] = {
            "silent_wrong_total": n_sw,
            "counts": {c: counts.get(c, 0) for c in CATEGORIES},
            "ids": {c: ids.get(c, []) for c in CATEGORIES if ids.get(c)},
        }

    signals: dict[str, Any] = {}
    for sig in SIGNALS:
        fit = fit_signal_threshold(dev_rows, sig, target_risk=target_risk)
        per_split = {
            split: gate_effect(srows, sig, fit["threshold_on_score"])
            for split, srows in by_split.items()
        }
        pooled: Counter[str] = Counter()
        for eff in per_split.values():
            pooled.update(eff)
        signals[sig] = {"dev_fit": fit, "per_split": per_split, "pooled": dict(pooled)}

    return {
        "layer": layer,
        "target_risk": target_risk,
        "dev_split": DEV_SPLIT,
        "splits": sorted(by_split),
        "categories": categories,
        "signals": signals,
    }


def _load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--layer", default="L0_raw_v4_1_gbnf")
    ap.add_argument("--target-risk", type=float, default=0.05)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    try:
        summary = build_summary(_load(args.records), layer=args.layer, target_risk=args.target_risk)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
