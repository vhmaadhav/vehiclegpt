#!/usr/bin/env python3
"""Risk-coverage (coverage, silent_wrong, AURC), Expected Calibration Error (ECE),
and paired bootstrap significance testing for VehicleGPT evaluation harnesses (Phase A1).

All functions are pure stdlib Python and deterministic (seeded RNG for bootstrap).
"""
from __future__ import annotations

import math
import random
from typing import Any, Sequence


def risk_coverage_metrics(
    records: Sequence[dict[str, Any]],
    *,
    score_key: str = "confidence",
    correct_key: str = "call_ok",
    abstain_key: str = "abstained",
    refused_key: str = "refused",
) -> dict[str, Any]:
    """Compute operating-point coverage, silent_wrong, selective risk, and AURC.

    `AURC` (Area Under the Risk-Coverage Curve) is computed over all items sorted by
    descending `score_key` (confidence or margin), integrating selective risk r(k) = errors(1..k) / k
    across coverage c(k) = k / N using the standard discrete Riemann / Geifman-El-Yaniv sum:
        AURC = (1 / N) * sum_{k=1..N} (errors_in_top_k / k).
    Lower AURC is better (0.0 = perfect ranking / zero errors).
    """
    n = len(records)
    if n == 0:
        return {
            "n": 0,
            "coverage": 0.0,
            "answered_n": 0,
            "abstained_n": 0,
            "silent_wrong_n": 0,
            "silent_wrong_rate": 0.0,
            "selective_risk": 0.0,
            "selective_accuracy": 0.0,
            "aurc": 0.0,
        }

    answered = [
        r for r in records
        if not bool(r.get(abstain_key, False)) and not bool(r.get(refused_key, False))
    ]
    answered_n = len(answered)
    abstained_n = n - answered_n
    silent_wrong_n = sum(1 for r in answered if not bool(r.get(correct_key, False)))
    correct_answered_n = answered_n - silent_wrong_n

    coverage = answered_n / n
    silent_wrong_rate = silent_wrong_n / n
    selective_risk = (silent_wrong_n / answered_n) if answered_n > 0 else 0.0
    selective_accuracy = (correct_answered_n / answered_n) if answered_n > 0 else 0.0

    # AURC over confidence-ranked items (ties broken deterministically by original order)
    has_scores = any(r.get(score_key) is not None for r in records)
    if has_scores:
        ranked = sorted(
            enumerate(records),
            key=lambda pair: (
                -(float(pair[1][score_key]) if pair[1].get(score_key) is not None else -1e9),
                pair[0],
            ),
        )
        cum_err = 0
        risk_sum = 0.0
        for k, (_, r) in enumerate(ranked, 1):
            if not bool(r.get(correct_key, False)):
                cum_err += 1
            risk_sum += cum_err / k
        aurc = risk_sum / n
    else:
        aurc = None

    return {
        "n": n,
        "coverage": round(coverage, 4),
        "answered_n": answered_n,
        "abstained_n": abstained_n,
        "silent_wrong_n": silent_wrong_n,
        "silent_wrong_rate": round(silent_wrong_rate, 4),
        "selective_risk": round(selective_risk, 4),
        "selective_accuracy": round(selective_accuracy, 4),
        "aurc": round(aurc, 4) if aurc is not None else None,
    }


def expected_calibration_error(
    confidences: Sequence[float],
    correct: Sequence[bool],
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE) on probabilities in [0, 1]."""
    n = len(confidences)
    if n == 0 or n != len(correct):
        return {"n": 0, "ece": None, "n_bins": n_bins, "bins": []}

    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for c, ok in zip(confidences, correct):
        p = max(0.0, min(1.0, float(c)))
        idx = min(n_bins - 1, int(p * n_bins))
        bins[idx].append((p, 1 if ok else 0))

    ece = 0.0
    bin_stats = []
    for i, b in enumerate(bins):
        lo = round(i / n_bins, 2)
        hi = round((i + 1) / n_bins, 2)
        if not b:
            bin_stats.append({"range": [lo, hi], "n": 0, "mean_conf": None, "acc": None})
            continue
        mean_conf = sum(x[0] for x in b) / len(b)
        acc = sum(x[1] for x in b) / len(b)
        ece += (len(b) / n) * abs(acc - mean_conf)
        bin_stats.append({
            "range": [lo, hi],
            "n": len(b),
            "mean_conf": round(mean_conf, 4),
            "acc": round(acc, 4),
        })
    return {"n": n, "ece": round(ece, 4), "n_bins": n_bins, "bins": bin_stats}


def paired_bootstrap_diff(
    a_values: Sequence[float | int | bool],
    b_values: Sequence[float | int | bool],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap test for mean(B) - mean(A) on aligned items.

    Returns observed difference, 95% percentile CI, and two-sided bootstrap p-value.
    """
    n = len(a_values)
    if n == 0 or n != len(b_values):
        raise ValueError("a_values and b_values must be non-empty and have equal length")

    diffs = [float(b) - float(a) for a, b in zip(a_values, b_values)]
    obs = sum(diffs) / n
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boot_means.append(s / n)
    boot_means.sort()
    lo = boot_means[int(0.025 * (n_boot - 1))]
    hi = boot_means[int(0.975 * (n_boot - 1))]
    # Two-sided p-value: fraction of bootstrap resamples crossing 0 (with +1 smoothing)
    n_ge = sum(1 for m in boot_means if m >= 0.0)
    n_le = sum(1 for m in boot_means if m <= 0.0)
    p_two = min(1.0, 2.0 * min(n_ge + 1, n_le + 1) / (n_boot + 1))
    return {
        "n": n,
        "n_boot": n_boot,
        "seed": seed,
        "mean_a": round(sum(float(x) for x in a_values) / n, 4),
        "mean_b": round(sum(float(x) for x in b_values) / n, 4),
        "diff_b_minus_a": round(obs, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "p_value": round(p_two, 4),
        "significant_95": (lo > 0.0) or (hi < 0.0),
    }


def margin_to_prob(margin: float, temperature: float = 1.0) -> float:
    """Map a non-negative log-prob margin (log p1 - log p2 >= 0) to a [0.5, 1.0] probability.

    When margin = log(p1/p2), 1 / (1 + exp(-margin / T)) equals p1 / (p1 + p2) for T=1.
    """
    m = max(0.0, float(margin)) / max(1e-6, float(temperature))
    if m > 30.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-m))
