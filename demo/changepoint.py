"""Phase B3 (Analytics #4): Offline PELT changepoint detection on rollups + online CUSUM.

Exact Pruned Exact Linear Time (PELT, Killick et al. 2012) with L2 segment cost in pure Python
for historical rollup shift timestamps, paired with lightweight online CUSUM for real-time alerts.
"""
from __future__ import annotations

import math
from typing import Sequence


def pelt_l2(series: Sequence[float], penalty: float = 25.0, min_seg: int = 5) -> list[int]:
    """Exact PELT changepoint detector under L2 (mean-shift) cost.

    Returns sorted 0-based changepoint indices where mean shifts occur (excluding 0 and N).
    """
    n = len(series)
    if n < 2 * min_seg:
        return []

    # Prefix sums for O(1) segment L2 cost: sum(x^2) - (sum(x))^2 / len
    ps = [0.0] * (n + 1)
    ps2 = [0.0] * (n + 1)
    for i, x in enumerate(series, 1):
        v = float(x)
        ps[i] = ps[i - 1] + v
        ps2[i] = ps2[i - 1] + v * v

    def seg_cost(a: int, b: int) -> float:
        m = b - a
        if m <= 1:
            return 0.0
        s1 = ps[b] - ps[a]
        s2 = ps2[b] - ps2[a]
        return max(0.0, s2 - (s1 * s1) / m)

    F = [float("inf")] * (n + 1)
    F[0] = -penalty
    prev = [-1] * (n + 1)
    R = [0]

    for t in range(min_seg, n + 1):
        best_val = float("inf")
        best_s = 0
        cand_costs: list[tuple[int, float]] = []
        for s in R:
            if t - s < min_seg:
                continue
            val = F[s] + seg_cost(s, t) + penalty
            cand_costs.append((s, val))
            if val < best_val:
                best_val = val
                best_s = s
        F[t] = best_val
        prev[t] = best_s
        # PELT pruning condition: keep s if F[s] + C(s, t) <= F[t]
        new_R = [s for s, val in cand_costs if (val - penalty) <= best_val]
        if t - min_seg + 1 >= 0:
            # Keep candidates that weren't eligible yet (t - s < min_seg)
            for s in R:
                if t - s < min_seg and s not in new_R:
                    new_R.append(s)
        new_R.append(t)
        R = new_R

    # Backtrack changepoints
    cps: list[int] = []
    cur = prev[n]
    while cur > 0:
        cps.append(cur)
        cur = prev[cur]
    cps.reverse()
    return cps


def online_cusum(
    series: Sequence[float],
    *,
    baseline_mean: float,
    baseline_std: float,
    k_sigma: float = 0.75,
    h_sigma: float = 5.0,
) -> list[int]:
    """Two-sided online CUSUM detector returning indices where |S_t| exceeds h_sigma."""
    sd = max(1e-6, float(baseline_std))
    pos = 0.0
    neg = 0.0
    alerts: list[int] = []
    for i, x in enumerate(series):
        z = (float(x) - baseline_mean) / sd
        pos = max(0.0, pos + z - k_sigma)
        neg = max(0.0, neg - z - k_sigma)
        if pos > h_sigma or neg > h_sigma:
            alerts.append(i)
            pos = 0.0
            neg = 0.0
    return alerts
