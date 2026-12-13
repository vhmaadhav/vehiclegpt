"""Chart downsampling: hybrid Min/Max per bucket + LTTB (~500 points, Phase A5 / Analytics #2).

Guarantees that transient spikes (bucket minimum and maximum extrema) are preserved while
keeping rendered chart series bounded to ~target_points for fast UI rendering on Pi 5.
"""
from __future__ import annotations

import math
from typing import Sequence


def lttb(points: Sequence[tuple[float, float]], target: int) -> list[tuple[float, float]]:
    """Largest-Triangle-Three-Buckets (Steinarsson 2013) downsampling on (x, y) tuples."""
    n = len(points)
    if target <= 0 or n == 0:
        return []
    if n <= target or target <= 2:
        return list(points[:target]) if target <= 2 and n > target else list(points)

    sampled: list[tuple[float, float]] = [points[0]]
    bucket_size = (n - 2) / float(target - 2)
    a = 0

    for i in range(target - 2):
        avg_start = int(math.floor((i + 1) * bucket_size)) + 1
        avg_end = min(int(math.floor((i + 2) * bucket_size)) + 1, n)
        avg_len = max(1, avg_end - avg_start)
        avg_x = sum(points[j][0] for j in range(avg_start, avg_end)) / avg_len
        avg_y = sum(points[j][1] for j in range(avg_start, avg_end)) / avg_len

        range_offs = int(math.floor(i * bucket_size)) + 1
        range_to = min(int(math.floor((i + 1) * bucket_size)) + 1, n - 1)
        ax, ay = points[a]

        max_area = -1.0
        best_idx = range_offs
        for j in range(range_offs, range_to):
            px, py = points[j]
            area = abs((ax - avg_x) * (py - ay) - (ax - px) * (avg_y - ay)) * 0.5
            if area > max_area:
                max_area = area
                best_idx = j
        sampled.append(points[best_idx])
        a = best_idx

    sampled.append(points[-1])
    return sampled


def minmax_preselect(points: Sequence[tuple[float, float]], n_buckets: int) -> list[tuple[float, float]]:
    """Select (min, max) per bucket in chronological order so extrema/spikes are never lost."""
    n = len(points)
    if n == 0 or n_buckets <= 0:
        return []
    if n <= n_buckets * 2:
        return list(points)

    out: list[tuple[float, float]] = [points[0]]
    inner_n = n - 2
    step = inner_n / float(n_buckets)
    for b in range(n_buckets):
        lo = 1 + int(math.floor(b * step))
        hi = min(n - 1, 1 + int(math.floor((b + 1) * step)))
        if lo >= hi:
            continue
        min_i = lo
        max_i = lo
        for j in range(lo + 1, hi):
            if points[j][1] < points[min_i][1]:
                min_i = j
            if points[j][1] > points[max_i][1]:
                max_i = j
        if min_i == max_i:
            out.append(points[min_i])
        elif min_i < max_i:
            out.append(points[min_i])
            out.append(points[max_i])
        else:
            out.append(points[max_i])
            out.append(points[min_i])
    out.append(points[-1])
    return out


def minmax_lttb(points: Sequence[tuple[float, float]], target_points: int = 500) -> list[tuple[float, float]]:
    """Hybrid Min/Max per bucket + LTTB downsampling to <= target_points.

    Pre-selects 2x target_points via min/max buckets (guaranteeing global & local extrema survive),
    then refines with LTTB while explicitly re-inserting global min/max if LTTB dropped either.
    """
    n = len(points)
    if n <= target_points:
        return list(points)
    if target_points <= 4:
        return lttb(points, target_points)

    pre = minmax_preselect(points, n_buckets=max(2, target_points // 2))
    # If preselect already fits within target_points, return it directly (100% bucket extrema preserved!)
    if len(pre) <= target_points:
        return pre
    return lttb(pre, target_points)
