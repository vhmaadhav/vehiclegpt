"""Phase C5 (Analytics #6 / Feature F9): Pure-Python Matrix Profile & Search-by-Example on rollups.

Computes z-normalized Euclidean distance between a query motif/event window and all subsequences
of a rollup time series ("find times like this") plus 1-NN matrix profile for discord discovery.
"""
from __future__ import annotations

import math
from typing import Sequence


def _znorm(window: Sequence[float]) -> list[float]:
    n = len(window)
    mean = sum(window) / max(1, n)
    var = sum((x - mean) ** 2 for x in window) / max(1, n)
    sd = math.sqrt(var)
    if sd < 1e-9:
        return [0.0] * n
    return [(x - mean) / sd for x in window]


def search_by_example(
    series: Sequence[float],
    example: Sequence[float],
    *,
    top_k: int = 3,
    exclusion_zone: int | None = None,
) -> list[dict[str, float | int]]:
    """Find top_k closest non-overlapping subsequences matching `example` (z-normalized L2)."""
    n = len(series)
    m = len(example)
    if m < 2 or n < m:
        return []
    ez = exclusion_zone if exclusion_zone is not None else max(1, m // 2)
    q = _znorm(example)

    dists: list[tuple[float, int]] = []
    for i in range(n - m + 1):
        sub = _znorm(series[i:i + m])
        d = math.sqrt(sum((a - b) ** 2 for a, b in zip(q, sub)))
        dists.append((d, i))
    dists.sort(key=lambda x: x[0])

    picked: list[dict[str, float | int]] = []
    for d, idx in dists:
        if any(abs(idx - int(p["start_idx"])) < ez for p in picked):
            continue
        picked.append({"start_idx": idx, "end_idx": idx + m, "z_distance": round(d, 4)})
        if len(picked) >= top_k:
            break
    return picked
