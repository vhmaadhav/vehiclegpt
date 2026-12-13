"""Per-signal telemetry quality flags (Phase B1 / Data #7).

Detects five deterministic data-quality anomalies per signal stream:
  - `stale`          : identical value frozen for >= stale_run_s while vehicle is active
  - `gap`            : inter-sample dt > max_gap_s
  - `range`          : value outside physical bounds [min_val, max_val]
  - `duplicate`      : exact duplicate (ts, value) or non-monotonic repeated timestamp
  - `clock_residual` : residual between frame timestamp and reference clock > max_clock_residual_s

Pure Python stdlib, zero external dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

PHYSICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "soc_pct": (0.0, 100.0),
    "battery_temp_c": (-40.0, 120.0),
    "speed_kmh": (0.0, 320.0),
    "range_km": (0.0, 1500.0),
    "energy_kwh_100km": (-50.0, 150.0),
    "hvac_power_w": (0.0, 15000.0),
    "ambient_temp_c": (-50.0, 75.0),
}


@dataclass(frozen=True)
class QualityFlag:
    index: int
    ts: float
    signal: str
    flag: str       # stale | gap | range | duplicate | clock_residual
    detail: str


def check_signal_quality(
    signal: str,
    samples: Sequence[dict[str, Any]],
    *,
    max_gap_s: float = 5.0,
    stale_run_n: int = 8,
    max_clock_residual_s: float = 0.25,
    bounds: tuple[float, float] | None = None,
) -> list[QualityFlag]:
    """Scan an ordered list of `{ts, value, ref_ts?}` dicts and emit deterministic QualityFlags."""
    lo, hi = bounds if bounds is not None else PHYSICAL_BOUNDS.get(signal, (-1e9, 1e9))
    flags: list[QualityFlag] = []
    prev_ts: float | None = None
    prev_val: float | None = None
    same_run = 0
    stale_flagged_in_run = False

    for idx, row in enumerate(samples):
        ts = float(row["ts"])
        val = float(row["value"])

        # 1. Range check
        if val < lo or val > hi:
            flags.append(QualityFlag(idx, ts, signal, "range", f"{val} outside [{lo}, {hi}]"))

        # 2. Clock residual check (optional ref_ts from wall/GNSS/reference clock)
        if row.get("ref_ts") is not None:
            resid = abs(ts - float(row["ref_ts"]))
            if resid > max_clock_residual_s:
                flags.append(QualityFlag(idx, ts, signal, "clock_residual", f"|dt|={resid:.3f}s > {max_clock_residual_s}s"))

        # 3. Duplicate & gap checks
        if prev_ts is not None:
            dt_s = ts - prev_ts
            if dt_s <= 0.0:
                flags.append(QualityFlag(idx, ts, signal, "duplicate", f"dt={dt_s:.4f}s <= 0"))
            elif dt_s > max_gap_s:
                flags.append(QualityFlag(idx, ts, signal, "gap", f"dt={dt_s:.3f}s > {max_gap_s}s"))

        # 4. Stale / stuck-value check
        if prev_val is not None and val == prev_val:
            same_run += 1
            if same_run >= stale_run_n and not stale_flagged_in_run:
                flags.append(QualityFlag(idx, ts, signal, "stale", f"constant {val} for {same_run + 1} samples"))
                stale_flagged_in_run = True
        else:
            same_run = 0
            stale_flagged_in_run = False

        prev_ts = ts
        prev_val = val

    return flags
