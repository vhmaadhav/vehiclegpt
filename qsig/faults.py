"""Versioned 9-fault deterministic telemetry corruption generator (WP2.3)."""
from __future__ import annotations

import random
import statistics
from dataclasses import dataclass

FAULT_GEN_VERSION = "qsig-faults-v1"

FAULT_TYPES: tuple[str, ...] = (
    "spike",
    "drift",
    "stuck_at",
    "missing",
    "stale",
    "unit_mismatch",
    "sign_inversion",
    "time_shift",
    "contradiction",
)


@dataclass(frozen=True)
class FaultSpec:
    version: str
    fault_type: str
    affected_signal: str
    seed: int
    severity: float
    description: str


def _clone(series: dict[str, list[tuple[int, float]]]) -> dict[str, list[tuple[int, float]]]:
    return {k: list(v) for k, v in series.items()}


def inject_fault(
    series: dict[str, list[tuple[int, float]]],
    signal_id: str,
    fault_type: str,
    *,
    seed: int = 42,
    severity: float = 1.0,
) -> tuple[dict[str, list[tuple[int, float]]], FaultSpec]:
    """Return a deterministically corrupted copy of ``series`` plus its FaultSpec metadata."""
    if fault_type not in FAULT_TYPES:
        raise ValueError(f"unknown fault_type {fault_type!r}; expected one of {FAULT_TYPES}")
    if signal_id not in series or not series[signal_id]:
        raise ValueError(f"signal {signal_id!r} missing or empty in series")

    rng = random.Random(seed)
    out = _clone(series)
    pts = out[signal_id]
    n = len(pts)
    vals = [v for _, v in pts]
    med = statistics.median(vals)

    if fault_type == "spike":
        k = max(1, min(3, int(round(2 * severity))))
        idxs = rng.sample(range(max(1, n // 6), max(2, n - 1)), k=min(k, max(1, n - 2)))
        mag = max(abs(med) * 3.5, 180.0) * severity
        for idx in idxs:
            ts, v = pts[idx]
            pts[idx] = (ts, round(v + mag, 3))
        desc = f"Injected {len(idxs)} extreme spike(s) (+{mag:.1f}) into {signal_id}"

    elif fault_type == "drift":
        # Linear drift across the window that biases the signal progressively
        drift_span = {
            "battery_temp_c": 26.0,
            "speed_kmh": 55.0,
            "energy_kwh_100km": 18.0,
            "range_km": 140.0,
            "soc_pct": 35.0,
            "compressor_power_w": 2200.0,
        }.get(signal_id, 25.0) * severity
        for i, (ts, v) in enumerate(pts):
            frac = i / max(1, n - 1)
            pts[i] = (ts, round(v + drift_span * frac, 3))
        desc = f"Injected gradual linear drift (+{drift_span:.1f}) into {signal_id}"

    elif fault_type == "stuck_at":
        freeze_val = pts[0][1]
        out[signal_id] = [(ts, freeze_val) for ts, _ in pts]
        desc = f"Froze {signal_id} at constant {freeze_val:.2f} across all {n} samples"

    elif fault_type == "missing":
        # Drop a contiguous 40% interior interval
        drop_lo = int(0.30 * n)
        drop_hi = min(n, int((0.30 + 0.40 * min(1.5, severity)) * n))
        out[signal_id] = pts[:drop_lo] + pts[drop_hi:]
        desc = f"Removed {drop_hi - drop_lo}/{n} contiguous samples from {signal_id}"

    elif fault_type == "stale":
        # Repeat an old reading over the trailing 45% of samples
        cut = max(1, int((1.0 - 0.45 * min(1.5, severity)) * n))
        stale_val = pts[cut - 1][1]
        for i in range(cut, n):
            pts[i] = (pts[i][0], stale_val)
        desc = f"Repeated stale reading ({stale_val:.2f}) over last {n - cut}/{n} samples of {signal_id}"

    elif fault_type == "unit_mismatch":
        if signal_id == "battery_temp_c":
            out[signal_id] = [(ts, round(v + 273.15, 2)) for ts, v in pts]
            desc = f"Converted {signal_id} from °C to Kelvin (+273.15)"
        elif signal_id == "soc_pct":
            out[signal_id] = [(ts, round(v / 100.0, 4)) for ts, v in pts]
            desc = f"Scaled {signal_id} from % to [0, 1] fraction"
        elif signal_id == "energy_kwh_100km":
            out[signal_id] = [(ts, round(v * 10.0, 2)) for ts, v in pts]
            desc = f"Converted {signal_id} from kWh/100 km to Wh/km (x10)"
        else:
            out[signal_id] = [(ts, round(v * 1000.0, 2)) for ts, v in pts]
            desc = f"Scaled {signal_id} by 1000x unit mismatch"

    elif fault_type == "sign_inversion":
        if signal_id == "battery_temp_c":
            out[signal_id] = [(ts, round(-abs(v) - 10.0, 2)) for ts, v in pts]
        else:
            out[signal_id] = [(ts, round(-abs(v) - 0.1, 3)) for ts, v in pts]
        desc = f"Inverted polarity of {signal_id}"

    elif fault_type == "time_shift":
        offset_s = int(round(1800 * severity))  # +30 min offset breaks clock alignment
        out[signal_id] = [(ts + offset_s, v) for ts, v in pts]
        desc = f"Offset {signal_id} timestamps by +{offset_s} s"

    elif fault_type == "contradiction":
        # Make coupled physical sensors disagree while staying within individual physical bounds
        if signal_id == "range_km":
            # Reverse order of range_km so range rises while SoC falls (still in [0, 900])
            rev = list(reversed(vals))
            out[signal_id] = [(pts[i][0], rev[i]) for i in range(n)]
            desc = "Reversed range_km trajectory to contradict SoC and energy consumption"
        elif signal_id == "soc_pct":
            rev = list(reversed(vals))
            out[signal_id] = [(pts[i][0], rev[i]) for i in range(n)]
            desc = "Reversed soc_pct trajectory to contradict estimated range"
        elif signal_id == "energy_kwh_100km":
            # Halve first half and triple second half (within [1, 80]) so implied capacity explodes
            out[signal_id] = [
                (ts, round(max(2.0, min(75.0, v * (0.35 if i < n // 2 else 2.6))), 2))
                for i, (ts, v) in enumerate(pts)
            ]
            desc = "Split energy_kwh_100km regime to contradict range/SoC capacity invariant"
        elif signal_id == "speed_kmh":
            # Contradict paired gps_speed_kmh if present, else zero energy coupling
            if "gps_speed_kmh" in out and out["gps_speed_kmh"]:
                out[signal_id] = [(ts, round(min(220.0, v * 1.6 + 15.0), 1)) for ts, v in pts]
            elif "energy_kwh_100km" in out and out["energy_kwh_100km"]:
                out["energy_kwh_100km"] = [(ts, 0.1) for ts, _ in out["energy_kwh_100km"]]
                out[signal_id] = [(ts, max(35.0, v)) for ts, v in pts]
            else:
                out[signal_id] = [(ts, round(min(240.0, v * 2.5), 1)) for ts, v in pts]
            desc = "Injected cross-sensor driving contradiction on speed_kmh"
        else:
            # Generic contradiction: corrupt paired range/SoC if available
            out[signal_id] = [(ts, round(med + (med - v) * 2.5, 2)) for ts, v in pts]
            desc = f"Injected cross-signal contradiction on {signal_id}"

    return out, FaultSpec(
        version=FAULT_GEN_VERSION,
        fault_type=fault_type,
        affected_signal=signal_id,
        seed=seed,
        severity=severity,
        description=desc,
    )
