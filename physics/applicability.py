"""Applicability, unit validation, signal-local cadence, and timestamp alignment for physics checks.

Every physical consistency check must validate:
  1. Units (aligned with COVESA VSS 6.1 + QUDT canonical definitions; never silently converts
     undeclared unit errors such as Kelvin stored in a degC stream).
  2. Signal-local cadence (supports multi-rate UDS/CAN polling without false gaps).
  3. Timestamp alignment across participating channels within an explicit skew bound.
  4. Operating-state applicability (`DRIVING`, `FAST_CHARGING`, `SLOW_CHARGING`, `PARKED`).
  5. Explicit prerequisite parameters (never invents battery capacity, cell count, or sign
     conventions when absent — returns INDETERMINATE with missing_prerequisites).

Pure Python stdlib (zero external dependencies).
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Any

from demo.vss_adapter import VSS_6_1_CATALOGUE

# Canonical status vocabulary for all physics checks
STATUS_CONSISTENT = "CONSISTENT"
STATUS_INCONSISTENT_MEASUREMENT = "INCONSISTENT_MEASUREMENT"
STATUS_ABNORMAL_VEHICLE_STATE = "ABNORMAL_VEHICLE_STATE"
STATUS_INDETERMINATE = "INDETERMINATE"

# Additional canonical units for physics-specific signals beyond core VSS 6.1 catalogue
EXTRA_CANONICAL_UNITS: dict[str, tuple[str, float, float]] = {
    "ambient_temp_c": ("degC", -50.0, 75.0),
    "odometer_km": ("km", 0.0, 2_000_000.0),
    "distance_km": ("km", 0.0, 100_000.0),
    "cell_voltage_max_v": ("V", 1.5, 5.0),
    "cell_voltage_min_v": ("V", 0.0, 5.0),
    "cell_voltage_mean_v": ("V", 1.5, 5.0),
    "cell_temp_max_c": ("degC", -40.0, 120.0),
    "cell_temp_min_c": ("degC", -40.0, 120.0),
    "cell_temp_spread_c": ("degC", 0.0, 80.0),
}


@dataclass(frozen=True)
class UnitCheckResult:
    ok: bool
    canonical_unit: str
    declared_unit: str
    issue: str | None = None


@dataclass(frozen=True)
class AlignedWindow:
    timestamps: tuple[int, ...]
    values: dict[str, tuple[float, ...]]
    cadences_s: dict[str, float]
    max_skew_s: float
    overlap_ratio: float
    duration_s: float


def canonical_unit_and_bounds(signal_id: str) -> tuple[str, float, float] | None:
    """Return (canonical_unit, sensor_min, sensor_max) for a known signal."""
    if signal_id in VSS_6_1_CATALOGUE:
        spec = VSS_6_1_CATALOGUE[signal_id]
        return spec.unit.symbol, spec.sensor_min, spec.sensor_max
    if signal_id in EXTRA_CANONICAL_UNITS:
        return EXTRA_CANONICAL_UNITS[signal_id]
    return None


def validate_signal_units(
    signal_id: str,
    points: list[tuple[int, float]],
    declared_unit: str | None = None,
) -> UnitCheckResult:
    """Validate declared and empirical units without silently converting mismatches."""
    meta = canonical_unit_and_bounds(signal_id)
    if meta is None:
        return UnitCheckResult(ok=True, canonical_unit=declared_unit or "unknown", declared_unit=declared_unit or "unknown")
    canon_unit, lo, hi = meta
    decl = declared_unit or canon_unit

    if decl != canon_unit:
        return UnitCheckResult(
            ok=False,
            canonical_unit=canon_unit,
            declared_unit=decl,
            issue=f"{signal_id}: declared unit {decl!r} != canonical {canon_unit!r}",
        )

    vals = [v for _, v in points]
    if not vals:
        return UnitCheckResult(ok=True, canonical_unit=canon_unit, declared_unit=decl)

    # Detect undeclared Kelvin in Celsius temperature signals
    if canon_unit == "degC" and signal_id != "cell_temp_spread_c":
        kelvin_n = sum(1 for v in vals if 220.0 <= v <= 380.0)
        if kelvin_n / len(vals) >= 0.5:
            return UnitCheckResult(
                ok=False,
                canonical_unit=canon_unit,
                declared_unit=decl,
                issue=f"{signal_id}: {kelvin_n}/{len(vals)} samples in [220, 380] (likely undeclared Kelvin in degC stream)",
            )

    # Detect fractional (0, 1] SOC declared as %
    if signal_id == "soc_pct" and len(vals) >= 4:
        mx = max(vals)
        if 0.0 < mx <= 1.0:
            return UnitCheckResult(
                ok=False,
                canonical_unit=canon_unit,
                declared_unit=decl,
                issue=f"{signal_id}: values lie in (0, 1] (likely undeclared fraction in % stream)",
            )

    # Detect extreme physical sensor out-of-range fraction (>25% impossible)
    oob = sum(1 for v in vals if v < lo or v > hi)
    if oob / len(vals) >= 0.25:
        return UnitCheckResult(
            ok=False,
            canonical_unit=canon_unit,
            declared_unit=decl,
            issue=f"{signal_id}: {oob}/{len(vals)} samples outside physical sensor bounds [{lo}, {hi}] {canon_unit}",
        )

    return UnitCheckResult(ok=True, canonical_unit=canon_unit, declared_unit=decl)


def estimate_signal_cadence_s(points: list[tuple[int, float]]) -> float:
    """Estimate signal-local sampling cadence (median positive dt in seconds)."""
    if len(points) < 2:
        return 0.0
    dts = [points[i][0] - points[i - 1][0] for i in range(1, len(points)) if points[i][0] > points[i - 1][0]]
    if not dts:
        return 0.0
    return float(statistics.median(dts))


def align_signals(
    series_map: dict[str, list[tuple[int, float]]],
    required_signals: tuple[str, ...],
    *,
    min_points: int = 4,
    base_skew_s: float = 15.0,
) -> tuple[AlignedWindow | None, list[str]]:
    """Align required signals onto the coarsest participating signal's timestamps.

    Respects signal-specific cadence: a 10 s temperature signal aligned against a 1 s
    speed/current signal uses the coarser channel as the anchor and matches the nearest
    sample within `max(base_skew_s, 1.5 * max_cadence_s)`.
    """
    missing: list[str] = []
    sorted_map: dict[str, list[tuple[int, float]]] = {}
    cadences: dict[str, float] = {}

    for sig in required_signals:
        pts = series_map.get(sig) or []
        if len(pts) < min_points:
            missing.append(f"signal:{sig} (need>={min_points}, got={len(pts)})")
            continue
        s_pts = sorted(((int(t), float(v)) for t, v in pts), key=lambda x: x[0])
        sorted_map[sig] = s_pts
        cadences[sig] = estimate_signal_cadence_s(s_pts)

    if missing:
        return None, missing

    # Check common overlapping temporal span
    ov_start = max(pts[0][0] for pts in sorted_map.values())
    ov_end = min(pts[-1][0] for pts in sorted_map.values())
    if ov_end < ov_start:
        return None, ["timestamp_overlap:required signals do not overlap in time"]

    max_cadence = max(cadences.values(), default=1.0)
    max_skew = max(base_skew_s, 1.5 * max_cadence if max_cadence > 0 else base_skew_s)

    # Anchor on the signal with the fewest samples inside the overlap (typically coarsest cadence)
    anchor_sig = min(
        required_signals,
        key=lambda s: sum(1 for t, _ in sorted_map[s] if ov_start <= t <= ov_end),
    )
    anchor_pts = [(t, v) for t, v in sorted_map[anchor_sig] if ov_start <= t <= ov_end]
    if len(anchor_pts) < min_points:
        return None, [f"timestamp_alignment:only {len(anchor_pts)} anchor points in overlap (need>={min_points})"]

    # Two-pointer nearest-neighbor alignment for each non-anchor signal
    aligned_ts: list[int] = []
    aligned_vals: dict[str, list[float]] = {s: [] for s in required_signals}
    cursors = {s: 0 for s in required_signals}

    for t_a, v_a in anchor_pts:
        matched: dict[str, float] = {anchor_sig: v_a}
        ok = True
        for sig in required_signals:
            if sig == anchor_sig:
                continue
            pts = sorted_map[sig]
            idx = cursors[sig]
            n = len(pts)
            while idx + 1 < n and abs(pts[idx + 1][0] - t_a) <= abs(pts[idx][0] - t_a):
                idx += 1
            cursors[sig] = idx
            if abs(pts[idx][0] - t_a) <= max_skew:
                matched[sig] = pts[idx][1]
            else:
                ok = False
                break
        if ok:
            aligned_ts.append(t_a)
            for sig in required_signals:
                aligned_vals[sig].append(matched[sig])

    if len(aligned_ts) < min_points:
        return None, [
            f"timestamp_alignment:only {len(aligned_ts)} aligned samples within skew={max_skew:.1f}s (need>={min_points})"
        ]

    overlap_ratio = len(aligned_ts) / max(1, len(anchor_pts))
    duration_s = float(aligned_ts[-1] - aligned_ts[0])
    return (
        AlignedWindow(
            timestamps=tuple(aligned_ts),
            values={s: tuple(vs) for s, vs in aligned_vals.items()},
            cadences_s={s: round(c, 3) for s, c in cadences.items()},
            max_skew_s=round(max_skew, 2),
            overlap_ratio=round(overlap_ratio, 4),
            duration_s=round(duration_s, 2),
        ),
        [],
    )


def summarize_applicability(
    *,
    operating_state: str,
    unit_checks: dict[str, UnitCheckResult],
    aligned: AlignedWindow | None,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build structured applicability metadata attached to every PhysicsResidual."""
    return {
        "operating_state": operating_state,
        "units_valid": all(u.ok for u in unit_checks.values()),
        "unit_details": {
            sid: {"canonical": u.canonical_unit, "declared": u.declared_unit, "ok": u.ok, "issue": u.issue}
            for sid, u in unit_checks.items()
        },
        "aligned_samples": len(aligned.timestamps) if aligned is not None else 0,
        "overlap_ratio": aligned.overlap_ratio if aligned is not None else 0.0,
        "duration_s": aligned.duration_s if aligned is not None else 0.0,
        "signal_cadences_s": dict(aligned.cadences_s) if aligned is not None else {},
        "max_skew_s": aligned.max_skew_s if aligned is not None else None,
        "parameters_supplied": dict(parameters or {}),
    }
