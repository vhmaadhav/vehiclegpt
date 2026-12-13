"""Conditional physical consistency checks for EV telemetry (Milestone 4 Phase 1).

Implements 7 conditional physics invariants:
  1. Electrical power consistency:       P = V * I / 1000
  2. SOC / current integration:          delta_SOC vs integral(V * I dt) / C_usable
  3. Pack / cell voltage consistency:    V_pack vs sum(V_cell) or N_s * mean(V_cell)
  4. Cell voltage imbalance:             max(V_cell) - min(V_cell)
  5. Cell temperature spread:            max(T_cell) - min(T_cell)
  6. Thermal change vs operating load:   dT/dt and delta_T vs electrical load & op state
  7. Speed / distance kinematic check:   integral(v dt) vs delta_odometer

Design rules:
  - Every check validates units, timestamp alignment, signal-local cadence, operating-state
    applicability, and explicit physical parameters.
  - Missing prerequisites ALWAYS return STATUS_INDETERMINATE — never invent capacity,
    cell count, sign conventions, or thresholds.
  - Checks produce verifiable residual evidence, NEVER independently declare a mechanical
    fault or claim causation from correlation.

Pure Python stdlib (zero external dependencies).
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from dataclasses import dataclass
from typing import Any

from qsig.dual_axis import OperatingStateEstimate

from .applicability import (
    STATUS_ABNORMAL_VEHICLE_STATE,
    STATUS_CONSISTENT,
    STATUS_INCONSISTENT_MEASUREMENT,
    STATUS_INDETERMINATE,
    UnitCheckResult,
    align_signals,
    summarize_applicability,
    validate_signal_units,
)

PHYSICS_VERSION = "eavr-physics-v1"

# Known CAN invalid sentinel observed in KU Leuven Odometer3B6 (0xFFFFFFFF / 1000)
_ODOMETER_INVALID_SENTINEL_KM = 4_000_000.0


@dataclass(frozen=True)
class PhysicsResidual:
    check_id: str
    title: str
    category: str                  # electrical | energy_soc | cell_consistency | thermal | kinematic
    status: str                    # CONSISTENT | INCONSISTENT_MEASUREMENT | ABNORMAL_VEHICLE_STATE | INDETERMINATE
    observed_value: float | None
    observed_unit: str
    expected_value: float | None
    expected_unit: str
    residual: float | None
    residual_ratio: float | None   # |residual| / tolerance when both are finite (>1.0 => violation)
    tolerance: float | None
    tolerance_basis: str
    source_signals: tuple[str, ...]
    missing_prerequisites: tuple[str, ...]
    applicability_conditions: dict[str, Any]
    confidence: float
    evidence_direction: str        # supports_trust | penalizes_trust | supports_vehicle_fault | neutral
    explanation: str
    provenance_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "title": self.title,
            "category": self.category,
            "status": self.status,
            "observed_value": round(self.observed_value, 4) if self.observed_value is not None else None,
            "observed_unit": self.observed_unit,
            "expected_value": round(self.expected_value, 4) if self.expected_value is not None else None,
            "expected_unit": self.expected_unit,
            "residual": round(self.residual, 4) if self.residual is not None else None,
            "residual_ratio": round(self.residual_ratio, 4) if self.residual_ratio is not None else None,
            "tolerance": round(self.tolerance, 4) if self.tolerance is not None else None,
            "tolerance_basis": self.tolerance_basis,
            "source_signals": list(self.source_signals),
            "missing_prerequisites": list(self.missing_prerequisites),
            "applicability_conditions": dict(self.applicability_conditions),
            "confidence": round(self.confidence, 4),
            "evidence_direction": self.evidence_direction,
            "explanation": self.explanation,
            "provenance_sha256": self.provenance_sha256,
        }


def _make_residual(
    *,
    check_id: str,
    title: str,
    category: str,
    status: str,
    observed_value: float | None,
    observed_unit: str,
    expected_value: float | None,
    expected_unit: str,
    residual: float | None,
    tolerance: float | None,
    tolerance_basis: str,
    source_signals: tuple[str, ...],
    missing_prerequisites: tuple[str, ...],
    applicability_conditions: dict[str, Any],
    confidence: float,
    evidence_direction: str,
    explanation: str,
) -> PhysicsResidual:
    ratio = None
    if residual is not None and tolerance is not None and tolerance > 1e-12:
        ratio = abs(residual) / tolerance
    core = {
        "version": PHYSICS_VERSION,
        "check_id": check_id,
        "status": status,
        "observed_value": round(observed_value, 6) if observed_value is not None else None,
        "expected_value": round(expected_value, 6) if expected_value is not None else None,
        "residual": round(residual, 6) if residual is not None else None,
        "tolerance": round(tolerance, 6) if tolerance is not None else None,
        "source_signals": list(source_signals),
        "missing_prerequisites": list(missing_prerequisites),
    }
    digest = hashlib.sha256(
        json.dumps(core, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return PhysicsResidual(
        check_id=check_id,
        title=title,
        category=category,
        status=status,
        observed_value=observed_value,
        observed_unit=observed_unit,
        expected_value=expected_value,
        expected_unit=expected_unit,
        residual=residual,
        residual_ratio=ratio,
        tolerance=tolerance,
        tolerance_basis=tolerance_basis,
        source_signals=source_signals,
        missing_prerequisites=missing_prerequisites,
        applicability_conditions=applicability_conditions,
        confidence=max(0.0, min(1.0, confidence)),
        evidence_direction=evidence_direction,
        explanation=explanation,
        provenance_sha256=digest,
    )


def _check_units_for_signals(
    series_map: dict[str, list[tuple[int, float]]],
    signals: tuple[str, ...],
    declared_units: dict[str, str] | None,
) -> tuple[dict[str, UnitCheckResult], list[str]]:
    decl = declared_units or {}
    results: dict[str, UnitCheckResult] = {}
    issues: list[str] = []
    for sig in signals:
        pts = series_map.get(sig) or []
        ur = validate_signal_units(sig, pts, declared_unit=decl.get(sig))
        results[sig] = ur
        if not ur.ok and ur.issue:
            issues.append(ur.issue)
    return results, issues


def _trapezoid_integral(timestamps: tuple[int, ...], values: tuple[float, ...], scale: float = 1.0) -> float:
    """Trapezoidal time integral in seconds * value * scale."""
    total = 0.0
    for i in range(1, len(timestamps)):
        dt_s = timestamps[i] - timestamps[i - 1]
        if dt_s <= 0:
            continue
        total += 0.5 * (values[i - 1] + values[i]) * dt_s * scale
    return total


# ---------------------------------------------------------------------------
# 1. Electrical Power Consistency: P = V * I / 1000
# ---------------------------------------------------------------------------
def check_electrical_power_consistency(
    series_map: dict[str, list[tuple[int, float]]],
    op_state: OperatingStateEstimate,
    *,
    declared_units: dict[str, str] | None = None,
    vehicle_params: dict[str, Any] | None = None,
) -> PhysicsResidual:
    req = ("pack_voltage_v", "pack_current_a", "pack_power_kw")
    params = vehicle_params or {}
    sign_conv = params.get("current_sign_convention")  # "discharge_positive" | "charge_positive" | None
    power_sign_conv = params.get("power_sign_convention")  # same convention if provided

    unit_checks, unit_issues = _check_units_for_signals(series_map, req, declared_units)
    aligned, align_missing = align_signals(series_map, req, min_points=4)
    app = summarize_applicability(
        operating_state=op_state.state,
        unit_checks=unit_checks,
        aligned=aligned,
        parameters={"current_sign_convention": sign_conv, "power_sign_convention": power_sign_conv},
    )

    if unit_issues:
        return _make_residual(
            check_id="electrical_power_consistency",
            title="Electrical power consistency (P = V*I)",
            category="electrical",
            status=STATUS_INCONSISTENT_MEASUREMENT,
            observed_value=None, observed_unit="kW",
            expected_value=None, expected_unit="kW",
            residual=None, tolerance=None,
            tolerance_basis="QUDT/VSS unit validity prerequisite",
            source_signals=req,
            missing_prerequisites=(),
            applicability_conditions=app,
            confidence=0.92,
            evidence_direction="penalizes_trust",
            explanation=f"Unit validation failed before P=VI comparison: {'; '.join(unit_issues)}.",
        )

    if align_missing or aligned is None:
        return _make_residual(
            check_id="electrical_power_consistency",
            title="Electrical power consistency (P = V*I)",
            category="electrical",
            status=STATUS_INDETERMINATE,
            observed_value=None, observed_unit="kW",
            expected_value=None, expected_unit="kW",
            residual=None, tolerance=None,
            tolerance_basis="requires aligned pack_voltage_v, pack_current_a, pack_power_kw",
            source_signals=req,
            missing_prerequisites=tuple(align_missing),
            applicability_conditions=app,
            confidence=0.0,
            evidence_direction="neutral",
            explanation="Indeterminate: electrical power consistency requires aligned voltage, current, and power channels.",
        )

    vs = aligned.values["pack_voltage_v"]
    cs = aligned.values["pack_current_a"]
    ps = aligned.values["pack_power_kw"]

    # If both sign conventions are explicitly provided, compare signed P vs signed V*I;
    # otherwise compare magnitudes |P| vs |V*I|/1000 so we never invent a sign convention.
    signed_mode = bool(sign_conv and power_sign_conv)
    sign_mult = 1.0 if (not signed_mode or sign_conv == power_sign_conv) else -1.0

    obs_list = list(ps) if signed_mode else [abs(p) for p in ps]
    exp_list = [sign_mult * (v * c) / 1000.0 for v, c in zip(vs, cs)] if signed_mode else [abs(v * c) / 1000.0 for v, c in zip(vs, cs)]

    active_idx = [i for i in range(len(obs_list)) if max(abs(obs_list[i]), abs(exp_list[i])) >= 1.0]
    if len(active_idx) < 3:
        return _make_residual(
            check_id="electrical_power_consistency",
            title="Electrical power consistency (P = V*I)",
            category="electrical",
            status=STATUS_INDETERMINATE,
            observed_value=statistics.median(obs_list), observed_unit="kW",
            expected_value=statistics.median(exp_list), expected_unit="kW",
            residual=0.0, tolerance=1.5,
            tolerance_basis="requires >=3 active samples with |P| or |V*I| >= 1.0 kW",
            source_signals=req,
            missing_prerequisites=("active_electrical_load>=1.0kW",),
            applicability_conditions=app,
            confidence=0.0,
            evidence_direction="neutral",
            explanation="Indeterminate: electrical load near zero (<1 kW) across window; P=VI ratio is uninformative.",
        )

    residuals = [obs_list[i] - exp_list[i] for i in active_idx]
    abs_res = [abs(r) for r in residuals]
    med_obs = statistics.median(obs_list[i] for i in active_idx)
    med_exp = statistics.median(exp_list[i] for i in active_idx)
    med_res = statistics.median(residuals)
    med_abs_res = statistics.median(abs_res)
    scale_ref = max(abs(med_obs), abs(med_exp), 1.0)
    tol = max(1.5, 0.12 * scale_ref)

    viol_frac = sum(1 for i, r in zip(active_idx, abs_res) if r > max(1.5, 0.12 * max(abs(obs_list[i]), abs(exp_list[i])))) / len(active_idx)

    if med_abs_res > tol or viol_frac >= 0.40:
        conf = min(0.96, 0.65 + 0.15 * min(2.0, med_abs_res / tol))
        return _make_residual(
            check_id="electrical_power_consistency",
            title="Electrical power consistency (P = V*I)",
            category="electrical",
            status=STATUS_INCONSISTENT_MEASUREMENT,
            observed_value=med_obs, observed_unit="kW",
            expected_value=med_exp, expected_unit="kW",
            residual=med_res, tolerance=tol,
            tolerance_basis="max(1.5 kW, 12% of active power); magnitude-only when sign convention omitted",
            source_signals=req,
            missing_prerequisites=(),
            applicability_conditions=app,
            confidence=conf,
            evidence_direction="penalizes_trust",
            explanation=(
                f"Observed pack power ({med_obs:.2f} kW) disagrees with V*I ({med_exp:.2f} kW) "
                f"by median |residual|={med_abs_res:.2f} kW (tol={tol:.2f} kW, {viol_frac*100:.0f}% frames outside tolerance)."
            ),
        )

    return _make_residual(
        check_id="electrical_power_consistency",
        title="Electrical power consistency (P = V*I)",
        category="electrical",
        status=STATUS_CONSISTENT,
        observed_value=med_obs, observed_unit="kW",
        expected_value=med_exp, expected_unit="kW",
        residual=med_res, tolerance=tol,
        tolerance_basis="max(1.5 kW, 12% of active power); magnitude-only when sign convention omitted",
        source_signals=req,
        missing_prerequisites=(),
        applicability_conditions=app,
        confidence=0.88,
        evidence_direction="supports_trust",
        explanation=f"Pack power ({med_obs:.2f} kW) matches V*I ({med_exp:.2f} kW) within tolerance (|res|={med_abs_res:.2f} <= {tol:.2f} kW).",
    )


# ---------------------------------------------------------------------------
# 2. SOC / Current Integration Consistency
# ---------------------------------------------------------------------------
def check_soc_current_consistency(
    series_map: dict[str, list[tuple[int, float]]],
    op_state: OperatingStateEstimate,
    *,
    declared_units: dict[str, str] | None = None,
    vehicle_params: dict[str, Any] | None = None,
) -> PhysicsResidual:
    req = ("soc_pct", "pack_current_a", "pack_voltage_v")
    params = vehicle_params or {}
    cap_kwh = params.get("usable_capacity_kwh")
    sign_conv = params.get("current_sign_convention")  # MUST be explicitly "discharge_positive" or "charge_positive"

    unit_checks, unit_issues = _check_units_for_signals(series_map, req, declared_units)
    aligned, align_missing = align_signals(series_map, req, min_points=5)
    app = summarize_applicability(
        operating_state=op_state.state,
        unit_checks=unit_checks,
        aligned=aligned,
        parameters={"usable_capacity_kwh": cap_kwh, "current_sign_convention": sign_conv},
    )

    if unit_issues:
        return _make_residual(
            check_id="soc_current_integration_consistency",
            title="SOC change vs integrated current/energy",
            category="energy_soc",
            status=STATUS_INCONSISTENT_MEASUREMENT,
            observed_value=None, observed_unit="%",
            expected_value=None, expected_unit="%",
            residual=None, tolerance=None,
            tolerance_basis="QUDT/VSS unit validity prerequisite",
            source_signals=req,
            missing_prerequisites=(),
            applicability_conditions=app,
            confidence=0.90,
            evidence_direction="penalizes_trust",
            explanation=f"Unit validation failed for SOC/current integration: {'; '.join(unit_issues)}.",
        )

    missing: list[str] = list(align_missing)
    if cap_kwh is None or not isinstance(cap_kwh, (int, float)) or cap_kwh <= 0:
        missing.append("param:usable_capacity_kwh")
    if sign_conv not in ("discharge_positive", "charge_positive"):
        missing.append("param:current_sign_convention")

    if missing or aligned is None:
        return _make_residual(
            check_id="soc_current_integration_consistency",
            title="SOC change vs integrated current/energy",
            category="energy_soc",
            status=STATUS_INDETERMINATE,
            observed_value=None, observed_unit="%",
            expected_value=None, expected_unit="%",
            residual=None, tolerance=None,
            tolerance_basis="requires usable_capacity_kwh, current_sign_convention, and aligned soc/current/voltage",
            source_signals=req,
            missing_prerequisites=tuple(missing),
            applicability_conditions=app,
            confidence=0.0,
            evidence_direction="neutral",
            explanation=(
                "Indeterminate: SOC/current integration requires known usable battery capacity, "
                f"explicit current sign convention, and aligned telemetry (missing: {', '.join(missing)})."
            ),
        )

    if aligned.duration_s < 120.0:
        return _make_residual(
            check_id="soc_current_integration_consistency",
            title="SOC change vs integrated current/energy",
            category="energy_soc",
            status=STATUS_INDETERMINATE,
            observed_value=None, observed_unit="%",
            expected_value=None, expected_unit="%",
            residual=None, tolerance=None,
            tolerance_basis="requires window duration >= 120 s to overcome BMS SOC quantization",
            source_signals=req,
            missing_prerequisites=(f"duration_s>=120 (got={aligned.duration_s:.0f}s)",),
            applicability_conditions=app,
            confidence=0.0,
            evidence_direction="neutral",
            explanation=f"Indeterminate: window duration ({aligned.duration_s:.0f} s) is too short for SOC coulomb-counting consistency.",
        )

    socs = aligned.values["soc_pct"]
    vs = aligned.values["pack_voltage_v"]
    cs = aligned.values["pack_current_a"]

    # Power in kW; sign convention determines whether +current discharges (reduces SOC) or charges (raises SOC)
    p_kw = tuple((v * c) / 1000.0 for v, c in zip(vs, cs))
    energy_kwh = _trapezoid_integral(aligned.timestamps, p_kw, scale=1.0 / 3600.0)
    # If discharge_positive: positive energy_kwh means SOC should DECREASE -> expected delta_soc = -100 * E / C
    expected_delta_soc = (-100.0 * energy_kwh / float(cap_kwh)) if sign_conv == "discharge_positive" else (100.0 * energy_kwh / float(cap_kwh))
    observed_delta_soc = socs[-1] - socs[0]

    if abs(energy_kwh) < 0.25 and abs(observed_delta_soc) < 1.0:
        return _make_residual(
            check_id="soc_current_integration_consistency",
            title="SOC change vs integrated current/energy",
            category="energy_soc",
            status=STATUS_INDETERMINATE,
            observed_value=observed_delta_soc, observed_unit="%",
            expected_value=expected_delta_soc, expected_unit="%",
            residual=observed_delta_soc - expected_delta_soc,
            tolerance=3.5,
            tolerance_basis="requires |integrated energy| >= 0.25 kWh or |delta_SOC| >= 1.0%",
            source_signals=req,
            missing_prerequisites=("meaningful_energy_throughput>=0.25kWh",),
            applicability_conditions=app,
            confidence=0.0,
            evidence_direction="neutral",
            explanation="Indeterminate: integrated energy (<0.25 kWh) and SOC delta (<1.0%) are within BMS display quantization.",
        )

    res = observed_delta_soc - expected_delta_soc
    tol = max(3.5, 0.25 * max(abs(observed_delta_soc), abs(expected_delta_soc)))

    # Opposite direction with substantial magnitude is a strong measurement/sign/SOC inconsistency
    opposite_sign = (observed_delta_soc * expected_delta_soc < 0) and (max(abs(observed_delta_soc), abs(expected_delta_soc)) >= 3.0)
    if abs(res) > tol or opposite_sign:
        conf = min(0.95, 0.65 + 0.15 * min(2.0, abs(res) / tol))
        return _make_residual(
            check_id="soc_current_integration_consistency",
            title="SOC change vs integrated current/energy",
            category="energy_soc",
            status=STATUS_INCONSISTENT_MEASUREMENT,
            observed_value=observed_delta_soc, observed_unit="%",
            expected_value=expected_delta_soc, expected_unit="%",
            residual=res, tolerance=tol,
            tolerance_basis="max(3.5% SOC, 25% relative) allowing BMS OCV re-estimation & Coulombic efficiency",
            source_signals=req,
            missing_prerequisites=(),
            applicability_conditions=app,
            confidence=conf,
            evidence_direction="penalizes_trust",
            explanation=(
                f"Observed SOC change ({observed_delta_soc:+.2f}%) conflicts with integrated pack energy "
                f"({energy_kwh:+.2f} kWh -> expected {expected_delta_soc:+.2f}% on {cap_kwh} kWh pack; tol={tol:.2f}%)."
            ),
        )

    return _make_residual(
        check_id="soc_current_integration_consistency",
        title="SOC change vs integrated current/energy",
        category="energy_soc",
        status=STATUS_CONSISTENT,
        observed_value=observed_delta_soc, observed_unit="%",
        expected_value=expected_delta_soc, expected_unit="%",
        residual=res, tolerance=tol,
        tolerance_basis="max(3.5% SOC, 25% relative) allowing BMS OCV re-estimation & Coulombic efficiency",
        source_signals=req,
        missing_prerequisites=(),
        applicability_conditions=app,
        confidence=0.86,
        evidence_direction="supports_trust",
        explanation=(
            f"Observed SOC change ({observed_delta_soc:+.2f}%) is consistent with integrated energy "
            f"({expected_delta_soc:+.2f}% expected; |res|={abs(res):.2f}% <= {tol:.2f}%)."
        ),
    )


# ---------------------------------------------------------------------------
# 3. Pack Voltage vs Sum of Cell Voltages Consistency
# ---------------------------------------------------------------------------
def check_pack_cell_voltage_consistency(
    series_map: dict[str, list[tuple[int, float]]],
    op_state: OperatingStateEstimate,
    *,
    declared_units: dict[str, str] | None = None,
    vehicle_params: dict[str, Any] | None = None,
    cell_voltage_frames: list[tuple[int, list[float]]] | None = None,
) -> PhysicsResidual:
    params = vehicle_params or {}
    n_series = params.get("series_cell_count")

    # Option A: direct per-frame cell voltage arrays (e.g., Beihang 110-cell or 85-cell records)
    if cell_voltage_frames and series_map.get("pack_voltage_v"):
        sum_series = [(int(t), float(sum(cells))) for t, cells in cell_voltage_frames if cells]
        aug = dict(series_map)
        aug["_cell_voltage_sum_v"] = sum_series
        unit_checks, unit_issues = _check_units_for_signals(series_map, ("pack_voltage_v",), declared_units)
        aligned, align_missing = align_signals(aug, ("pack_voltage_v", "_cell_voltage_sum_v"), min_points=3)
        app = summarize_applicability(
            operating_state=op_state.state,
            unit_checks=unit_checks,
            aligned=aligned,
            parameters={"cell_count_per_frame": len(cell_voltage_frames[0][1]) if cell_voltage_frames else 0},
        )
        if unit_issues:
            return _make_residual(
                check_id="pack_cell_voltage_consistency",
                title="Pack voltage vs sum of cell voltages",
                category="cell_consistency",
                status=STATUS_INCONSISTENT_MEASUREMENT,
                observed_value=None, observed_unit="V",
                expected_value=None, expected_unit="V",
                residual=None, tolerance=None,
                tolerance_basis="QUDT/VSS unit validity prerequisite",
                source_signals=("pack_voltage_v", "cell_voltages_v"),
                missing_prerequisites=(),
                applicability_conditions=app,
                confidence=0.90,
                evidence_direction="penalizes_trust",
                explanation=f"Unit validation failed for pack/cell voltage check: {'; '.join(unit_issues)}.",
            )
        if align_missing or aligned is None:
            return _make_residual(
                check_id="pack_cell_voltage_consistency",
                title="Pack voltage vs sum of cell voltages",
                category="cell_consistency",
                status=STATUS_INDETERMINATE,
                observed_value=None, observed_unit="V",
                expected_value=None, expected_unit="V",
                residual=None, tolerance=None,
                tolerance_basis="requires aligned pack_voltage_v and individual cell_voltages_v",
                source_signals=("pack_voltage_v", "cell_voltages_v"),
                missing_prerequisites=tuple(align_missing),
                applicability_conditions=app,
                confidence=0.0,
                evidence_direction="neutral",
                explanation="Indeterminate: pack and cell voltage timestamps could not be aligned.",
            )
        obs_vs = aligned.values["pack_voltage_v"]
        exp_vs = aligned.values["_cell_voltage_sum_v"]
        used_sigs = ("pack_voltage_v", "cell_voltages_v")
    elif series_map.get("pack_voltage_v") and series_map.get("cell_voltage_mean_v") and isinstance(n_series, int) and n_series > 0:
        # Option B: explicit series_cell_count * cell_voltage_mean_v
        req = ("pack_voltage_v", "cell_voltage_mean_v")
        unit_checks, unit_issues = _check_units_for_signals(series_map, req, declared_units)
        aligned, align_missing = align_signals(series_map, req, min_points=3)
        app = summarize_applicability(
            operating_state=op_state.state,
            unit_checks=unit_checks,
            aligned=aligned,
            parameters={"series_cell_count": n_series},
        )
        if unit_issues:
            return _make_residual(
                check_id="pack_cell_voltage_consistency",
                title="Pack voltage vs sum of cell voltages",
                category="cell_consistency",
                status=STATUS_INCONSISTENT_MEASUREMENT,
                observed_value=None, observed_unit="V",
                expected_value=None, expected_unit="V",
                residual=None, tolerance=None,
                tolerance_basis="QUDT/VSS unit validity prerequisite",
                source_signals=req,
                missing_prerequisites=(),
                applicability_conditions=app,
                confidence=0.90,
                evidence_direction="penalizes_trust",
                explanation=f"Unit validation failed: {'; '.join(unit_issues)}.",
            )
        if align_missing or aligned is None:
            return _make_residual(
                check_id="pack_cell_voltage_consistency",
                title="Pack voltage vs sum of cell voltages",
                category="cell_consistency",
                status=STATUS_INDETERMINATE,
                observed_value=None, observed_unit="V",
                expected_value=None, expected_unit="V",
                residual=None, tolerance=None,
                tolerance_basis="requires aligned pack_voltage_v and cell_voltage_mean_v with series_cell_count",
                source_signals=req,
                missing_prerequisites=tuple(align_missing),
                applicability_conditions=app,
                confidence=0.0,
                evidence_direction="neutral",
                explanation="Indeterminate: insufficient aligned pack/cell voltage samples.",
            )
        obs_vs = aligned.values["pack_voltage_v"]
        exp_vs = tuple(v * n_series for v in aligned.values["cell_voltage_mean_v"])
        used_sigs = req
    else:
        missing = []
        if not series_map.get("pack_voltage_v"):
            missing.append("signal:pack_voltage_v")
        if not cell_voltage_frames:
            if not series_map.get("cell_voltage_mean_v"):
                missing.append("signal:cell_voltages_v|cell_voltage_mean_v")
            if not (isinstance(n_series, int) and n_series > 0):
                missing.append("param:series_cell_count")
        app = summarize_applicability(
            operating_state=op_state.state,
            unit_checks={},
            aligned=None,
            parameters={"series_cell_count": n_series},
        )
        return _make_residual(
            check_id="pack_cell_voltage_consistency",
            title="Pack voltage vs sum of cell voltages",
            category="cell_consistency",
            status=STATUS_INDETERMINATE,
            observed_value=None, observed_unit="V",
            expected_value=None, expected_unit="V",
            residual=None, tolerance=None,
            tolerance_basis="requires individual cell voltages or explicit series_cell_count + cell_voltage_mean_v",
            source_signals=("pack_voltage_v",),
            missing_prerequisites=tuple(missing),
            applicability_conditions=app,
            confidence=0.0,
            evidence_direction="neutral",
            explanation=f"Indeterminate: pack-vs-cell voltage sum check missing prerequisites ({', '.join(missing)}).",
        )

    residuals = [o - e for o, e in zip(obs_vs, exp_vs)]
    med_obs = statistics.median(obs_vs)
    med_exp = statistics.median(exp_vs)
    med_res = statistics.median(residuals)
    med_abs = statistics.median(abs(r) for r in residuals)
    tol = max(5.0, 0.03 * max(abs(med_obs), abs(med_exp), 1.0))

    if med_abs > tol:
        conf = min(0.96, 0.70 + 0.15 * min(2.0, med_abs / tol))
        return _make_residual(
            check_id="pack_cell_voltage_consistency",
            title="Pack voltage vs sum of cell voltages",
            category="cell_consistency",
            status=STATUS_INCONSISTENT_MEASUREMENT,
            observed_value=med_obs, observed_unit="V",
            expected_value=med_exp, expected_unit="V",
            residual=med_res, tolerance=tol,
            tolerance_basis="max(5.0 V, 3% of pack voltage) for busbar drop + ADC tolerance",
            source_signals=used_sigs,
            missing_prerequisites=(),
            applicability_conditions=app,
            confidence=conf,
            evidence_direction="penalizes_trust",
            explanation=(
                f"Measured pack voltage ({med_obs:.2f} V) differs from cell-voltage sum ({med_exp:.2f} V) "
                f"by {med_res:+.2f} V (tol={tol:.2f} V), indicating pack/cell voltage measurement inconsistency."
            ),
        )

    return _make_residual(
        check_id="pack_cell_voltage_consistency",
        title="Pack voltage vs sum of cell voltages",
        category="cell_consistency",
        status=STATUS_CONSISTENT,
        observed_value=med_obs, observed_unit="V",
        expected_value=med_exp, expected_unit="V",
        residual=med_res, tolerance=tol,
        tolerance_basis="max(5.0 V, 3% of pack voltage) for busbar drop + ADC tolerance",
        source_signals=used_sigs,
        missing_prerequisites=(),
        applicability_conditions=app,
        confidence=0.90,
        evidence_direction="supports_trust",
        explanation=f"Pack voltage ({med_obs:.2f} V) matches summed cell voltages ({med_exp:.2f} V) within {tol:.2f} V.",
    )


# ---------------------------------------------------------------------------
# 4. Cell Voltage Imbalance (max - min cell voltage)
# ---------------------------------------------------------------------------
def check_cell_voltage_imbalance(
    series_map: dict[str, list[tuple[int, float]]],
    op_state: OperatingStateEstimate,
    *,
    declared_units: dict[str, str] | None = None,
    cell_voltage_frames: list[tuple[int, list[float]]] | None = None,
) -> PhysicsResidual:
    spread_pts: list[tuple[int, float]] = []
    used_sigs: tuple[str, ...] = ()
    unit_checks: dict[str, UnitCheckResult] = {}
    unit_issues: list[str] = []

    if series_map.get("cell_voltage_spread_mv"):
        used_sigs = ("cell_voltage_spread_mv",)
        unit_checks, unit_issues = _check_units_for_signals(series_map, used_sigs, declared_units)
        spread_pts = [(int(t), float(v)) for t, v in series_map["cell_voltage_spread_mv"]]
    elif cell_voltage_frames:
        used_sigs = ("cell_voltages_v",)
        for t, cells in cell_voltage_frames:
            if len(cells) >= 2:
                spread_pts.append((int(t), (max(cells) - min(cells)) * 1000.0))
    elif series_map.get("cell_voltage_max_v") and series_map.get("cell_voltage_min_v"):
        used_sigs = ("cell_voltage_max_v", "cell_voltage_min_v")
        unit_checks, unit_issues = _check_units_for_signals(series_map, used_sigs, declared_units)
        al, _ = align_signals(series_map, used_sigs, min_points=3)
        if al is not None:
            spread_pts = [
                (t, (hi - lo) * 1000.0)
                for t, hi, lo in zip(al.timestamps, al.values["cell_voltage_max_v"], al.values["cell_voltage_min_v"])
            ]

    app = summarize_applicability(
        operating_state=op_state.state,
        unit_checks=unit_checks,
        aligned=None,
        parameters={"sample_count": len(spread_pts)},
    )

    if unit_issues:
        return _make_residual(
            check_id="cell_voltage_imbalance",
            title="Cell voltage imbalance (V_max - V_min)",
            category="cell_consistency",
            status=STATUS_INCONSISTENT_MEASUREMENT,
            observed_value=None, observed_unit="mV",
            expected_value=80.0, expected_unit="mV",
            residual=None, tolerance=80.0,
            tolerance_basis="QUDT/VSS unit validity prerequisite",
            source_signals=used_sigs or ("cell_voltage_spread_mv",),
            missing_prerequisites=(),
            applicability_conditions=app,
            confidence=0.90,
            evidence_direction="penalizes_trust",
            explanation=f"Unit/bound validation failed for cell voltage imbalance: {'; '.join(unit_issues)}.",
        )

    if len(spread_pts) < 3:
        return _make_residual(
            check_id="cell_voltage_imbalance",
            title="Cell voltage imbalance (V_max - V_min)",
            category="cell_consistency",
            status=STATUS_INDETERMINATE,
            observed_value=None, observed_unit="mV",
            expected_value=None, expected_unit="mV",
            residual=None, tolerance=None,
            tolerance_basis="requires >=3 samples of cell_voltage_spread_mv or individual cell voltages",
            source_signals=used_sigs or ("cell_voltage_spread_mv",),
            missing_prerequisites=("signal:cell_voltage_spread_mv|cell_voltages_v",),
            applicability_conditions=app,
            confidence=0.0,
            evidence_direction="neutral",
            explanation="Indeterminate: cell-level voltage spread telemetry is unavailable (<3 samples).",
        )

    vals = [v for _, v in spread_pts]
    if any(v < 0.0 or v > 2500.0 for v in vals):
        bad = [v for v in vals if v < 0.0 or v > 2500.0]
        return _make_residual(
            check_id="cell_voltage_imbalance",
            title="Cell voltage imbalance (V_max - V_min)",
            category="cell_consistency",
            status=STATUS_INCONSISTENT_MEASUREMENT,
            observed_value=max(vals), observed_unit="mV",
            expected_value=80.0, expected_unit="mV",
            residual=max(vals) - 80.0, tolerance=80.0,
            tolerance_basis="physical lithium-ion cell spread envelope [0, 2500 mV]",
            source_signals=used_sigs,
            missing_prerequisites=(),
            applicability_conditions=app,
            confidence=0.93,
            evidence_direction="penalizes_trust",
            explanation=f"Unphysical cell voltage spread detected ({len(bad)} samples outside [0, 2500 mV]).",
        )

    max_sp = max(vals)
    p90_sp = sorted(vals)[int(0.9 * (len(vals) - 1))]
    tol_mv = 100.0 if op_state.state == "FAST_CHARGING" else 80.0

    if max_sp >= tol_mv:
        # Distinguish genuine sustained/progressive imbalance from isolated 1-point impossible teleport
        above_n = sum(1 for v in vals if v >= tol_mv)
        if above_n == 1 and len(vals) >= 8 and (max_sp - statistics.median(vals)) > 400.0:
            return _make_residual(
                check_id="cell_voltage_imbalance",
                title="Cell voltage imbalance (V_max - V_min)",
                category="cell_consistency",
                status=STATUS_INCONSISTENT_MEASUREMENT,
                observed_value=max_sp, observed_unit="mV",
                expected_value=tol_mv, expected_unit="mV",
                residual=max_sp - tol_mv, tolerance=tol_mv,
                tolerance_basis="single-sample >400 mV transient spike inconsistent with cell electrochemistry",
                source_signals=used_sigs,
                missing_prerequisites=(),
                applicability_conditions=app,
                confidence=0.82,
                evidence_direction="penalizes_trust",
                explanation=f"Isolated single-sample spike ({max_sp:.0f} mV vs median {statistics.median(vals):.0f} mV) suggests ADC/CAN glitch.",
            )
        conf = min(0.96, 0.72 + 0.12 * min(2.0, (max_sp - tol_mv) / 100.0))
        return _make_residual(
            check_id="cell_voltage_imbalance",
            title="Cell voltage imbalance (V_max - V_min)",
            category="cell_consistency",
            status=STATUS_ABNORMAL_VEHICLE_STATE,
            observed_value=max_sp, observed_unit="mV",
            expected_value=tol_mv, expected_unit="mV",
            residual=max_sp - tol_mv, tolerance=tol_mv,
            tolerance_basis=f"healthy BMS cell balance envelope <= {tol_mv:.0f} mV in {op_state.state}",
            source_signals=used_sigs,
            missing_prerequisites=(),
            applicability_conditions=app,
            confidence=conf,
            evidence_direction="supports_vehicle_fault",
            explanation=(
                f"Sustained cell voltage imbalance observed (max {max_sp:.1f} mV, p90 {p90_sp:.1f} mV vs "
                f"envelope <= {tol_mv:.0f} mV across {above_n}/{len(vals)} samples)."
            ),
        )

    return _make_residual(
        check_id="cell_voltage_imbalance",
        title="Cell voltage imbalance (V_max - V_min)",
        category="cell_consistency",
        status=STATUS_CONSISTENT,
        observed_value=max_sp, observed_unit="mV",
        expected_value=tol_mv, expected_unit="mV",
        residual=max(0.0, max_sp - tol_mv), tolerance=tol_mv,
        tolerance_basis=f"healthy BMS cell balance envelope <= {tol_mv:.0f} mV in {op_state.state}",
        source_signals=used_sigs,
        missing_prerequisites=(),
        applicability_conditions=app,
        confidence=0.88,
        evidence_direction="supports_trust",
        explanation=f"Cell voltage spread (max {max_sp:.1f} mV) remains within healthy envelope (<= {tol_mv:.0f} mV).",
    )


# ---------------------------------------------------------------------------
# 5. Cell Temperature Spread (T_max - T_min)
# ---------------------------------------------------------------------------
def check_cell_temperature_spread(
    series_map: dict[str, list[tuple[int, float]]],
    op_state: OperatingStateEstimate,
    *,
    declared_units: dict[str, str] | None = None,
    cell_temp_frames: list[tuple[int, list[float]]] | None = None,
) -> PhysicsResidual:
    spread_pts: list[tuple[int, float]] = []
    used_sigs: tuple[str, ...] = ()
    unit_checks: dict[str, UnitCheckResult] = {}
    unit_issues: list[str] = []

    if series_map.get("cell_temp_spread_c"):
        used_sigs = ("cell_temp_spread_c",)
        unit_checks, unit_issues = _check_units_for_signals(series_map, used_sigs, declared_units)
        spread_pts = [(int(t), float(v)) for t, v in series_map["cell_temp_spread_c"]]
    elif cell_temp_frames:
        used_sigs = ("cell_temps_c",)
        for t, temps in cell_temp_frames:
            if len(temps) >= 2:
                spread_pts.append((int(t), max(temps) - min(temps)))
    elif series_map.get("cell_temp_max_c") and series_map.get("cell_temp_min_c"):
        used_sigs = ("cell_temp_max_c", "cell_temp_min_c")
        unit_checks, unit_issues = _check_units_for_signals(series_map, used_sigs, declared_units)
        al, _ = align_signals(series_map, used_sigs, min_points=3)
        if al is not None:
            spread_pts = [
                (t, hi - lo)
                for t, hi, lo in zip(al.timestamps, al.values["cell_temp_max_c"], al.values["cell_temp_min_c"])
            ]

    app = summarize_applicability(
        operating_state=op_state.state,
        unit_checks=unit_checks,
        aligned=None,
        parameters={"sample_count": len(spread_pts)},
    )

    if unit_issues:
        return _make_residual(
            check_id="cell_temperature_spread",
            title="Cell temperature spread (T_max - T_min)",
            category="thermal",
            status=STATUS_INCONSISTENT_MEASUREMENT,
            observed_value=None, observed_unit="degC",
            expected_value=8.0, expected_unit="degC",
            residual=None, tolerance=8.0,
            tolerance_basis="QUDT/VSS unit validity prerequisite",
            source_signals=used_sigs or ("cell_temp_spread_c",),
            missing_prerequisites=(),
            applicability_conditions=app,
            confidence=0.90,
            evidence_direction="penalizes_trust",
            explanation=f"Unit validation failed for cell temperature spread: {'; '.join(unit_issues)}.",
        )

    if len(spread_pts) < 3:
        return _make_residual(
            check_id="cell_temperature_spread",
            title="Cell temperature spread (T_max - T_min)",
            category="thermal",
            status=STATUS_INDETERMINATE,
            observed_value=None, observed_unit="degC",
            expected_value=None, expected_unit="degC",
            residual=None, tolerance=None,
            tolerance_basis="requires multi-probe cell temperatures (cell_temp_spread_c or >=2 probes)",
            source_signals=used_sigs or ("cell_temp_spread_c",),
            missing_prerequisites=("signal:cell_temp_spread_c|cell_temps_c",),
            applicability_conditions=app,
            confidence=0.0,
            evidence_direction="neutral",
            explanation="Indeterminate: multi-probe cell temperature spread telemetry is unavailable.",
        )

    vals = [v for _, v in spread_pts]
    if any(v < 0.0 or v > 80.0 for v in vals):
        return _make_residual(
            check_id="cell_temperature_spread",
            title="Cell temperature spread (T_max - T_min)",
            category="thermal",
            status=STATUS_INCONSISTENT_MEASUREMENT,
            observed_value=max(vals), observed_unit="degC",
            expected_value=8.0, expected_unit="degC",
            residual=max(vals) - 8.0, tolerance=8.0,
            tolerance_basis="physical pack thermal gradient range [0, 80 degC]",
            source_signals=used_sigs,
            missing_prerequisites=(),
            applicability_conditions=app,
            confidence=0.90,
            evidence_direction="penalizes_trust",
            explanation="Cell temperature spread contains unphysical values outside [0, 80 degC] (negative or >80 degC).",
        )

    max_dt = max(vals)
    tol_c = 12.0 if op_state.state == "FAST_CHARGING" else 8.0
    if max_dt >= tol_c:
        conf = min(0.95, 0.70 + 0.12 * min(2.0, (max_dt - tol_c) / 6.0))
        return _make_residual(
            check_id="cell_temperature_spread",
            title="Cell temperature spread (T_max - T_min)",
            category="thermal",
            status=STATUS_ABNORMAL_VEHICLE_STATE,
            observed_value=max_dt, observed_unit="degC",
            expected_value=tol_c, expected_unit="degC",
            residual=max_dt - tol_c, tolerance=tol_c,
            tolerance_basis=f"pack thermal non-uniformity envelope <= {tol_c:.1f} degC in {op_state.state}",
            source_signals=used_sigs,
            missing_prerequisites=(),
            applicability_conditions=app,
            confidence=conf,
            evidence_direction="supports_vehicle_fault",
            explanation=f"Elevated pack thermal gradient observed (max T_max - T_min = {max_dt:.1f} degC > {tol_c:.1f} degC).",
        )

    return _make_residual(
        check_id="cell_temperature_spread",
        title="Cell temperature spread (T_max - T_min)",
        category="thermal",
        status=STATUS_CONSISTENT,
        observed_value=max_dt, observed_unit="degC",
        expected_value=tol_c, expected_unit="degC",
        residual=max(0.0, max_dt - tol_c), tolerance=tol_c,
        tolerance_basis=f"pack thermal non-uniformity envelope <= {tol_c:.1f} degC in {op_state.state}",
        source_signals=used_sigs,
        missing_prerequisites=(),
        applicability_conditions=app,
        confidence=0.86,
        evidence_direction="supports_trust",
        explanation=f"Cell temperature spread (max {max_dt:.1f} degC) is within uniform thermal envelope (<= {tol_c:.1f} degC).",
    )


# ---------------------------------------------------------------------------
# 6. Thermal Change vs Operating Load Consistency
# ---------------------------------------------------------------------------
def check_thermal_load_consistency(
    series_map: dict[str, list[tuple[int, float]]],
    op_state: OperatingStateEstimate,
    *,
    declared_units: dict[str, str] | None = None,
) -> PhysicsResidual:
    temp_pts = series_map.get("battery_temp_c") or []
    load_sigs = tuple(s for s in ("pack_current_a", "pack_power_kw", "compressor_power_w", "speed_kmh", "ambient_temp_c") if series_map.get(s))
    used_sigs = ("battery_temp_c",) + load_sigs

    unit_checks, unit_issues = _check_units_for_signals(series_map, ("battery_temp_c",), declared_units)
    t_sorted = sorted(((int(t), float(v)) for t, v in temp_pts), key=lambda x: x[0]) if temp_pts else []
    dur_s = float(t_sorted[-1][0] - t_sorted[0][0]) if len(t_sorted) >= 2 else 0.0
    app = summarize_applicability(
        operating_state=op_state.state,
        unit_checks=unit_checks,
        aligned=None,
        parameters={"temp_samples": len(t_sorted), "duration_s": round(dur_s, 1), "load_channels": list(load_sigs)},
    )

    if unit_issues:
        return _make_residual(
            check_id="thermal_load_consistency",
            title="Thermal behaviour vs operating load",
            category="thermal",
            status=STATUS_INCONSISTENT_MEASUREMENT,
            observed_value=None, observed_unit="degC",
            expected_value=None, expected_unit="degC",
            residual=None, tolerance=None,
            tolerance_basis="QUDT/VSS unit validity prerequisite",
            source_signals=used_sigs,
            missing_prerequisites=(),
            applicability_conditions=app,
            confidence=0.92,
            evidence_direction="penalizes_trust",
            explanation=f"Battery temperature failed unit/physical validity: {'; '.join(unit_issues)}.",
        )

    missing: list[str] = []
    if len(t_sorted) < 4:
        missing.append(f"signal:battery_temp_c (need>=4, got={len(t_sorted)})")
    if dur_s < 120.0:
        missing.append(f"duration_s>=120 (got={dur_s:.0f}s)")
    if not any(s in load_sigs for s in ("pack_current_a", "pack_power_kw", "speed_kmh")):
        missing.append("signal:pack_current_a|pack_power_kw|speed_kmh")

    if missing:
        return _make_residual(
            check_id="thermal_load_consistency",
            title="Thermal behaviour vs operating load",
            category="thermal",
            status=STATUS_INDETERMINATE,
            observed_value=None, observed_unit="degC",
            expected_value=None, expected_unit="degC",
            residual=None, tolerance=None,
            tolerance_basis="requires >=4 battery_temp_c samples over >=120 s plus operating load context",
            source_signals=used_sigs,
            missing_prerequisites=tuple(missing),
            applicability_conditions=app,
            confidence=0.0,
            evidence_direction="neutral",
            explanation=f"Indeterminate: thermal-vs-load consistency missing prerequisites ({', '.join(missing)}).",
        )

    t_vals = [v for _, v in t_sorted]
    delta_t = t_vals[-1] - t_vals[0]
    max_t = max(t_vals)
    rate_c_per_min = delta_t / max(dur_s / 60.0, 1e-6)
    # Only treat large steps as instantaneous thermistor teleports when samples are close in time (<=300 s);
    # multi-hour parked gaps across days legitimately cool down between trips.
    short_steps = [
        abs(t_sorted[i][1] - t_sorted[i - 1][1])
        for i in range(1, len(t_sorted))
        if 0 < (t_sorted[i][0] - t_sorted[i - 1][0]) <= 300
    ]
    max_step = max(short_steps) if short_steps else 0.0

    # 1. Unphysical instantaneous thermistor teleport (>25 C single step or >4 C/min cooling without cryogenic sink)
    if max_step > 25.0 or rate_c_per_min < -4.0:
        return _make_residual(
            check_id="thermal_load_consistency",
            title="Thermal behaviour vs operating load",
            category="thermal",
            status=STATUS_INCONSISTENT_MEASUREMENT,
            observed_value=rate_c_per_min, observed_unit="degC/min",
            expected_value=0.0, expected_unit="degC/min",
            residual=rate_c_per_min, tolerance=4.0,
            tolerance_basis="thermal mass slew limit (step <= 25 degC, cooling rate >= -4.0 degC/min)",
            source_signals=used_sigs,
            missing_prerequisites=(),
            applicability_conditions=app,
            confidence=0.90,
            evidence_direction="penalizes_trust",
            explanation=f"Unphysical thermal slew observed (max step {max_step:.1f} degC, rate {rate_c_per_min:+.2f} degC/min).",
        )

    # Compute electrical load context
    cur_pts = series_map.get("pack_current_a") or []
    pwr_pts = series_map.get("pack_power_kw") or []
    amb_pts = series_map.get("ambient_temp_c") or []
    comp_pts = series_map.get("compressor_power_w") or []

    max_cur = max((abs(v) for _, v in cur_pts), default=None)
    max_pwr = max((abs(v) for _, v in pwr_pts), default=None)
    med_amb = statistics.median(v for _, v in amb_pts) if amb_pts else None
    max_comp = max((v for _, v in comp_pts), default=None)

    low_elec_load = (
        op_state.state != "FAST_CHARGING"
        and (max_cur is None or max_cur < 40.0)
        and (max_pwr is None or max_pwr < 18.0)
        and (max_cur is not None or max_pwr is not None)
    )
    mild_ambient = med_amb is None or med_amb <= 30.0

    # Conservative expected max delta_T under low electrical load: <= +5.0 degC
    if low_elec_load and mild_ambient and (delta_t >= 6.0 or (max_t >= 50.0 and (max_comp is None or max_comp < 400.0))):
        expected_max_dt = 5.0
        conf = min(0.92, 0.70 + 0.08 * min(2.5, max(delta_t - expected_max_dt, max_t - 48.0) / 4.0))
        return _make_residual(
            check_id="thermal_load_consistency",
            title="Thermal behaviour vs operating load",
            category="thermal",
            status=STATUS_ABNORMAL_VEHICLE_STATE,
            observed_value=delta_t, observed_unit="degC",
            expected_value=expected_max_dt, expected_unit="degC",
            residual=delta_t - expected_max_dt, tolerance=expected_max_dt,
            tolerance_basis="lumped pack thermal envelope under low electrical load (<40 A / <18 kW)",
            source_signals=used_sigs,
            missing_prerequisites=(),
            applicability_conditions=app,
            confidence=conf,
            evidence_direction="supports_vehicle_fault",
            explanation=(
                f"Unexpected thermal rise (delta_T={delta_t:+.1f} degC, max={max_t:.1f} degC) despite low electrical "
                f"load (max_I={max_cur if max_cur is not None else 'n/a'} A, op={op_state.state}); "
                "consistent with impaired heat rejection or internal heat generation (not a standalone root-cause claim)."
            ),
        )

    # High temperature during sustained high load or fast charging is physically consistent
    return _make_residual(
        check_id="thermal_load_consistency",
        title="Thermal behaviour vs operating load",
        category="thermal",
        status=STATUS_CONSISTENT,
        observed_value=delta_t, observed_unit="degC",
        expected_value=0.0, expected_unit="degC",
        residual=delta_t, tolerance=max(6.0, 15.0 if op_state.state == "FAST_CHARGING" else 8.0),
        tolerance_basis="lumped thermal envelope conditioned on operating state and electrical load",
        source_signals=used_sigs,
        missing_prerequisites=(),
        applicability_conditions=app,
        confidence=0.84,
        evidence_direction="supports_trust",
        explanation=(
            f"Thermal trajectory (delta_T={delta_t:+.1f} degC, max={max_t:.1f} degC) is physically consistent "
            f"with operating state {op_state.state} and observed load."
        ),
    )


# ---------------------------------------------------------------------------
# 7. Speed / Distance Kinematic Consistency
# ---------------------------------------------------------------------------
def check_speed_distance_consistency(
    series_map: dict[str, list[tuple[int, float]]],
    op_state: OperatingStateEstimate,
    *,
    declared_units: dict[str, str] | None = None,
) -> PhysicsResidual:
    dist_sig = "odometer_km" if series_map.get("odometer_km") else ("distance_km" if series_map.get("distance_km") else None)
    if dist_sig is None or not series_map.get("speed_kmh"):
        missing = []
        if not series_map.get("speed_kmh"):
            missing.append("signal:speed_kmh")
        if dist_sig is None:
            missing.append("signal:odometer_km|distance_km")
        app = summarize_applicability(operating_state=op_state.state, unit_checks={}, aligned=None)
        return _make_residual(
            check_id="speed_distance_kinematic_consistency",
            title="Integrated speed vs measured distance",
            category="kinematic",
            status=STATUS_INDETERMINATE,
            observed_value=None, observed_unit="km",
            expected_value=None, expected_unit="km",
            residual=None, tolerance=None,
            tolerance_basis="requires aligned speed_kmh and odometer_km/distance_km",
            source_signals=("speed_kmh",),
            missing_prerequisites=tuple(missing),
            applicability_conditions=app,
            confidence=0.0,
            evidence_direction="neutral",
            explanation=f"Indeterminate: kinematic speed-vs-distance check missing prerequisites ({', '.join(missing)}).",
        )

    # Filter known invalid CAN sentinel values on frame 0 (e.g. 0xFFFFFFFF/1000) ONLY if flagged cleanly,
    # otherwise flag out-of-range values as measurement inconsistency.
    raw_dist = [(int(t), float(v)) for t, v in series_map[dist_sig]]
    clean_dist = [(t, v) for t, v in raw_dist if 0.0 <= v < _ODOMETER_INVALID_SENTINEL_KM]
    filtered_sentinels = len(raw_dist) - len(clean_dist)
    aug = dict(series_map)
    aug[dist_sig] = clean_dist

    req = ("speed_kmh", dist_sig)
    unit_checks, unit_issues = _check_units_for_signals(aug, req, declared_units)
    aligned, align_missing = align_signals(aug, req, min_points=4)
    app = summarize_applicability(
        operating_state=op_state.state,
        unit_checks=unit_checks,
        aligned=aligned,
        parameters={"filtered_can_sentinels": filtered_sentinels},
    )

    if unit_issues:
        return _make_residual(
            check_id="speed_distance_kinematic_consistency",
            title="Integrated speed vs measured distance",
            category="kinematic",
            status=STATUS_INCONSISTENT_MEASUREMENT,
            observed_value=None, observed_unit="km",
            expected_value=None, expected_unit="km",
            residual=None, tolerance=None,
            tolerance_basis="QUDT/VSS unit validity prerequisite",
            source_signals=req,
            missing_prerequisites=(),
            applicability_conditions=app,
            confidence=0.92,
            evidence_direction="penalizes_trust",
            explanation=f"Unit/range validation failed for kinematic check: {'; '.join(unit_issues)}.",
        )

    if align_missing or aligned is None or aligned.duration_s < 60.0:
        miss = list(align_missing)
        if aligned is not None and aligned.duration_s < 60.0:
            miss.append(f"duration_s>=60 (got={aligned.duration_s:.0f}s)")
        return _make_residual(
            check_id="speed_distance_kinematic_consistency",
            title="Integrated speed vs measured distance",
            category="kinematic",
            status=STATUS_INDETERMINATE,
            observed_value=None, observed_unit="km",
            expected_value=None, expected_unit="km",
            residual=None, tolerance=None,
            tolerance_basis="requires >=4 aligned samples over >=60 s",
            source_signals=req,
            missing_prerequisites=tuple(miss),
            applicability_conditions=app,
            confidence=0.0,
            evidence_direction="neutral",
            explanation=f"Indeterminate: insufficient aligned speed/distance window ({', '.join(miss)}).",
        )

    spds = aligned.values["speed_kmh"]
    dists = aligned.values[dist_sig]
    expected_km = _trapezoid_integral(aligned.timestamps, spds, scale=1.0 / 3600.0)
    observed_km = dists[-1] - dists[0]

    # Backward odometer rollback or impossible speed (>260 km/h implied by odometer)
    if observed_km < -0.05 or (observed_km / max(aligned.duration_s / 3600.0, 1e-6)) > 260.0:
        return _make_residual(
            check_id="speed_distance_kinematic_consistency",
            title="Integrated speed vs measured distance",
            category="kinematic",
            status=STATUS_INCONSISTENT_MEASUREMENT,
            observed_value=observed_km, observed_unit="km",
            expected_value=expected_km, expected_unit="km",
            residual=observed_km - expected_km, tolerance=max(0.15, 0.12 * max(expected_km, 0.1)),
            tolerance_basis="monotonic non-negative odometer <= 260 km/h implied average speed",
            source_signals=req,
            missing_prerequisites=(),
            applicability_conditions=app,
            confidence=0.95,
            evidence_direction="penalizes_trust",
            explanation=f"Unphysical odometer delta ({observed_km:+.3f} km over {aligned.duration_s:.0f} s vs {expected_km:.3f} km integrated speed).",
        )

    if max(expected_km, observed_km) < 0.25:
        if abs(observed_km - expected_km) <= 0.15:
            return _make_residual(
                check_id="speed_distance_kinematic_consistency",
                title="Integrated speed vs measured distance",
                category="kinematic",
                status=STATUS_CONSISTENT,
                observed_value=observed_km, observed_unit="km",
                expected_value=expected_km, expected_unit="km",
                residual=observed_km - expected_km, tolerance=0.15,
                tolerance_basis="stationary kinematic agreement <= 0.15 km",
                source_signals=req,
                missing_prerequisites=(),
                applicability_conditions=app,
                confidence=0.80,
                evidence_direction="supports_trust",
                explanation=f"Vehicle stationary: integrated speed ({expected_km:.3f} km) matches odometer delta ({observed_km:.3f} km).",
            )
        return _make_residual(
            check_id="speed_distance_kinematic_consistency",
            title="Integrated speed vs measured distance",
            category="kinematic",
            status=STATUS_INDETERMINATE,
            observed_value=observed_km, observed_unit="km",
            expected_value=expected_km, expected_unit="km",
            residual=observed_km - expected_km, tolerance=0.15,
            tolerance_basis="requires >=0.25 km travel for kinematic scale comparison",
            source_signals=req,
            missing_prerequisites=("travel_distance>=0.25km",),
            applicability_conditions=app,
            confidence=0.0,
            evidence_direction="neutral",
            explanation="Indeterminate: travel distance <0.25 km is below odometer resolution.",
        )

    res = observed_km - expected_km
    tol = max(0.20, 0.15 * max(observed_km, expected_km))
    if abs(res) > tol:
        conf = min(0.95, 0.68 + 0.15 * min(2.0, abs(res) / tol))
        return _make_residual(
            check_id="speed_distance_kinematic_consistency",
            title="Integrated speed vs measured distance",
            category="kinematic",
            status=STATUS_INCONSISTENT_MEASUREMENT,
            observed_value=observed_km, observed_unit="km",
            expected_value=expected_km, expected_unit="km",
            residual=res, tolerance=tol,
            tolerance_basis="max(0.20 km, 15% of travel distance) for tire slip & odometer quantization",
            source_signals=req,
            missing_prerequisites=(),
            applicability_conditions=app,
            confidence=conf,
            evidence_direction="penalizes_trust",
            explanation=(
                f"Measured distance ({observed_km:.2f} km) disagrees with integrated speed ({expected_km:.2f} km) "
                f"by {res:+.2f} km (tol={tol:.2f} km; possible speed/odometer unit or sensor error)."
            ),
        )

    return _make_residual(
        check_id="speed_distance_kinematic_consistency",
        title="Integrated speed vs measured distance",
        category="kinematic",
        status=STATUS_CONSISTENT,
        observed_value=observed_km, observed_unit="km",
        expected_value=expected_km, expected_unit="km",
        residual=res, tolerance=tol,
        tolerance_basis="max(0.20 km, 15% of travel distance) for tire slip & odometer quantization",
        source_signals=req,
        missing_prerequisites=(),
        applicability_conditions=app,
        confidence=0.88,
        evidence_direction="supports_trust",
        explanation=f"Measured distance ({observed_km:.2f} km) matches integrated speed ({expected_km:.2f} km) within {tol:.2f} km.",
    )
