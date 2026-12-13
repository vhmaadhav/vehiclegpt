"""Physics Consistency Engine orchestrator and residual report aggregator.

Runs all 7 conditional physical checks deterministically, aggregates evidence into
trust-side vs vehicle-state-side signals, tracks INDETERMINATE prerequisites for
Next-Best Evidence selection, and computes an unkeyed SHA-256 integrity hash
(corruption detection against accidental modification; not authentication).

Pure Python stdlib (zero external dependencies).
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any

from qsig.dual_axis import OperatingStateEstimate, infer_operating_state

from .applicability import (
    STATUS_ABNORMAL_VEHICLE_STATE,
    STATUS_CONSISTENT,
    STATUS_INCONSISTENT_MEASUREMENT,
    STATUS_INDETERMINATE,
)
from .invariants import (
    PHYSICS_VERSION,
    PhysicsResidual,
    check_cell_temperature_spread,
    check_cell_voltage_imbalance,
    check_electrical_power_consistency,
    check_pack_cell_voltage_consistency,
    check_soc_current_consistency,
    check_speed_distance_consistency,
    check_thermal_load_consistency,
)


@dataclass(frozen=True)
class PhysicsConsistencyReport:
    version: str
    operating_state: str
    residuals: tuple[PhysicsResidual, ...]
    applicable_count: int
    indeterminate_count: int
    consistent_count: int
    measurement_inconsistency_count: int
    vehicle_abnormality_count: int
    trust_penalty: float               # bounded penalty in [0, 0.75] when measurement invariants fail
    abnormality_evidence_boost: float  # bounded boost in [0, 0.45] when physical vehicle abnormalities are confirmed
    supporting_evidence: tuple[str, ...]
    contradictory_evidence: tuple[str, ...]
    recommended_prerequisite_signals: tuple[str, ...]
    elapsed_ms: float
    provenance_sha256: str

    def by_id(self, check_id: str) -> PhysicsResidual | None:
        for r in self.residuals:
            if r.check_id == check_id:
                return r
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "operating_state": self.operating_state,
            "applicable_count": self.applicable_count,
            "indeterminate_count": self.indeterminate_count,
            "consistent_count": self.consistent_count,
            "measurement_inconsistency_count": self.measurement_inconsistency_count,
            "vehicle_abnormality_count": self.vehicle_abnormality_count,
            "trust_penalty": round(self.trust_penalty, 4),
            "abnormality_evidence_boost": round(self.abnormality_evidence_boost, 4),
            "supporting_evidence": list(self.supporting_evidence),
            "contradictory_evidence": list(self.contradictory_evidence),
            "recommended_prerequisite_signals": list(self.recommended_prerequisite_signals),
            "elapsed_ms": round(self.elapsed_ms, 3),
            "provenance_sha256": self.provenance_sha256,
            "residuals": [r.to_dict() for r in self.residuals],
        }


def evaluate_physics_consistency(
    all_series: dict[str, list[tuple[int, float]]],
    *,
    operating_state: OperatingStateEstimate | None = None,
    declared_units: dict[str, str] | None = None,
    vehicle_params: dict[str, Any] | None = None,
    cell_voltage_frames: list[tuple[int, list[float]]] | None = None,
    cell_temp_frames: list[tuple[int, list[float]]] | None = None,
) -> PhysicsConsistencyReport:
    """Run all 7 conditional physical consistency checks and aggregate deterministic evidence."""
    t0 = time.perf_counter()
    op = operating_state or infer_operating_state(all_series)

    checks = (
        check_electrical_power_consistency(
            all_series, op, declared_units=declared_units, vehicle_params=vehicle_params,
        ),
        check_soc_current_consistency(
            all_series, op, declared_units=declared_units, vehicle_params=vehicle_params,
        ),
        check_pack_cell_voltage_consistency(
            all_series, op, declared_units=declared_units, vehicle_params=vehicle_params,
            cell_voltage_frames=cell_voltage_frames,
        ),
        check_cell_voltage_imbalance(
            all_series, op, declared_units=declared_units, cell_voltage_frames=cell_voltage_frames,
        ),
        check_cell_temperature_spread(
            all_series, op, declared_units=declared_units, cell_temp_frames=cell_temp_frames,
        ),
        check_thermal_load_consistency(
            all_series, op, declared_units=declared_units,
        ),
        check_speed_distance_consistency(
            all_series, op, declared_units=declared_units,
        ),
    )

    consistent = [r for r in checks if r.status == STATUS_CONSISTENT]
    meas_bad = [r for r in checks if r.status == STATUS_INCONSISTENT_MEASUREMENT]
    veh_abn = [r for r in checks if r.status == STATUS_ABNORMAL_VEHICLE_STATE]
    indet = [r for r in checks if r.status == STATUS_INDETERMINATE]

    # Bounded trust penalty from physical measurement law violations (never > 0.75)
    trust_penalty = 0.0
    for r in meas_bad:
        trust_penalty += 0.40 * r.confidence
    trust_penalty = min(0.75, trust_penalty)

    # Bounded vehicle abnormality evidence boost when measurement integrity is NOT violated
    abn_boost = 0.0
    if not meas_bad:
        for r in veh_abn:
            abn_boost += 0.25 * r.confidence
        abn_boost = min(0.45, abn_boost)

    supporting: list[str] = []
    contradictory: list[str] = []
    rec_signals: list[str] = []

    for r in consistent:
        supporting.append(f"physics[{r.check_id}]: {r.explanation}")
    for r in veh_abn:
        supporting.append(f"physics_abnormality[{r.check_id}]: {r.explanation}")
    for r in meas_bad:
        contradictory.append(f"physics_violation[{r.check_id}]: {r.explanation}")
    for r in indet:
        for mp in r.missing_prerequisites:
            if mp.startswith("signal:"):
                sig_spec = mp[len("signal:"):].split(" ")[0]
                for cand in sig_spec.split("|"):
                    if cand and cand not in rec_signals:
                        rec_signals.append(cand)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    core = {
        "version": PHYSICS_VERSION,
        "operating_state": op.state,
        "residual_digests": [r.provenance_sha256 for r in checks],
    }
    digest = hashlib.sha256(
        json.dumps(core, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    return PhysicsConsistencyReport(
        version=PHYSICS_VERSION,
        operating_state=op.state,
        residuals=checks,
        applicable_count=len(checks) - len(indet),
        indeterminate_count=len(indet),
        consistent_count=len(consistent),
        measurement_inconsistency_count=len(meas_bad),
        vehicle_abnormality_count=len(veh_abn),
        trust_penalty=round(trust_penalty, 4),
        abnormality_evidence_boost=round(abn_boost, 4),
        supporting_evidence=tuple(supporting),
        contradictory_evidence=tuple(contradictory),
        recommended_prerequisite_signals=tuple(rec_signals[:6]),
        elapsed_ms=round(elapsed_ms, 3),
        provenance_sha256=digest,
    )
