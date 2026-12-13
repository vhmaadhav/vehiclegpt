"""Open-World 5-Outcome Diagnostic Classifier & Calibration (WP5).

Explicit 5-outcome diagnostic vocabulary:
  - KNOWN_NORMAL:      Sufficient trusted evidence confirms normal operation
  - KNOWN_CORRUPTION:  Verified measurement, unit, or physical-law corruption
  - KNOWN_FAULT:       Trusted abnormal state + known fault family sufficiently supported
  - UNKNOWN_CONDITION: High-trust corroborated abnormality exists, but NO known diagnosis is
                       sufficiently supported (triggers EIG Next-Best Evidence!)
  - INDETERMINATE:     Insufficient / sparse / missing-prerequisite evidence to establish
                       either normal or abnormal state reliably

Also provides Leave-One-Fault-Family-Out support and selective risk / coverage curves.

Pure Python stdlib (zero external dependencies).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from diag.hypotheses import DiagnosticReport
from diag.next_evidence import NextBestEvidence
from physics.residuals import PhysicsConsistencyReport
from qsig.dual_axis import (
    HIGH_TRUST_FAULT,
    HIGH_TRUST_NORMAL,
    LOW_TRUST_INVESTIGATE,
    LOW_TRUST_SENSOR_FAULT,
    DualAxisReport,
)

OUTCOME_KNOWN_NORMAL = "KNOWN_NORMAL"
OUTCOME_KNOWN_CORRUPTION = "KNOWN_CORRUPTION"
OUTCOME_KNOWN_FAULT = "KNOWN_FAULT"
OUTCOME_UNKNOWN_CONDITION = "UNKNOWN_CONDITION"
OUTCOME_INDETERMINATE = "INDETERMINATE"

OPEN_WORLD_OUTCOMES = (
    OUTCOME_KNOWN_NORMAL,
    OUTCOME_KNOWN_CORRUPTION,
    OUTCOME_KNOWN_FAULT,
    OUTCOME_UNKNOWN_CONDITION,
    OUTCOME_INDETERMINATE,
)

# Canonical grouping into 5 macro fault families for Leave-One-Fault-Family-Out evaluation
HYPOTHESIS_TO_FAMILY: dict[str, str] = {
    "cell_imbalance_internal_fault": "cell_imbalance",
    "battery_degradation_or_fault": "cell_imbalance",
    "high_charge_discharge_load": "thermal_anomaly",
    "cooling_system_abnormality": "thermal_anomaly",
    "ambient_thermal_effect": "thermal_anomaly",
    "hvac_auxiliary_load": "thermal_anomaly",
    "cold_ambient_effect": "thermal_anomaly",
    "high_speed_aero_drag": "voltage_anomaly",
    "sensor_corruption": "sensor_corruption",
    "unknown_unexplained": "unknown",
}

ALL_KNOWN_FAMILIES = frozenset({"thermal_anomaly", "cell_imbalance", "voltage_anomaly", "sensor_drift", "stuck_sensor"})


@dataclass(frozen=True)
class OpenWorldDecision:
    outcome: str
    known_fault_hypothesis: str | None
    known_fault_family: str | None
    confidence: float
    abnormality_score: float
    measurement_trust: float
    next_best_evidence: tuple[str, ...]
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "known_fault_hypothesis": self.known_fault_hypothesis,
            "known_fault_family": self.known_fault_family,
            "confidence": round(self.confidence, 4),
            "abnormality_score": round(self.abnormality_score, 4),
            "measurement_trust": round(self.measurement_trust, 4),
            "next_best_evidence": list(self.next_best_evidence),
            "rationale": self.rationale,
        }


class OpenWorldClassifier:
    """Separates KNOWN_NORMAL, KNOWN_CORRUPTION, KNOWN_FAULT, UNKNOWN_CONDITION, and INDETERMINATE."""

    def __init__(
        self,
        *,
        allowed_fault_families: frozenset[str] | set[str] = ALL_KNOWN_FAMILIES,
        known_fault_conf_gate: float = 0.58,
        known_fault_margin_gate: float = 0.16,
    ):
        self.allowed_fault_families = frozenset(allowed_fault_families)
        self.known_fault_conf_gate = float(known_fault_conf_gate)
        self.known_fault_margin_gate = float(known_fault_margin_gate)

    def classify(
        self,
        dual_axis: DualAxisReport,
        diag_report: DiagnosticReport,
        *,
        physics_report: PhysicsConsistencyReport | None = None,
        next_evidence: NextBestEvidence | None = None,
        baseline_estimate: Any | None = None,
        required_signals_present: bool = True,
    ) -> OpenWorldDecision:
        t = dual_axis.measurement_trust
        a = max(dual_axis.vehicle_abnormality, float(getattr(baseline_estimate, "abnormality_score", 0.0) or 0.0))

        # Gather signal completeness and reasons across targets
        low_comp = any(sig.quality.completeness < 0.65 for sig in dual_axis.signals.values())
        too_few = any(sig.quality.sample_count < 4 for sig in dual_axis.signals.values())
        unit_bad = any(sig.quality.unit_validity < 0.60 for sig in dual_axis.signals.values())
        stuck_or_spike = any(
            any(k in r for k in ("stuck-at", "flatline", "repeated stale", "outside physical", "spike"))
            for sig in dual_axis.signals.values()
            for r in sig.trust_reasons
        )
        phys_bad = bool(physics_report and physics_report.measurement_inconsistency_count > 0)

        nbe_cands: list[str] = []
        if next_evidence and next_evidence.recommended_signal:
            nbe_cands.append(next_evidence.recommended_signal)
        for nb in dual_axis.next_best_evidence:
            if nb not in nbe_cands:
                nbe_cands.append(nb)

        # 1. Explicit hard unit / physics-law corruption (never masked by sparseness)
        if unit_bad or phys_bad:
            return OpenWorldDecision(
                outcome=OUTCOME_KNOWN_CORRUPTION,
                known_fault_hypothesis="sensor_corruption",
                known_fault_family="sensor_corruption",
                confidence=round(max(0.80, 1.0 - t), 4),
                abnormality_score=round(a, 4),
                measurement_trust=round(t, 4),
                next_best_evidence=tuple(nbe_cands[:3]),
                rationale="Unit mismatch or physical-law measurement inconsistency detected.",
            )

        # 2. Explicit INDETERMINATE: genuine sparse coverage / missing prerequisites / insufficient samples
        if (not required_signals_present) or low_comp or too_few:
            return OpenWorldDecision(
                outcome=OUTCOME_INDETERMINATE,
                known_fault_hypothesis=None,
                known_fault_family=None,
                confidence=round(max(0.5, 1.0 - min(t, 0.5)), 4),
                abnormality_score=round(a, 4),
                measurement_trust=round(t, 4),
                next_best_evidence=tuple(nbe_cands[:3]),
                rationale="Sparse coverage or missing prerequisites prevents establishing normal vs fault state reliably.",
            )

        # 3. Stuck-at / flatline / spike corruption when sample coverage is otherwise adequate
        if stuck_or_spike and dual_axis.quad_state in (LOW_TRUST_SENSOR_FAULT, LOW_TRUST_INVESTIGATE):
            corrupt_kind = "stuck_sensor"
            if corrupt_kind == "stuck_sensor" and "stuck_sensor" not in self.allowed_fault_families:
                return OpenWorldDecision(
                    outcome=OUTCOME_UNKNOWN_CONDITION,
                    known_fault_hypothesis=None,
                    known_fault_family=None,
                    confidence=round(1.0 - t, 4),
                    abnormality_score=round(a, 4),
                    measurement_trust=round(t, 4),
                    next_best_evidence=tuple(nbe_cands[:3]),
                    rationale="Anomalous flatline pattern outside allowed known fault families -> UNKNOWN_CONDITION.",
                )
            return OpenWorldDecision(
                outcome=OUTCOME_KNOWN_CORRUPTION,
                known_fault_hypothesis="sensor_corruption",
                known_fault_family="sensor_corruption",
                confidence=round(max(0.75, 1.0 - t), 4),
                abnormality_score=round(a, 4),
                measurement_trust=round(t, 4),
                next_best_evidence=tuple(nbe_cands[:3]),
                rationale="Stuck-at flatline or unphysical spike corruption detected.",
            )

        # 3. Remaining low-trust without hard corruption/low-completeness -> INDETERMINATE
        if dual_axis.should_abstain:
            return OpenWorldDecision(
                outcome=OUTCOME_INDETERMINATE,
                known_fault_hypothesis=None,
                known_fault_family=None,
                confidence=round(1.0 - t, 4),
                abnormality_score=round(a, 4),
                measurement_trust=round(t, 4),
                next_best_evidence=tuple(nbe_cands[:3]),
                rationale=f"Low measurement trust ({t:.2f}) requires additional corroborating evidence before diagnosis.",
            )

        # 4. High-trust regime: KNOWN_FAULT vs UNKNOWN_CONDITION vs KNOWN_NORMAL
        if dual_axis.quad_state == HIGH_TRUST_FAULT or a >= 0.50:
            # Find highest-ranked specific hypothesis allowed in `self.allowed_fault_families`
            allowed_hyps = [
                h for h in diag_report.ranked_hypotheses
                if h.hypothesis_id not in ("unknown_unexplained", "sensor_corruption")
                and HYPOTHESIS_TO_FAMILY.get(h.hypothesis_id, "unknown") in self.allowed_fault_families
            ]
            top_h = allowed_hyps[0] if allowed_hyps else None
            second_conf = allowed_hyps[1].confidence if len(allowed_hyps) > 1 else 0.0
            unk_hyp = next((h for h in diag_report.ranked_hypotheses if h.hypothesis_id == "unknown_unexplained"), None)
            unk_beats_top = (unk_hyp is not None and top_h is not None and unk_hyp.confidence >= top_h.confidence)

            if (
                top_h is not None
                and not unk_beats_top
                and top_h.confidence >= self.known_fault_conf_gate
                and (top_h.confidence - second_conf) >= self.known_fault_margin_gate
                and diag_report.top_hypothesis == top_h.hypothesis_id
            ):
                fam = HYPOTHESIS_TO_FAMILY.get(top_h.hypothesis_id, "unknown")
                return OpenWorldDecision(
                    outcome=OUTCOME_KNOWN_FAULT,
                    known_fault_hypothesis=top_h.hypothesis_id,
                    known_fault_family=fam,
                    confidence=round(top_h.confidence, 4),
                    abnormality_score=round(a, 4),
                    measurement_trust=round(t, 4),
                    next_best_evidence=tuple(nbe_cands[:3]),
                    rationale=f"Trusted abnormality matched known family '{fam}' ({top_h.hypothesis_id}, p={top_h.confidence:.2f}).",
                )

            return OpenWorldDecision(
                outcome=OUTCOME_UNKNOWN_CONDITION,
                known_fault_hypothesis=None,
                known_fault_family=None,
                confidence=round(max(a, unk_hyp.confidence if unk_hyp else 0.60), 4),
                abnormality_score=round(a, 4),
                measurement_trust=round(t, 4),
                next_best_evidence=tuple(nbe_cands[:3]),
                rationale=(
                    "High-trust abnormality detected, but no allowed known fault hypothesis met confidence/margin gates; "
                    f"abstaining from unsupported classification and requesting {nbe_cands[:2]}."
                ),
            )

        return OpenWorldDecision(
            outcome=OUTCOME_KNOWN_NORMAL,
            known_fault_hypothesis=None,
            known_fault_family=None,
            confidence=round(t * (1.0 - 0.5 * a), 4),
            abnormality_score=round(a, 4),
            measurement_trust=round(t, 4),
            next_best_evidence=(),
            rationale=f"Measurements trusted (T={t:.2f}) and physically consistent within normal operating envelope.",
        )


def selective_risk_coverage(
    records: list[tuple[bool, bool]],  # list of (abstained_or_indeterminate: bool, error_if_accepted: bool)
) -> dict[str, float]:
    """Compute empirical selective coverage & selective risk on non-abstained diagnoses."""
    n = len(records)
    accepted = [err for abst, err in records if not abst]
    cov = len(accepted) / max(1, n)
    risk = sum(1 for e in accepted if e) / max(1, len(accepted)) if accepted else 0.0
    return {
        "total": n,
        "accepted": len(accepted),
        "abstained": n - len(accepted),
        "coverage": round(cov, 4),
        "selective_risk": round(risk, 4),
    }
