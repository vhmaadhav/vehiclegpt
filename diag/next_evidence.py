"""Next-Best Evidence Selection via Expected Information Gain (Phase 2 Step 8.4).

Triggered ONLY when multiple diagnostic hypotheses remain plausible (ambiguous top-2
margin or elevated Shannon entropy). Scores each unqueried/available candidate signal
by its Expected Information Gain (expected reduction in Shannon entropy of the posterior
hypothesis distribution) and explains *why* that observation distinguishes the top
competing explanations.

Pure Python stdlib (zero external dependencies).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .hypotheses import DiagnosticReport


# Sensitivity table P(observation_abnormal | hypothesis) derived from EV domain physics.
# Each entry maps candidate_signal -> {hypothesis_id: P(signal shows diagnostic signature | H)}
_LIKELIHOOD_TABLE: dict[str, dict[str, float]] = {
    "pack_current_a": {
        "high_charge_discharge_load": 0.92,
        "cooling_system_abnormality": 0.35,
        "ambient_thermal_effect": 0.15,
        "cell_imbalance_internal_fault": 0.30,
        "sensor_corruption": 0.10,
        "unknown_unexplained": 0.35,
    },
    "pack_power_kw": {
        "high_charge_discharge_load": 0.90,
        "cooling_system_abnormality": 0.35,
        "ambient_thermal_effect": 0.15,
        "cell_imbalance_internal_fault": 0.30,
        "sensor_corruption": 0.10,
        "unknown_unexplained": 0.35,
    },
    "compressor_power_w": {
        "high_charge_discharge_load": 0.70,
        "cooling_system_abnormality": 0.10,  # inactive compressor strongly indicates cooling fault!
        "ambient_thermal_effect": 0.65,
        "cell_imbalance_internal_fault": 0.60,
        "sensor_corruption": 0.15,
        "hvac_auxiliary_load": 0.92,
        "high_speed_aero_drag": 0.25,
        "cold_ambient_effect": 0.65,
        "battery_degradation_or_fault": 0.25,
        "unknown_unexplained": 0.40,
    },
    "cell_voltage_spread_mv": {
        "high_charge_discharge_load": 0.20,
        "cooling_system_abnormality": 0.15,
        "ambient_thermal_effect": 0.08,
        "cell_imbalance_internal_fault": 0.93,
        "battery_degradation_or_fault": 0.88,
        "sensor_corruption": 0.05,
        "hvac_auxiliary_load": 0.10,
        "high_speed_aero_drag": 0.10,
        "cold_ambient_effect": 0.25,
        "unknown_unexplained": 0.30,
    },
    "ambient_temp_c": {
        "high_charge_discharge_load": 0.20,
        "cooling_system_abnormality": 0.25,
        "ambient_thermal_effect": 0.92,
        "cold_ambient_effect": 0.92,
        "cell_imbalance_internal_fault": 0.15,
        "sensor_corruption": 0.10,
        "hvac_auxiliary_load": 0.55,
        "high_speed_aero_drag": 0.20,
        "battery_degradation_or_fault": 0.15,
        "unknown_unexplained": 0.35,
    },
    "pack_voltage_v": {
        "high_charge_discharge_load": 0.55,
        "cooling_system_abnormality": 0.15,
        "ambient_thermal_effect": 0.10,
        "cell_imbalance_internal_fault": 0.85,
        "sensor_corruption": 0.08,
        "unknown_unexplained": 0.30,
    },
    "speed_kmh": {
        "high_speed_aero_drag": 0.92,
        "hvac_auxiliary_load": 0.25,
        "cold_ambient_effect": 0.30,
        "battery_degradation_or_fault": 0.25,
        "sensor_corruption": 0.10,
        "unknown_unexplained": 0.35,
    },
    "raw_1hz:battery_temp_c": {
        "sensor_corruption": 0.90,
        "high_charge_discharge_load": 0.15,
        "cooling_system_abnormality": 0.15,
        "ambient_thermal_effect": 0.10,
        "cell_imbalance_internal_fault": 0.25,
        "unknown_unexplained": 0.40,
    },
    "cell_temp_spread_c": {
        "cell_imbalance_internal_fault": 0.88,
        "cooling_system_abnormality": 0.72,
        "ambient_thermal_effect": 0.12,
        "high_charge_discharge_load": 0.30,
        "sensor_corruption": 0.08,
        "unknown_unexplained": 0.35,
    },
    "odometer_km": {
        "sensor_corruption": 0.85,
        "high_speed_aero_drag": 0.40,
        "hvac_auxiliary_load": 0.20,
        "unknown_unexplained": 0.30,
    },
}


@dataclass(frozen=True)
class NextBestEvidence:
    needed: bool
    current_entropy_bits: float
    recommended_signal: str | None
    expected_info_gain_bits: float
    distinguishes_hypotheses: tuple[str, ...]
    candidate_rankings: tuple[tuple[str, float], ...]
    rationale: str

    def to_dict(self) -> dict:
        return {
            "needed": self.needed,
            "current_entropy_bits": round(self.current_entropy_bits, 4),
            "recommended_signal": self.recommended_signal,
            "expected_info_gain_bits": round(self.expected_info_gain_bits, 4),
            "distinguishes_hypotheses": list(self.distinguishes_hypotheses),
            "candidate_rankings": [[s, round(g, 4)] for s, g in self.candidate_rankings],
            "rationale": self.rationale,
        }


def shannon_entropy_bits(probs: list[float]) -> float:
    return -sum(p * math.log2(p) for p in probs if p > 1e-12)


def _expected_info_gain(priors: dict[str, float], signal: str) -> float:
    """Compute EIG = H(prior) - E_obs[H(posterior | obs)] for binary diagnostic outcome."""
    lik = _LIKELIHOOD_TABLE.get(signal)
    if not lik:
        return 0.0
    h_prior = shannon_entropy_bits(list(priors.values()))
    p_pos = sum(priors[h] * lik.get(h, 0.35) for h in priors)
    p_neg = max(0.0, 1.0 - p_pos)

    h_cond = 0.0
    if p_pos > 1e-9:
        post_pos = [(priors[h] * lik.get(h, 0.35)) / p_pos for h in priors]
        h_cond += p_pos * shannon_entropy_bits(post_pos)
    if p_neg > 1e-9:
        post_neg = [(priors[h] * (1.0 - lik.get(h, 0.35))) / p_neg for h in priors]
        h_cond += p_neg * shannon_entropy_bits(post_neg)
    return max(0.0, h_prior - h_cond)


def recommend_next_evidence(
    report: DiagnosticReport,
    *,
    available_unqueried: list[str] | tuple[str, ...] | None = None,
    physics_report: object | None = None,
    min_entropy_bits: float = 0.85,
) -> NextBestEvidence:
    """Select the next-best unqueried signal by Expected Information Gain if diagnosis is ambiguous."""
    priors = {h.hypothesis_id: h.confidence for h in report.ranked_hypotheses}
    h_cur = shannon_entropy_bits(list(priors.values()))
    top2 = tuple(h.hypothesis_id for h in report.ranked_hypotheses[:2])

    # Only trigger when multiple hypotheses remain plausible
    if (not report.ambiguous) and h_cur < min_entropy_bits:
        return NextBestEvidence(
            needed=False,
            current_entropy_bits=h_cur,
            recommended_signal=None,
            expected_info_gain_bits=0.0,
            distinguishes_hypotheses=top2,
            candidate_rankings=(),
            rationale=(
                f"Top hypothesis '{report.top_hypothesis}' is already well-supported "
                f"(confidence={report.top_confidence:.2f}, margin={report.margin_top2:.2f}); "
                "no additional telemetry retrieval required."
            ),
        )

    if available_unqueried is not None:
        candidates = list(dict.fromkeys(available_unqueried))
    else:
        # Collect missing signals mentioned across top hypotheses, plus raw 1 Hz escalation if low trust
        cand_set: list[str] = []
        for h in report.ranked_hypotheses[:4]:
            for m in h.missing_evidence:
                if m not in cand_set:
                    cand_set.append(m)
        if report.dual_axis.measurement_trust < 0.75:
            raw_sig = f"raw_1hz:{report.target_signal}"
            if raw_sig in _LIKELIHOOD_TABLE and raw_sig not in cand_set:
                cand_set.append(raw_sig)
        if physics_report is not None:
            for ps in getattr(physics_report, "recommended_prerequisite_signals", ()):
                if ps in _LIKELIHOOD_TABLE and ps not in cand_set:
                    cand_set.append(ps)
        candidates = cand_set

    scored = [(sig, _expected_info_gain(priors, sig)) for sig in candidates if sig in _LIKELIHOOD_TABLE]
    scored.sort(key=lambda x: (-x[1], x[0]))

    if not scored or scored[0][1] <= 1e-4:
        return NextBestEvidence(
            needed=True,
            current_entropy_bits=h_cur,
            recommended_signal=None,
            expected_info_gain_bits=0.0,
            distinguishes_hypotheses=top2,
            candidate_rankings=tuple(scored),
            rationale=(
                f"Diagnosis remains ambiguous between {', '.join(top2)} (H={h_cur:.2f} bits), "
                "and no additional discriminating signal is available in the current store."
            ),
        )

    best_sig, best_eig = scored[0]
    lik = _LIKELIHOOD_TABLE[best_sig]
    h1, h2 = top2[0], (top2[1] if len(top2) > 1 else top2[0])
    rationale = (
        f"Retrieve '{best_sig}' next (expected information gain {best_eig:.3f} bits): "
        f"it separates '{h1}' (expected signature rate {lik.get(h1, 0.35):.0%}) from "
        f"'{h2}' ({lik.get(h2, 0.35):.0%}) to resolve current uncertainty (H={h_cur:.2f} bits)."
    )
    return NextBestEvidence(
        needed=True,
        current_entropy_bits=h_cur,
        recommended_signal=best_sig,
        expected_info_gain_bits=best_eig,
        distinguishes_hypotheses=top2,
        candidate_rankings=tuple(scored),
        rationale=rationale,
    )
