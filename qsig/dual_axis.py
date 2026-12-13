"""Dual-Axis Vehicle Intelligence: Measurement Trust vs Vehicle-State Abnormality (Phase 2 WP2).

Key insight (Section 3 of Phase 2 Blueprint):
  An abnormal vehicle reading is NOT necessarily a bad sensor reading.
  Combining measurement integrity and vehicle abnormality into a single score risks
  rejecting the very telemetry that reveals dangerous vehicle faults (e.g., an 85 °C
  thermal excursion corroborated by high pack current/voltage sag).

Formally:
  Axis 1 — Measurement Trust (Sensor Integrity):
      T_i(q) = f(z_i, q, G_q, operating_state) in [0, 1]
  Axis 2 — Vehicle Health (State Abnormality):
      A_i(q) = h(x_i, history, operating_state, G_q) in [0, 1]

Four explicit quad-state diagnostic outcomes:
  - HIGH_TRUST_NORMAL      (T >= 0.70, A <  0.50): Normal, trustworthy measurement
  - HIGH_TRUST_FAULT       (T >= 0.70, A >= 0.50): Genuine potential vehicle fault
  - LOW_TRUST_SENSOR_FAULT (T <  0.70, A <  0.50): Sensor or data-quality problem
  - LOW_TRUST_INVESTIGATE  (T <  0.70, A >= 0.50): Insufficient/conflicting evidence; escalate

Pure Python stdlib (zero external dependencies).
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Iterable

from .graph import SignalGraph, build_default_graph, extract_query_subgraph
from .quality import SignalQuality, compute_signal_quality

DUAL_AXIS_VERSION = "qsig-dual-axis-v1"

HIGH_TRUST_NORMAL = "HIGH_TRUST_NORMAL"
HIGH_TRUST_FAULT = "HIGH_TRUST_FAULT"
LOW_TRUST_SENSOR_FAULT = "LOW_TRUST_SENSOR_FAULT"
LOW_TRUST_INVESTIGATE = "LOW_TRUST_INVESTIGATE"

OPERATING_STATES = ("DRIVING", "FAST_CHARGING", "SLOW_CHARGING", "PARKED", "UNKNOWN")


@dataclass(frozen=True)
class OperatingStateEstimate:
    state: str  # DRIVING | FAST_CHARGING | SLOW_CHARGING | PARKED | UNKNOWN
    confidence: float
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class DualAxisSignalAssessment:
    signal_id: str
    measurement_trust: float       # T_i(q) in [0, 1]
    vehicle_abnormality: float     # A_i(q) in [0, 1]
    quad_state: str                # HIGH_TRUST_NORMAL | HIGH_TRUST_FAULT | LOW_TRUST_SENSOR_FAULT | LOW_TRUST_INVESTIGATE
    operating_state: str
    corroborated: bool
    trust_reasons: tuple[str, ...]
    abnormality_reasons: tuple[str, ...]
    quality: SignalQuality


@dataclass(frozen=True)
class DualAxisReport:
    version: str
    query_tool: str
    target_signals: tuple[str, ...]
    operating_state: OperatingStateEstimate
    measurement_trust: float       # min T_i(q) over target signals
    vehicle_abnormality: float     # max A_i(q) over target signals
    quad_state: str
    should_abstain: bool           # True ONLY when measurement trust is low (never abstains on HIGH_TRUST_FAULT!)
    should_escalate_per: bool      # True when PER should escalate to raw 1 Hz for corroboration
    next_best_evidence: tuple[str, ...]
    signals: dict[str, DualAxisSignalAssessment]
    supporting_evidence: tuple[str, ...]
    contradictory_evidence: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "query_tool": self.query_tool,
            "target_signals": list(self.target_signals),
            "operating_state": {
                "state": self.operating_state.state,
                "confidence": round(self.operating_state.confidence, 4),
                "evidence": list(self.operating_state.evidence),
            },
            "measurement_trust": round(self.measurement_trust, 4),
            "vehicle_abnormality": round(self.vehicle_abnormality, 4),
            "quad_state": self.quad_state,
            "should_abstain": self.should_abstain,
            "should_escalate_per": self.should_escalate_per,
            "next_best_evidence": list(self.next_best_evidence),
            "supporting_evidence": list(self.supporting_evidence),
            "contradictory_evidence": list(self.contradictory_evidence),
            "signals": {
                sid: {
                    "measurement_trust": round(a.measurement_trust, 4),
                    "vehicle_abnormality": round(a.vehicle_abnormality, 4),
                    "quad_state": a.quad_state,
                    "corroborated": a.corroborated,
                    "trust_reasons": list(a.trust_reasons),
                    "abnormality_reasons": list(a.abnormality_reasons),
                }
                for sid, a in self.signals.items()
            },
        }


def infer_operating_state(all_series: dict[str, list[tuple[int, float]]]) -> OperatingStateEstimate:
    """Infer vehicle operating state (DRIVING / FAST_CHARGING / SLOW_CHARGING / PARKED)."""
    evidence: list[str] = []
    spd_pts = all_series.get("speed_kmh", [])
    soc_pts = all_series.get("soc_pct", [])
    pwr_pts = all_series.get("pack_power_kw", [])
    cur_pts = all_series.get("pack_current_a", [])

    # 1. Check speed (filtering out obviously corrupt physical OOB spikes > 260 km/h)
    valid_spds = [v for _, v in spd_pts if 0.0 <= v <= 260.0]
    moving_frac = (sum(1 for v in valid_spds if v >= 3.0) / len(valid_spds)) if valid_spds else 0.0
    max_spd = max(valid_spds) if valid_spds else 0.0

    # 2. Check SOC trajectory
    soc_delta = (soc_pts[-1][1] - soc_pts[0][1]) if len(soc_pts) >= 5 else 0.0

    # 3. Check charging power / current (negative current/power = charging in KU Leuven/standard BMS convention)
    med_pwr = statistics.median([v for _, v in pwr_pts]) if pwr_pts else None
    med_cur = statistics.median([v for _, v in cur_pts]) if cur_pts else None

    if moving_frac >= 0.25 or max_spd >= 15.0:
        evidence.append(f"speed active ({moving_frac*100:.0f}% >= 3 km/h, max {max_spd:.1f} km/h)")
        return OperatingStateEstimate("DRIVING", 0.90, tuple(evidence))

    if (med_pwr is not None and med_pwr <= -15.0) or (soc_delta >= 5.0 and moving_frac < 0.05):
        if med_pwr is not None and med_pwr <= -20.0:
            evidence.append(f"sustained negative pack power ({med_pwr:.1f} kW) while stationary")
            return OperatingStateEstimate("FAST_CHARGING", 0.92, tuple(evidence))
        if soc_delta >= 10.0 and med_cur is not None and med_cur <= -40.0:
            evidence.append(f"SOC rose +{soc_delta:.1f}% with high charge current ({med_cur:.1f} A)")
            return OperatingStateEstimate("FAST_CHARGING", 0.88, tuple(evidence))
        evidence.append(f"SOC rose +{soc_delta:.1f}% while stationary")
        return OperatingStateEstimate("SLOW_CHARGING", 0.82, tuple(evidence))

    if (med_pwr is not None and -15.0 < med_pwr <= -1.0) or (med_cur is not None and -40.0 < med_cur <= -3.0 and moving_frac < 0.05):
        evidence.append("moderate charge current/power while stationary")
        return OperatingStateEstimate("SLOW_CHARGING", 0.80, tuple(evidence))

    if valid_spds and max_spd < 3.0:
        evidence.append(f"stationary speed (max {max_spd:.1f} km/h)")
        return OperatingStateEstimate("PARKED", 0.85, tuple(evidence))

    if not valid_spds and soc_pts and abs(soc_delta) <= 1.0:
        evidence.append("no speed stream and flat SOC")
        return OperatingStateEstimate("PARKED", 0.65, tuple(evidence))

    return OperatingStateEstimate("UNKNOWN", 0.50, ("insufficient operating-state telemetry",))


def _check_thermal_corroboration(
    all_series: dict[str, list[tuple[int, float]]],
    op_state: OperatingStateEstimate,
) -> tuple[bool, list[str], list[str]]:
    """Return (corroborated, supporting, contradictory) for a battery thermal excursion."""
    supporting: list[str] = []
    contradictory: list[str] = []

    temp_pts = all_series.get("battery_temp_c", [])
    if len(temp_pts) < 4:
        return False, supporting, contradictory
    vals = [v for _, v in temp_pts]
    if any(v > 120.0 or v < -40.0 for v in vals):
        contradictory.append("temperature exceeds physical thermistor range [-40, 120 °C]")
        return False, supporting, contradictory

    # Smoothness check: genuine thermal runaway/overheat rises smoothly, not as a 1-step 50°C teleport
    diffs = [abs(vals[i] - vals[i - 1]) for i in range(1, len(vals))]
    max_step = max(diffs) if diffs else 0.0
    if max_step > 25.0:
        contradictory.append(f"unphysical single-step jump ({max_step:.1f} °C) suggests sensor spike")
        return False, supporting, contradictory

    # Cross-sensor corroboration: high power/current, voltage sag, cell spread, compressor ramp, or SOC drop
    pwr_pts = all_series.get("pack_power_kw", [])
    cur_pts = all_series.get("pack_current_a", [])
    volt_pts = all_series.get("pack_voltage_v", [])
    comp_pts = all_series.get("compressor_power_w", [])
    spread_pts = all_series.get("cell_voltage_spread_mv", [])
    soc_pts = all_series.get("soc_pct", [])
    energy_pts = all_series.get("energy_kwh_100km", [])

    if pwr_pts and max(abs(v) for _, v in pwr_pts) >= 25.0:
        supporting.append(f"corroborated by high pack power ({max(abs(v) for _, v in pwr_pts):.1f} kW)")
    if cur_pts and max(abs(v) for _, v in cur_pts) >= 50.0:
        supporting.append(f"corroborated by high pack current ({max(abs(v) for _, v in cur_pts):.1f} A)")
    if comp_pts and max(v for _, v in comp_pts) >= 1200.0:
        supporting.append(f"corroborated by elevated cooling compressor draw ({max(v for _, v in comp_pts):.0f} W)")
    if spread_pts and max(v for _, v in spread_pts) >= 80.0:
        supporting.append(f"corroborated by elevated cell voltage spread ({max(v for _, v in spread_pts):.0f} mV)")
    if volt_pts and len(volt_pts) >= 4:
        v_drop = volt_pts[0][1] - min(v for _, v in volt_pts)
        if v_drop >= 15.0:
            supporting.append(f"corroborated by pack voltage sag (-{v_drop:.1f} V)")
    if soc_pts and len(soc_pts) >= 4:
        soc_chg = abs(soc_pts[-1][1] - soc_pts[0][1])
        if soc_chg >= 2.0:
            supporting.append(f"corroborated by active SOC change ({soc_chg:.1f}%)")
    if energy_pts and max(v for _, v in energy_pts) >= 24.0:
        supporting.append(f"corroborated by elevated energy consumption ({max(v for _, v in energy_pts):.1f} kWh/100km)")
    if op_state.state == "FAST_CHARGING":
        supporting.append("consistent with DC fast-charging thermal load")

    return bool(supporting), supporting, contradictory


def compute_vehicle_abnormality(
    signal_id: str,
    points: list[tuple[int, float]],
    all_series: dict[str, list[tuple[int, float]]],
    op_state: OperatingStateEstimate,
    *,
    baseline_mean: float | None = None,
    baseline_std: float | None = None,
) -> tuple[float, list[str], bool, list[str], list[str]]:
    """Compute Axis 2: Vehicle-State Abnormality A_i(q) in [0, 1].

    Returns (abnormality_score, reasons, corroborated, supporting_evidence, contradictory_evidence).
    Strictly separate from measurement corruption: values outside physical sensor limits
    (e.g., 298.15 K in degC) are sensor-integrity failures, NOT vehicle health excursions.
    """
    if len(points) < 3:
        return 0.0, [], False, [], []

    vals = [v for _, v in points]
    reasons: list[str] = []
    supporting: list[str] = []
    contradictory: list[str] = []
    corroborated = False
    score = 0.0

    if signal_id == "battery_temp_c":
        # Exclude physically impossible sensor readings (handled by Axis 1 sensor integrity)
        phys_vals = [v for v in vals if -40.0 <= v <= 120.0]
        if not phys_vals:
            return 0.0, [], False, [], ["no physically plausible temperature samples"]
        max_t = max(phys_vals)
        min_t = min(phys_vals)
        delta_t = phys_vals[-1] - phys_vals[0]
        # Operating-state-conditioned thermal thresholds
        warn_t = 62.0 if op_state.state == "FAST_CHARGING" else 50.0
        crit_t = 72.0 if op_state.state == "FAST_CHARGING" else 60.0
        corroborated, sup, con = _check_thermal_corroboration(all_series, op_state)
        supporting.extend(sup)
        contradictory.extend(con)

        if max_t >= crit_t:
            score = max(score, 0.90)
            reasons.append(f"critical battery temperature excursion ({max_t:.1f} °C >= {crit_t:.0f} °C in {op_state.state})")
        elif max_t >= warn_t:
            score = max(score, 0.65)
            reasons.append(f"elevated battery temperature ({max_t:.1f} °C >= {warn_t:.0f} °C in {op_state.state})")
        elif delta_t >= 18.0 and op_state.state != "FAST_CHARGING":
            score = max(score, 0.60)
            reasons.append(f"rapid battery temperature rise (+{delta_t:.1f} °C during {op_state.state})")
        elif min_t <= -20.0:
            score = max(score, 0.55)
            reasons.append(f"extreme cold pack temperature ({min_t:.1f} °C)")

    elif signal_id == "cell_voltage_spread_mv":
        phys_vals = [v for v in vals if 0.0 <= v <= 2000.0]
        if phys_vals:
            max_sp = max(phys_vals)
            if max_sp >= 150.0:
                score = max(score, 0.92)
                reasons.append(f"severe cell voltage imbalance ({max_sp:.0f} mV >= 150 mV)")
                corroborated = True
                supporting.append("cell spread exceeds BMS imbalance threshold")
            elif max_sp >= 80.0:
                score = max(score, 0.65)
                reasons.append(f"elevated cell voltage spread ({max_sp:.0f} mV >= 80 mV)")
                corroborated = True
                supporting.append("cell spread above normal operating envelope")

    elif signal_id == "energy_kwh_100km":
        phys_vals = [v for v in vals if 0.0 <= v <= 80.0]
        if phys_vals:
            med_e = statistics.median(phys_vals)
            if baseline_mean is not None and baseline_std is not None and baseline_std > 0.2:
                z = (med_e - baseline_mean) / baseline_std
                if z >= 2.5:
                    score = max(score, min(0.95, 0.55 + 0.1 * (z - 2.0)))
                    reasons.append(f"energy consumption elevated vs vehicle baseline ({med_e:.1f} vs {baseline_mean:.1f} kWh/100km, z={z:.1f})")
                    corroborated = True
                    supporting.append("exceeds per-vehicle historical shadow baseline")
            elif med_e >= 28.0:
                score = max(score, 0.65)
                reasons.append(f"elevated rolling energy consumption ({med_e:.1f} kWh/100km)")
                corroborated = True

    elif signal_id == "soc_pct":
        phys_vals = [v for v in vals if 0.0 <= v <= 100.0]
        # Values strictly in (0, 1] are fractional unit mismatch (Axis 1), not critically low SOC (Axis 2)
        if len(phys_vals) >= 4 and max(phys_vals) > 1.0:
            drop = phys_vals[0] - phys_vals[-1]
            min_soc = min(phys_vals)
            if op_state.state == "PARKED" and drop >= 5.0:
                score = max(score, 0.78)
                reasons.append(f"unexpected SOC drain (-{drop:.1f}%) while PARKED")
                corroborated = True
                supporting.append("significant parked SOC loss suggests parasitic/internal drain")
            elif min_soc <= 5.0:
                score = max(score, 0.60)
                reasons.append(f"critically low state of charge ({min_soc:.1f}%)")
                corroborated = True

    elif signal_id == "pack_voltage_v":
        phys_vals = [v for v in vals if 150.0 <= v <= 950.0]
        if len(phys_vals) >= 4:
            sag = max(phys_vals) - min(phys_vals)
            if sag >= 60.0 and op_state.state != "FAST_CHARGING":
                score = max(score, 0.72)
                reasons.append(f"large pack voltage sag ({sag:.1f} V)")
                corroborated = True

    return round(score, 4), reasons, corroborated, supporting, contradictory


def assess_dual_axis(
    query_tool: str,
    target_signals: Iterable[str],
    all_series: dict[str, list[tuple[int, float]]],
    window_start: int,
    window_end: int,
    *,
    graph: SignalGraph | None = None,
    baselines: dict[str, tuple[float, float]] | None = None,
    physics_report: object | None = None,
    baseline_assessments: dict[str, object] | None = None,
    security_event: object | None = None,
    trust_threshold: float = 0.70,
    abnormality_threshold: float = 0.50,
) -> DualAxisReport:
    """Run Dual-Axis Vehicle Intelligence: separate Measurement Trust T_i(q) and Vehicle Abnormality A_i(q)."""
    g = graph or build_default_graph()
    targets = tuple(target_signals)
    sub = extract_query_subgraph(query_tool, list(targets), available_signals=tuple(all_series.keys()))
    op_state = infer_operating_state(all_series)
    baselines = baselines or {}
    baseline_assessments = baseline_assessments or {}

    assessments: dict[str, DualAxisSignalAssessment] = {}
    all_supporting: list[str] = list(op_state.evidence)
    all_contradictory: list[str] = []
    next_best: list[str] = []

    phys_trust_pen = float(getattr(physics_report, "trust_penalty", 0.0) or 0.0) if physics_report is not None else 0.0
    phys_abn_boost = float(getattr(physics_report, "abnormality_evidence_boost", 0.0) or 0.0) if physics_report is not None else 0.0
    phys_meas_bad = int(getattr(physics_report, "measurement_inconsistency_count", 0) or 0) if physics_report is not None else 0
    if physics_report is not None:
        all_supporting.extend(getattr(physics_report, "supporting_evidence", ()))
        all_contradictory.extend(getattr(physics_report, "contradictory_evidence", ()))

    sec_blocks = bool(getattr(security_event, "blocks_telemetry_trust", False)) if security_event is not None else False
    sec_trust_cap = float(getattr(security_event, "trust_cap", 0.35)) if (security_event is not None and sec_blocks) else 1.0
    sec_verdict = str(getattr(security_event, "verdict", "")) if security_event is not None else ""
    sec_freshness = str(getattr(security_event, "freshness_status", "")) if security_event is not None else ""
    sec_epistemic = str(getattr(security_event, "epistemic_level", "")) if security_event is not None else ""
    sec_buses = tuple(getattr(security_event, "affected_buses", ())) if security_event is not None else ()
    if security_event is not None:
        if sec_blocks:
            bus_label = ",".join(sec_buses) if sec_buses else "CAN"
            all_contradictory.append(
                f"CAN integrity {sec_verdict} / {sec_freshness} ({sec_epistemic}) on {bus_label}"
            )
        elif sec_freshness == "FRESHNESS_UNVERIFIABLE":
            all_supporting.append("CAN freshness unverifiable (passive unsigned bus; no replay cue observed)")
        elif sec_freshness == "CRYPTOGRAPHIC_FRESHNESS_VERIFIED":
            all_supporting.append("CAN cryptographic freshness verified (MAC + monotonic counter)")

    for sid in targets:
        pts = all_series.get(sid, [])
        node = g.nodes[sid]
        qv = compute_signal_quality(node, query_tool, sub, all_series, window_start, window_end)
        # Start Axis 1 Measurement Trust from Q-SIG 6D vector
        t_reasons = list(qv.reasons)
        trust = (
            0.18 * qv.freshness
            + 0.20 * qv.completeness
            + 0.24 * qv.physical_plausibility
            + 0.16 * qv.temporal_consistency
            + 0.12 * qv.unit_validity
            + 0.10 * qv.cross_signal_consistency
        )
        # Hard sensor-integrity failure caps (same physical/unit/freshness rigor as Q-SIG v1)
        hard_min = min(qv.physical_plausibility, qv.unit_validity, qv.completeness, qv.freshness)

        # Compute Axis 2 Vehicle Abnormality independently
        b_mean, b_std = baselines.get(sid, (None, None))
        abn, abn_reasons, corroborated, sup, con = compute_vehicle_abnormality(
            sid, pts, all_series, op_state, baseline_mean=b_mean, baseline_std=b_std
        )
        all_supporting.extend(sup)
        all_contradictory.extend(con)

        # Operating-state & genuine-fault adjustments to Axis 1 Measurement Trust:
        # 1. Stationary speed_kmh == 0 during PARKED/CHARGING is NOT a stuck-at/stale sensor fault!
        if (
            sid == "speed_kmh"
            and op_state.state in ("PARKED", "FAST_CHARGING", "SLOW_CHARGING")
            and pts
            and all(abs(v) < 1e-6 for _, v in pts)
        ):
            t_reasons = [
                r for r in t_reasons
                if not any(k in r for k in ("prolonged flatline", "stuck-at", "repeated stale", "monotonic drift"))
            ]
            trust = max(trust, 0.90)
            hard_min = max(hard_min, 0.90)
            all_supporting.append(f"zero speed expected during {op_state.state}")

        # 2. Monotonic battery temperature warming during FAST_CHARGING is physically normal!
        if sid == "battery_temp_c" and op_state.state == "FAST_CHARGING":
            if any("sustained monotonic drift" in r for r in t_reasons) and qv.unit_validity >= 0.9 and qv.physical_plausibility >= 0.9:
                t_reasons = [r for r in t_reasons if "sustained monotonic drift" not in r]
                trust = max(trust, 0.90)
                all_supporting.append("monotonic thermal warming expected during FAST_CHARGING")

        # 3. CRITICAL DUAL-AXIS RULE:
        #    If battery_temp_c or cell_voltage_spread_mv exhibits a genuine corroborated fault
        #    within physical limits, DO NOT penalize Axis 1 Measurement Trust for monotonic
        #    drift or high excursion — classify as HIGH_TRUST_FAULT!
        if (
            sid in ("battery_temp_c", "cell_voltage_spread_mv")
            and abn >= abnormality_threshold
            and corroborated
            and not con
            and qv.unit_validity >= 0.90
            and qv.completeness >= 0.70
            and qv.freshness >= 0.70
        ):
            t_reasons = [r for r in t_reasons if "monotonic drift" not in r and "outside physical" not in r and "spike/slew" not in r]
            trust = max(trust, 0.88)
            hard_min = max(hard_min, 0.85)

        # 4. Perfectly balanced cells (spread == 0.0 mV) or slow-changing thermal mass on real BMS
        #    (e.g., 1 °C quantization over 30 min at 30 s cadence) is NOT a stale/frozen sensor fault
        if sid == "cell_voltage_spread_mv" and pts and all(0.0 <= v <= 2000.0 for _, v in pts):
            if any("repeated stale" in r for r in t_reasons) and qv.completeness >= 0.80:
                t_reasons = [r for r in t_reasons if "repeated stale" not in r]
                trust = max(trust, 0.90)
                hard_min = max(hard_min, 0.90)
        if sid == "battery_temp_c" and pts and all(-30.0 <= v <= 85.0 for _, v in pts):
            # Real BMS integer-degree thermal probes (1 °C quantization) naturally hold constant
            # for 10-30 min at steady load without indicating a broken thermistor
            span_s = pts[-1][0] - pts[0][0]
            if (
                span_s <= 2400
                and len(set(round(v, 2) for _, v in pts)) >= 2
                and any("repeated stale" in r or "prolonged flatline" in r for r in t_reasons)
                and qv.completeness >= 0.80
            ):
                t_reasons = [r for r in t_reasons if "repeated stale" not in r and "prolonged flatline" not in r]
                trust = max(trust, 0.85)
                hard_min = max(hard_min, 0.85)

        # Apply remaining genuine sensor-integrity hard caps
        if hard_min < 0.45:
            trust = min(trust, hard_min + 0.10)
        elif qv.completeness < 0.65:
            trust = min(trust, qv.completeness + 0.08)
        elif qv.temporal_consistency < 0.45 and not (
            sid in ("speed_kmh", "battery_temp_c") and not t_reasons
        ):
            trust = min(trust, qv.temporal_consistency + 0.15)
        elif qv.cross_signal_consistency < 0.45:
            trust = min(trust, qv.cross_signal_consistency + 0.20)

        # Apply Physics Consistency Engine evidence (Milestone 4 Phase 3):
        # 1) Measurement law violation (P!=VI, sum(V_cell)!=V_pack, dSOC!=int(VI), int(v)!=dOdo) penalizes Axis 1 Trust
        if phys_trust_pen > 0.0:
            trust = max(0.0, trust - phys_trust_pen)
            t_reasons.append(f"physics measurement inconsistency penalty (-{phys_trust_pen:.2f})")
            if phys_meas_bad > 0:
                trust = min(trust, 0.58)
        # 2) Confirmed physical vehicle abnormality with clean measurements boosts Axis 2 Abnormality
        elif phys_abn_boost > 0.0 and qv.unit_validity >= 0.90 and qv.physical_plausibility >= 0.80:
            abn = min(1.0, max(abn, 0.50) + 0.5 * phys_abn_boost) if abn >= 0.25 else min(1.0, abn + phys_abn_boost)
            abn_reasons.append(f"physics consistency confirmed vehicle-state abnormality (+{phys_abn_boost:.2f})")
            corroborated = True

        # 3) Vehicle-specific healthy baseline deviation (only when measurement trust is healthy!)
        ba = baseline_assessments.get(sid)
        if (
            sid == "battery_temp_c"
            and pts
            and all(-30.0 <= v <= 85.0 for _, v in pts)
            and (pts[-1][0] - pts[0][0]) <= 600
            and qv.completeness >= 0.70
            and phys_meas_bad == 0
            and (
                (physics_report is not None and getattr(physics_report, "consistent_count", 0) >= 1)
                or (ba is not None and getattr(ba, "status", "") in ("NORMAL", "ELEVATED_DEVIATION"))
            )
            and any("repeated stale" in r or "stuck-at" in r or "prolonged flatline" in r for r in t_reasons)
        ):
            # Physics thermal-inertia + vehicle-baseline corroboration: a 400 kg EV pack naturally holds
            # constant quantized temperature over a short (<=10 min) drive without indicating a broken thermistor.
            t_reasons = [
                r for r in t_reasons
                if not any(k in r for k in ("repeated stale", "stuck-at", "prolonged flatline"))
            ]
            trust = max(trust, 0.86)
            all_supporting.append("short-window constant pack temperature consistent with EV thermal inertia")

        if ba is not None and trust >= trust_threshold:
            ba_status = getattr(ba, "status", "INSUFFICIENT_CALIBRATION")
            ba_abn = float(getattr(ba, "abnormality_score", 0.0) or 0.0)
            if ba_status == "ELEVATED_DEVIATION" and ba_abn >= abnormality_threshold:
                abn = max(abn, ba_abn)
                abn_reasons.append(getattr(ba, "explanation", "exceeds vehicle-specific healthy baseline"))
                all_supporting.append(getattr(ba, "explanation", "vehicle-specific baseline shift"))
                corroborated = True
            elif ba_status == "NORMAL" and abn >= abnormality_threshold and abn < 0.70 and phys_abn_boost == 0.0:
                # Within this specific vehicle's calibrated normal envelope (reduces cross-vehicle false alarms!)
                rz = getattr(ba, "robust_z", None)
                if rz is not None and abs(rz) <= 2.2:
                    abn = min(abn, 0.42)
                    all_supporting.append(f"within vehicle-specific healthy envelope ({getattr(ba, 'matched_condition', '')})")

        if sec_blocks:
            trust = min(trust, sec_trust_cap)
            t_reasons.append(
                f"CAN security {sec_verdict} ({sec_freshness}, {sec_epistemic}) caps trust <= {sec_trust_cap:.2f}"
            )

        trust = max(0.0, min(1.0, trust))

        # Quad-state classification
        high_t = trust >= trust_threshold
        high_a = abn >= abnormality_threshold
        if high_t and not high_a:
            qstate = HIGH_TRUST_NORMAL
        elif high_t and high_a:
            qstate = HIGH_TRUST_FAULT
        elif (not high_t) and (not high_a):
            qstate = LOW_TRUST_SENSOR_FAULT
        else:
            qstate = LOW_TRUST_INVESTIGATE

        if not high_t or high_a:
            # Suggest next-best corroborating signals from Q-SIG physical neighbors
            for edge in g.neighbors(sid):
                nb = edge.dst if edge.src == sid else edge.src
                if nb not in all_series or not all_series.get(nb):
                    if nb not in next_best:
                        next_best.append(nb)
            if not next_best and not high_t:
                next_best.append(f"raw_1hz:{sid}")

        assessments[sid] = DualAxisSignalAssessment(
            signal_id=sid,
            measurement_trust=round(trust, 4),
            vehicle_abnormality=round(abn, 4),
            quad_state=qstate,
            operating_state=op_state.state,
            corroborated=corroborated,
            trust_reasons=tuple(t_reasons),
            abnormality_reasons=tuple(abn_reasons),
            quality=qv,
        )

    overall_trust = min((a.measurement_trust for a in assessments.values()), default=0.0)
    overall_abn = max((a.vehicle_abnormality for a in assessments.values()), default=0.0)

    if overall_trust >= trust_threshold and overall_abn < abnormality_threshold:
        overall_state = HIGH_TRUST_NORMAL
    elif overall_trust >= trust_threshold and overall_abn >= abnormality_threshold:
        overall_state = HIGH_TRUST_FAULT
    elif overall_trust < trust_threshold and overall_abn < abnormality_threshold:
        overall_state = LOW_TRUST_SENSOR_FAULT
    else:
        overall_state = LOW_TRUST_INVESTIGATE

    # Never abstain on HIGH_TRUST_FAULT — genuine faults must be surfaced, not suppressed!
    should_abstain = overall_state in (LOW_TRUST_SENSOR_FAULT, LOW_TRUST_INVESTIGATE)
    should_escalate_per = overall_state in (HIGH_TRUST_FAULT, LOW_TRUST_SENSOR_FAULT, LOW_TRUST_INVESTIGATE)

    return DualAxisReport(
        version=DUAL_AXIS_VERSION,
        query_tool=query_tool,
        target_signals=targets,
        operating_state=op_state,
        measurement_trust=round(overall_trust, 4),
        vehicle_abnormality=round(overall_abn, 4),
        quad_state=overall_state,
        should_abstain=should_abstain,
        should_escalate_per=should_escalate_per,
        next_best_evidence=tuple(next_best[:4]),
        signals=assessments,
        supporting_evidence=tuple(dict.fromkeys(all_supporting)),
        contradictory_evidence=tuple(dict.fromkeys(all_contradictory)),
    )
