"""Deterministic Multi-Hypothesis Diagnostic Ranking Engine (Phase 2 Step 8.3).

Evaluates competing explanations simultaneously for an observed vehicle telemetry
deviation (e.g., battery temperature excursion or energy/range drop). Each hypothesis
carries six explicit, auditable components:
  1. supporting_evidence    — signals/observations consistent with the hypothesis
  2. contradictory_evidence — signals/observations that weaken or refute it
  3. temporal_evidence      — whether the hypothesized cause preceded the effect
  4. signal_trust           — Q-SIG Axis 1 measurement reliability T_i(q)
  5. missing_evidence       — relevant signals absent or untrustworthy
  6. confidence             — calibrated diagnostic support in [0, 1] (sums to 1.0
                              including explicit `unknown_unexplained` open-set mass)

The LLM explains the deterministic ranking — it never invents scores or hypotheses.
Pure Python stdlib (zero external dependencies).
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

from qsig.dual_axis import (
    HIGH_TRUST_FAULT,
    HIGH_TRUST_NORMAL,
    LOW_TRUST_INVESTIGATE,
    LOW_TRUST_SENSOR_FAULT,
    DualAxisReport,
    assess_dual_axis,
)

DIAG_VERSION = "eavr-diag-v1"


@dataclass(frozen=True)
class HypothesisScore:
    hypothesis_id: str
    title: str
    supporting_evidence: tuple[str, ...]
    contradictory_evidence: tuple[str, ...]
    temporal_evidence: str  # cause_precedes_effect | simultaneous | effect_precedes_cause | unavailable
    signal_trust: float
    missing_evidence: tuple[str, ...]
    raw_score: float
    confidence: float

    def to_dict(self) -> dict:
        return {
            "hypothesis_id": self.hypothesis_id,
            "title": self.title,
            "confidence": round(self.confidence, 4),
            "raw_score": round(self.raw_score, 4),
            "signal_trust": round(self.signal_trust, 4),
            "temporal_evidence": self.temporal_evidence,
            "supporting_evidence": list(self.supporting_evidence),
            "contradictory_evidence": list(self.contradictory_evidence),
            "missing_evidence": list(self.missing_evidence),
        }


@dataclass(frozen=True)
class DiagnosticReport:
    version: str
    target_signal: str
    operating_state: str
    dual_axis: DualAxisReport
    ranked_hypotheses: tuple[HypothesisScore, ...]
    top_hypothesis: str
    top_confidence: float
    margin_top2: float
    ambiguous: bool
    use_contradictory: bool

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "target_signal": self.target_signal,
            "operating_state": self.operating_state,
            "quad_state": self.dual_axis.quad_state,
            "measurement_trust": self.dual_axis.measurement_trust,
            "vehicle_abnormality": self.dual_axis.vehicle_abnormality,
            "top_hypothesis": self.top_hypothesis,
            "top_confidence": round(self.top_confidence, 4),
            "margin_top2": round(self.margin_top2, 4),
            "ambiguous": self.ambiguous,
            "use_contradictory": self.use_contradictory,
            "hypotheses": [h.to_dict() for h in self.ranked_hypotheses],
        }


def _onset_ts(pts: list[tuple[int, float]], threshold: float, above: bool = True) -> int | None:
    for t, v in pts:
        if above and v >= threshold:
            return int(t)
        if (not above) and v <= threshold:
            return int(t)
    return None


def _temporal_relation(cause_ts: int | None, effect_ts: int | None, tol_s: int = 60) -> str:
    if cause_ts is None or effect_ts is None:
        return "unavailable"
    if cause_ts < effect_ts - tol_s:
        return "cause_precedes_effect"
    if abs(cause_ts - effect_ts) <= tol_s:
        return "simultaneous"
    return "effect_precedes_cause"


def _normalize_scores(raw_map: dict[str, float], temp: float = 2.6) -> dict[str, float]:
    """Calibrated softmax over hypothesis log-odds scores -> probabilities summing to 1.0."""
    m = max(raw_map.values())
    exps = {k: math.exp((v - m) * temp) for k, v in raw_map.items()}
    tot = sum(exps.values()) or 1.0
    return {k: exps[k] / tot for k in raw_map}


def _diagnose_battery_temperature(
    all_series: dict[str, list[tuple[int, float]]],
    da: DualAxisReport,
    window_start: int,
    window_end: int,
    *,
    use_contradictory: bool = True,
) -> list[tuple[str, str, list[str], list[str], str, float, list[str], float]]:
    """Build deterministic evidence records for all 6 competing thermal hypotheses."""
    temp_pts = all_series.get("battery_temp_c", [])
    pwr_pts = all_series.get("pack_power_kw", [])
    cur_pts = all_series.get("pack_current_a", [])
    comp_pts = all_series.get("compressor_power_w", [])
    amb_pts = all_series.get("ambient_temp_c", [])
    spread_pts = all_series.get("cell_voltage_spread_mv", [])
    volt_pts = all_series.get("pack_voltage_v", [])

    phys_t = [(t, v) for t, v in temp_pts if -40.0 <= v <= 120.0]
    effect_ts = _onset_ts(phys_t, 45.0, above=True) if phys_t else None
    max_t = max((v for _, v in phys_t), default=0.0)
    delta_t = (phys_t[-1][1] - phys_t[0][1]) if len(phys_t) >= 2 else 0.0

    t_trust = da.measurement_trust
    op_state = da.operating_state.state

    out = []

    # 1. Increased charging / discharge electrical load
    sup, con, miss = [], [], []
    sc = 0.05
    cause_ts = None
    if cur_pts or pwr_pts:
        max_cur = max((abs(v) for _, v in cur_pts), default=0.0)
        max_pwr = max((abs(v) for _, v in pwr_pts), default=0.0)
        if cur_pts:
            cause_ts = _onset_ts([(t, abs(v)) for t, v in cur_pts], 70.0, above=True)
        elif pwr_pts:
            cause_ts = _onset_ts([(t, abs(v)) for t, v in pwr_pts], 30.0, above=True)
        if max_cur >= 90.0 or max_pwr >= 40.0 or op_state == "FAST_CHARGING":
            sc += 0.95
            if op_state == "FAST_CHARGING":
                sup.append("vehicle operating in FAST_CHARGING state")
            if max_cur >= 90.0:
                sup.append(f"elevated pack current ({max_cur:.1f} A)")
            if max_pwr >= 40.0:
                sup.append(f"elevated pack electrical power ({max_pwr:.1f} kW)")
        elif max_cur < 35.0 and max_pwr < 15.0:
            con.append(f"pack load remained low (max {max_cur:.1f} A / {max_pwr:.1f} kW)")
            if use_contradictory:
                sc -= 0.70
    else:
        miss.extend(["pack_current_a", "pack_power_kw"])

    temp_rel = _temporal_relation(cause_ts, effect_ts)
    if temp_rel == "cause_precedes_effect":
        sc += 0.35
        sup.append("high current/power onset preceded temperature rise")
    elif temp_rel == "effect_precedes_cause":
        con.append("temperature rise began before electrical load increased")
        if use_contradictory:
            sc -= 0.35

    if t_trust < 0.70:
        con.append(f"low temperature sensor trust (T={t_trust:.2f})")
        if use_contradictory:
            sc -= 0.85
    out.append(("high_charge_discharge_load", "Increased charging or discharge load", sup, con, temp_rel, t_trust, miss, sc))

    # 2. Cooling-system abnormality
    sup, con, miss = [], [], []
    sc = 0.05
    c_ts = None
    if comp_pts:
        max_comp = max(v for _, v in comp_pts)
        med_comp = statistics.median(v for _, v in comp_pts)
        if max_t >= 48.0 and max_comp < 400.0:
            sc += 1.05
            sup.append(f"cooling compressor remained inactive/low (max {max_comp:.0f} W) despite pack reaching {max_t:.1f} °C")
            c_ts = _onset_ts(comp_pts, 400.0, above=False)
        elif max_t >= 55.0 and med_comp >= 1800.0 and delta_t >= 15.0:
            # Compressor working hard yet temp still skyrocketing could be either heavy load or cooling fault
            sc += 0.35
            sup.append(f"pack rose +{delta_t:.1f} °C despite active compressor ({med_comp:.0f} W)")
            con.append(f"cooling compressor IS actively responding (max {max_comp:.0f} W)")
            if use_contradictory:
                sc -= 0.45
        elif max_comp >= 1000.0:
            con.append(f"cooling compressor responded normally (max {max_comp:.0f} W)")
            if use_contradictory:
                sc -= 0.60
    else:
        miss.append("compressor_power_w")

    if spread_pts and max(v for _, v in spread_pts) >= 120.0:
        con.append("severe cell voltage spread points to internal cell fault rather than external cooling alone")
        if use_contradictory:
            sc -= 0.35
    if t_trust < 0.70:
        con.append(f"low temperature sensor trust (T={t_trust:.2f})")
        if use_contradictory:
            sc -= 0.85
    temp_rel = _temporal_relation(c_ts, effect_ts)
    out.append(("cooling_system_abnormality", "Thermal management / cooling-system abnormality", sup, con, temp_rel, t_trust, miss, sc))

    # 3. Ambient temperature effect
    sup, con, miss = [], [], []
    sc = 0.02
    a_ts = None
    if amb_pts:
        max_amb = max(v for _, v in amb_pts)
        med_amb = statistics.median(v for _, v in amb_pts)
        if max_amb >= 35.0 and max_t <= max_amb + 15.0:
            sc += 0.85
            sup.append(f"high ambient temperature ({max_amb:.1f} °C) tracks pack temperature ({max_t:.1f} °C)")
            a_ts = _onset_ts(amb_pts, 35.0, above=True)
        elif med_amb <= 28.0 and max_t >= 50.0:
            con.append(f"ambient temperature remained mild ({med_amb:.1f} °C) while pack reached {max_t:.1f} °C")
            if use_contradictory:
                sc -= 0.70
    else:
        miss.append("ambient_temp_c")
    if t_trust < 0.70:
        con.append(f"low temperature sensor trust (T={t_trust:.2f})")
        if use_contradictory:
            sc -= 0.80
    temp_rel = _temporal_relation(a_ts, effect_ts)
    out.append(("ambient_thermal_effect", "Elevated ambient temperature effect", sup, con, temp_rel, t_trust, miss, sc))

    # 4. Internal cell fault / imbalance (e.g. ISC / thermal runaway precursor)
    sup, con, miss = [], [], []
    sc = 0.05
    s_ts = None
    if spread_pts:
        max_sp = max(v for _, v in spread_pts)
        if max_sp >= 120.0:
            sc += 1.15
            sup.append(f"severe cell voltage imbalance ({max_sp:.0f} mV >= 120 mV)")
            s_ts = _onset_ts(spread_pts, 100.0, above=True)
        elif max_sp < 45.0:
            con.append(f"cell voltages remained well-balanced (max spread {max_sp:.0f} mV)")
            if use_contradictory:
                sc -= 0.75
    else:
        miss.append("cell_voltage_spread_mv")

    if volt_pts and len(volt_pts) >= 4:
        v_sag = volt_pts[0][1] - min(v for _, v in volt_pts)
        if v_sag >= 25.0 and op_state != "FAST_CHARGING":
            sc += 0.45
            sup.append(f"abnormal pack voltage sag (-{v_sag:.1f} V)")
            if s_ts is None:
                s_ts = _onset_ts(volt_pts, volt_pts[0][1] - 20.0, above=False)
    else:
        miss.append("pack_voltage_v")

    temp_rel = _temporal_relation(s_ts, effect_ts)
    if temp_rel == "cause_precedes_effect":
        sc += 0.35
        sup.append("cell voltage anomaly preceded pack temperature excursion")
    if t_trust < 0.70:
        con.append(f"low temperature sensor trust (T={t_trust:.2f})")
        if use_contradictory:
            sc -= 0.85
    out.append(("cell_imbalance_internal_fault", "Internal cell imbalance / battery fault", sup, con, temp_rel, t_trust, miss, sc))

    # 5. Sensor / data-quality corruption
    sup, con, miss = [], [], []
    sc = 0.05
    t_assess = da.signals.get("battery_temp_c")
    if t_trust < 0.70:
        sc += 1.35 + (0.70 - t_trust)
        if t_assess and t_assess.trust_reasons:
            sup.extend(list(t_assess.trust_reasons[:3]))
        else:
            sup.append(f"low Q-SIG measurement trust (T={t_trust:.2f})")
        if da.contradictory_evidence:
            sup.extend(list(da.contradictory_evidence[:2]))
    else:
        con.append(f"temperature sensor passed Q-SIG integrity checks (T={t_trust:.2f})")
        if use_contradictory:
            sc -= 0.95
    if t_assess and t_assess.corroborated and t_trust >= 0.70:
        con.append("thermal excursion is corroborated by independent vehicle signals")
        if use_contradictory:
            sc -= 0.45
    out.append(("sensor_corruption", "Temperature sensor or telemetry data corruption", sup, con, "unavailable", 1.0 - t_trust, miss, sc))

    # 6. Unknown / unexplained residual (open-set humility)
    sup, con, miss = [], [], []
    missing_all = sorted({m for item in out[:4] for m in item[6]})
    # Unknown rises when telemetry is insufficient/ambiguous or when no specific physical cause is supported
    max_specific = max(item[7] for item in out[:5])
    unk_sc = 0.30 if max_specific < 0.55 else 0.05
    if da.quad_state == LOW_TRUST_INVESTIGATE:
        unk_sc += 0.55
        sup.append("conflicting trust and abnormality evidence requires investigation")
    if len(missing_all) >= 3:
        unk_sc += 0.30
        sup.append(f"key corroborating signals absent ({', '.join(missing_all[:3])})")
    if max_specific >= 0.90 and t_trust >= 0.75:
        con.append("strong corroborated evidence supports a specific cause")
        if use_contradictory:
            unk_sc -= 0.35
    out.append(("unknown_unexplained", "Unknown / insufficient evidence", sup, con, "unavailable", t_trust, missing_all, unk_sc))
    return out


def _diagnose_energy_or_range(
    all_series: dict[str, list[tuple[int, float]]],
    da: DualAxisReport,
    window_start: int,
    window_end: int,
    *,
    use_contradictory: bool = True,
) -> list[tuple[str, str, list[str], list[str], str, float, list[str], float]]:
    """Build deterministic evidence records for competing range/energy-drop hypotheses."""
    en_pts = all_series.get("energy_kwh_100km", [])
    spd_pts = all_series.get("speed_kmh", [])
    comp_pts = all_series.get("compressor_power_w", [])
    amb_pts = all_series.get("ambient_temp_c", [])
    temp_pts = all_series.get("battery_temp_c", [])
    spread_pts = all_series.get("cell_voltage_spread_mv", [])

    effect_ts = _onset_ts(en_pts, 22.0, above=True) if en_pts else None
    t_trust = da.measurement_trust
    out = []

    # 1. HVAC / compressor auxiliary load
    sup, con, miss = [], [], []
    sc = 0.05
    c_ts = None
    if comp_pts:
        med_c = statistics.median(v for _, v in comp_pts)
        max_c = max(v for _, v in comp_pts)
        if med_c >= 1200.0 or max_c >= 1800.0:
            sc += 1.05
            sup.append(f"elevated HVAC compressor load (median {med_c:.0f} W, max {max_c:.0f} W)")
            c_ts = _onset_ts(comp_pts, 1200.0, above=True)
        else:
            con.append(f"HVAC compressor load stayed low (max {max_c:.0f} W)")
            if use_contradictory:
                sc -= 0.65
    else:
        miss.append("compressor_power_w")
    trel = _temporal_relation(c_ts, effect_ts)
    if trel == "cause_precedes_effect":
        sc += 0.30
        sup.append("HVAC load surge preceded energy consumption increase")
    if t_trust < 0.70 and use_contradictory:
        sc -= 0.80
    out.append(("hvac_auxiliary_load", "Elevated HVAC / auxiliary electrical load", sup, con, trel, t_trust, miss, sc))

    # 2. High-speed aerodynamic drag
    sup, con, miss = [], [], []
    sc = 0.05
    s_ts = None
    if spd_pts:
        valid_s = [(t, v) for t, v in spd_pts if 0.0 <= v <= 260.0]
        med_s = statistics.median(v for _, v in valid_s) if valid_s else 0.0
        if med_s >= 95.0:
            sc += 1.05
            sup.append(f"sustained high highway speed (median {med_s:.1f} km/h)")
            s_ts = _onset_ts(valid_s, 95.0, above=True)
        elif med_s <= 60.0:
            con.append(f"driving speed remained moderate/urban (median {med_s:.1f} km/h)")
            if use_contradictory:
                sc -= 0.65
    else:
        miss.append("speed_kmh")
    trel = _temporal_relation(s_ts, effect_ts)
    if trel == "cause_precedes_effect":
        sc += 0.30
        sup.append("highway speed increase preceded energy spike")
    if t_trust < 0.70 and use_contradictory:
        sc -= 0.80
    out.append(("high_speed_aero_drag", "Sustained high-speed aerodynamic drag", sup, con, trel, t_trust, miss, sc))

    # 3. Cold ambient / battery thermal penalty
    sup, con, miss = [], [], []
    sc = 0.05
    a_ts = None
    ref_cold = amb_pts or temp_pts
    if ref_cold:
        min_c = min(v for _, v in ref_cold)
        if min_c <= 5.0:
            sc += 0.95
            sup.append(f"cold thermal operating condition (min {min_c:.1f} °C)")
            a_ts = _onset_ts(ref_cold, 5.0, above=False)
        elif min_c >= 18.0:
            con.append(f"temperatures remained mild (>= {min_c:.1f} °C)")
            if use_contradictory:
                sc -= 0.65
    else:
        miss.extend(["ambient_temp_c", "battery_temp_c"])
    trel = _temporal_relation(a_ts, effect_ts)
    if t_trust < 0.70 and use_contradictory:
        sc -= 0.80
    out.append(("cold_ambient_effect", "Cold ambient / traction battery resistance penalty", sup, con, trel, t_trust, miss, sc))

    # 4. Battery degradation / cell imbalance
    sup, con, miss = [], [], []
    sc = 0.05
    if spread_pts:
        max_sp = max(v for _, v in spread_pts)
        if max_sp >= 100.0:
            sc += 1.05
            sup.append(f"elevated cell voltage spread ({max_sp:.0f} mV)")
        else:
            con.append(f"cell balance normal (max spread {max_sp:.0f} mV)")
            if use_contradictory:
                sc -= 0.65
    else:
        miss.append("cell_voltage_spread_mv")
    if t_trust < 0.70 and use_contradictory:
        sc -= 0.80
    out.append(("battery_degradation_or_fault", "Traction battery imbalance / degradation", sup, con, "unavailable", t_trust, miss, sc))

    # 5. Sensor corruption
    sup, con, miss = [], [], []
    sc = 0.05
    if t_trust < 0.70:
        sc += 1.40 + (0.70 - t_trust)
        sup.append(f"low Q-SIG measurement trust (T={t_trust:.2f})")
    else:
        con.append(f"measurement passed Q-SIG integrity checks (T={t_trust:.2f})")
        if use_contradictory:
            sc -= 0.95
    out.append(("sensor_corruption", "Telemetry / sensor measurement corruption", sup, con, "unavailable", 1.0 - t_trust, miss, sc))

    # 6. Unknown residual
    missing_all = sorted({m for item in out[:4] for m in item[6]})
    max_spec = max(item[7] for item in out[:5])
    unk_sc = 0.35 if max_spec < 0.55 else 0.05
    sup, con = [], []
    if len(missing_all) >= 2:
        unk_sc += 0.25
        sup.append(f"missing diagnostic channels ({', '.join(missing_all[:3])})")
    if max_spec >= 0.90 and t_trust >= 0.75:
        con.append("strong corroborated evidence supports a specific cause")
        if use_contradictory:
            unk_sc -= 0.35
    out.append(("unknown_unexplained", "Unknown / insufficient evidence", sup, con, "unavailable", t_trust, missing_all, unk_sc))
    return out


def diagnose_deviation(
    target_signal: str,
    all_series: dict[str, list[tuple[int, float]]],
    window_start: int,
    window_end: int,
    *,
    query_tool: str = "explain_change",
    use_contradictory: bool = True,
    baselines: dict[str, tuple[float, float]] | None = None,
    physics_report: object | None = None,
    baseline_assessments: dict[str, object] | None = None,
    security_event: object | None = None,
) -> DiagnosticReport:
    """Rank competing hypotheses deterministically using Dual-Axis Q-SIG + physics residuals + baselines."""
    da = assess_dual_axis(
        query_tool,
        [target_signal],
        all_series,
        window_start,
        window_end,
        baselines=baselines,
        physics_report=physics_report,
        baseline_assessments=baseline_assessments,
        security_event=security_event,
    )
    if target_signal in ("battery_temp_c", "cell_voltage_spread_mv"):
        raw_items = _diagnose_battery_temperature(
            all_series, da, window_start, window_end, use_contradictory=use_contradictory
        )
    else:
        raw_items = _diagnose_energy_or_range(
            all_series, da, window_start, window_end, use_contradictory=use_contradictory
        )

    # Integrate deterministic Physics Consistency Engine residuals into hypothesis evidence (Milestone 4 Phase 3)
    if physics_report is not None:
        meas_bad = int(getattr(physics_report, "measurement_inconsistency_count", 0) or 0)
        res_by_id = {r.check_id: r for r in getattr(physics_report, "residuals", ())}
        adjusted = []
        for hid, title, sup, con, trel, trust, miss, sc in raw_items:
            sup_l, con_l = list(sup), list(con)
            if meas_bad > 0:
                if hid == "sensor_corruption":
                    sc += 0.90 * min(2, meas_bad)
                    for r in res_by_id.values():
                        if r.status == "INCONSISTENT_MEASUREMENT":
                            sup_l.append(f"physics[{r.check_id}]: {r.explanation}")
                elif hid != "unknown_unexplained" and use_contradictory:
                    sc -= 0.45 * min(2, meas_bad)
                    con_l.append(f"{meas_bad} physics measurement invariant violation(s) lower confidence in physical fault")
            else:
                r_cell = res_by_id.get("cell_voltage_imbalance")
                r_tspread = res_by_id.get("cell_temperature_spread")
                r_tload = res_by_id.get("thermal_load_consistency")
                if hid in ("cell_imbalance_internal_fault", "battery_degradation_or_fault"):
                    if r_cell is not None and r_cell.status == "ABNORMAL_VEHICLE_STATE":
                        sc += 0.35
                        sup_l.append(f"physics[cell_voltage_imbalance]: {r_cell.explanation}")
                    if r_tspread is not None and r_tspread.status == "ABNORMAL_VEHICLE_STATE":
                        sc += 0.30
                        sup_l.append(f"physics[cell_temperature_spread]: {r_tspread.explanation}")
                elif hid == "cooling_system_abnormality":
                    if r_tload is not None and r_tload.status == "ABNORMAL_VEHICLE_STATE":
                        sc += 0.25
                        sup_l.append(f"physics[thermal_load_consistency]: {r_tload.explanation}")
                elif hid == "high_charge_discharge_load":
                    if r_tload is not None and r_tload.status == "ABNORMAL_VEHICLE_STATE" and use_contradictory:
                        sc -= 0.30
                        con_l.append("physics[thermal_load_consistency]: thermal rise occurred under low electrical load")
            adjusted.append((hid, title, sup_l, con_l, trel, trust, miss, sc))
        raw_items = adjusted

    if security_event is not None and getattr(security_event, "blocks_telemetry_trust", False):
        sec_v = getattr(security_event, "verdict", "CAN_ANOMALY")
        sec_f = getattr(security_event, "freshness_status", "FRESHNESS_UNVERIFIABLE")
        sec_e = getattr(security_event, "epistemic_level", "STATISTICAL_SUSPICION")
        adjusted_sec = []
        for hid, title, sup, con, trel, trust, miss, sc in raw_items:
            sup_l, con_l = list(sup), list(con)
            if hid == "sensor_corruption":
                sc += 1.40
                sup_l.append(f"cansec[{sec_v}]: {sec_f} ({sec_e}) invalidates CAN measurement origin")
            elif hid != "unknown_unexplained" and use_contradictory:
                sc -= 0.70
                con_l.append(f"cansec[{sec_v}]: CAN bus integrity/freshness warning weakens physical fault claim")
            adjusted_sec.append((hid, title, sup_l, con_l, trel, trust, miss, sc))
        raw_items = adjusted_sec

    probs = _normalize_scores({it[0]: it[7] for it in raw_items})
    hyps = [
        HypothesisScore(
            hypothesis_id=hid,
            title=title,
            supporting_evidence=tuple(sup),
            contradictory_evidence=tuple(con),
            temporal_evidence=trel,
            signal_trust=round(trust, 4),
            missing_evidence=tuple(miss),
            raw_score=round(raw_sc, 4),
            confidence=round(probs[hid], 4),
        )
        for hid, title, sup, con, trel, trust, miss, raw_sc in raw_items
    ]
    hyps.sort(key=lambda h: (-h.confidence, h.hypothesis_id))
    top_conf = hyps[0].confidence
    margin = top_conf - (hyps[1].confidence if len(hyps) > 1 else 0.0)
    ambiguous = (top_conf < 0.65) or (margin < 0.25) or (hyps[0].hypothesis_id == "unknown_unexplained")

    return DiagnosticReport(
        version=DIAG_VERSION,
        target_signal=target_signal,
        operating_state=da.operating_state.state,
        dual_axis=da,
        ranked_hypotheses=tuple(hyps),
        top_hypothesis=hyps[0].hypothesis_id,
        top_confidence=top_conf,
        margin_top2=round(margin, 4),
        ambiguous=ambiguous,
        use_contradictory=use_contradictory,
    )


def diagnose_earliest_event_baseline(
    target_signal: str,
    all_series: dict[str, list[tuple[int, float]]],
) -> str:
    """Naive baseline for Experiment E6: pick whichever channel crossed a threshold earliest.

    Ignores sensor integrity (so an early Kelvin/spike glitch fools it), ignores contradictory
    evidence, and lacks open-set abstention.
    """
    candidates: list[tuple[int, str]] = []
    checks = (
        ("pack_current_a", 70.0, True, "high_charge_discharge_load"),
        ("pack_power_kw", 30.0, True, "high_charge_discharge_load"),
        ("compressor_power_w", 1200.0, True, "hvac_auxiliary_load" if target_signal != "battery_temp_c" else "cooling_system_abnormality"),
        ("ambient_temp_c", 35.0, True, "ambient_thermal_effect"),
        ("cell_voltage_spread_mv", 100.0, True, "cell_imbalance_internal_fault"),
        ("speed_kmh", 95.0, True, "high_speed_aero_drag"),
    )
    for sig, thr, above, hyp in checks:
        pts = all_series.get(sig, [])
        ts = _onset_ts([(t, abs(v)) for t, v in pts] if sig in ("pack_current_a", "pack_power_kw") else pts, thr, above=above)
        if ts is not None:
            candidates.append((ts, hyp))
    if not candidates:
        return "unknown_unexplained"
    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]
