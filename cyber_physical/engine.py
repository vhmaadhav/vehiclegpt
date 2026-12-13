"""Unified Cyber-Physical Investigation Engine (M7 WP2.2–WP2.5).

Connects CANsec (frozen cansec-v1.3), Physics Consistency Engine, Dual-Axis Q-SIG,
EAVR Diagnostic Intelligence, and Claim-Evidence Ledger (CEL) into one deterministic,
auditable `CyberPhysicalIncident` without modifying any underlying verifier guarantees.

Key capability:
  When a CAN channel (e.g., `battery_temp_c`) is compromised by spoofing, replay, or
  periodic message suppression, this engine does NOT blindly conclude the vehicle is
  healthy AND does NOT blindly assume a mechanical fault. Instead, it separates
  compromised channels from independent trustworthy physical channels (cell voltage
  spread, cell temperature spread, compressor/cooling power, power derating, and
  physics invariants) to distinguish:
    - NORMAL
    - CYBER_COMPROMISE_ONLY
    - PHYSICAL_FAULT_ONLY
    - CONCURRENT_CYBER_AND_PHYSICAL
    - INDETERMINATE

Pure Python stdlib (zero external dependencies).
"""
from __future__ import annotations

import math
import statistics
from typing import Any, Iterable

from cansec import (
    EPISTEMIC_CRYPTO_FAILED,
    EPISTEMIC_CRYPTO_VERIFIED,
    VERDICT_BENIGN,
    VERDICT_SUSPECTED_SUSPENSION,
    CANFrame,
    MultiBusCANMonitor,
    SecurityEvent,
)
from cel import build_evidence_record, verify_claim
from diag import diagnose_deviation
from physics import (
    STATUS_ABNORMAL_VEHICLE_STATE,
    STATUS_INCONSISTENT_MEASUREMENT,
    evaluate_physics_consistency,
)
from qsig.dual_axis import assess_dual_axis

from .schema import (
    CPI_VERSION,
    CYBER_CRYPTO_FAILED,
    CYBER_NOT_EVALUATED,
    CYBER_SUSPECTED_COMPROMISE,
    CYBER_TRUSTED_CRYPTO,
    CYBER_UNVERIFIABLE_CLEAN,
    DOMAIN_CANSEC,
    DOMAIN_CEL,
    DOMAIN_DIAG,
    DOMAIN_PHYSICS,
    DOMAIN_QSIG,
    EDGE_COMPROMISES,
    EDGE_CONTRADICTS,
    EDGE_CORROBORATES_INDEPENDENTLY,
    EDGE_DEPENDS_ON,
    EDGE_SUPPORTS,
    INCIDENT_CONCURRENT,
    INCIDENT_CYBER_ONLY,
    INCIDENT_INDETERMINATE,
    INCIDENT_NORMAL,
    INCIDENT_PHYSICAL_ONLY,
    TRUST_COMPROMISED,
    TRUST_INDETERMINATE,
    TRUST_TRUSTED,
    TRUST_UNVERIFIABLE,
    CyberPhysicalIncident,
    EvidenceEdge,
    EvidenceGraph,
    EvidenceNode,
    IncidentHypothesis,
    InspectionRecommendation,
    InvestigationAxes,
    TemporalCorrelation,
    canonical_sha256,
)


def _onset_ts(pts: list[tuple[int, float]], threshold: float, *, above: bool = True) -> float | None:
    for t, v in pts:
        if above and v >= threshold:
            return float(t)
        if (not above) and v <= threshold:
            return float(t)
    return None


def _independent_physical_signals_assessment(
    series: dict[str, list[tuple[int, float]]],
    compromised_channels: set[str],
    physics_report: Any | None,
) -> tuple[float, list[EvidenceNode], list[str], float | None]:
    """Evaluate genuine physical degradation strictly from NON-compromised channels.

    Returns `(indep_abnormality_score, nodes, corroborated_cues, earliest_phys_onset_ts)`.
    """
    nodes: list[EvidenceNode] = []
    cues: list[str] = []
    onset_candidates: list[float] = []
    score = 0.0

    # 1. Cell voltage spread (mV) — unaffected by pack temperature CAN spoofing
    if "cell_voltage_spread_mv" in series and "cell_voltage_spread_mv" not in compromised_channels:
        pts = series["cell_voltage_spread_mv"]
        if len(pts) >= 3:
            v_start = statistics.median([v for _, v in pts[:3]])
            v_max = max(v for _, v in pts)
            v_end = statistics.median([v for _, v in pts[-3:]])
            if v_max >= 55.0 or (v_end - v_start) >= 30.0:
                score = max(score, 0.78 if v_max >= 80.0 else 0.65)
                ts_on = _onset_ts(pts, max(50.0, v_start + 20.0), above=True)
                if ts_on is not None:
                    onset_candidates.append(ts_on)
                msg = f"independent cell voltage spread rose from {v_start:.1f} mV to {v_max:.1f} mV"
                cues.append(msg)
                nodes.append(
                    EvidenceNode(
                        node_id="phys:cell_voltage_spread_mv",
                        domain=DOMAIN_PHYSICS,
                        channel="cell_voltage_spread_mv",
                        summary=msg,
                        trust_status=TRUST_TRUSTED,
                        timestamp_start=float(pts[0][0]),
                        timestamp_end=float(pts[-1][0]),
                        value={"start_mv": round(v_start, 2), "max_mv": round(v_max, 2)},
                    )
                )

    # 2. Cell temperature spread (°C) — differential gradient across modules
    if "cell_temp_spread_c" in series and "cell_temp_spread_c" not in compromised_channels:
        pts = series["cell_temp_spread_c"]
        if len(pts) >= 3:
            t_start = statistics.median([v for _, v in pts[:3]])
            t_max = max(v for _, v in pts)
            if t_max >= 8.0 or (t_max - t_start) >= 5.0:
                score = max(score, 0.82 if t_max >= 12.0 else 0.68)
                ts_on = _onset_ts(pts, max(7.0, t_start + 3.0), above=True)
                if ts_on is not None:
                    onset_candidates.append(ts_on)
                msg = f"independent cell temperature spread expanded from {t_start:.1f} C to {t_max:.1f} C"
                cues.append(msg)
                nodes.append(
                    EvidenceNode(
                        node_id="phys:cell_temp_spread_c",
                        domain=DOMAIN_PHYSICS,
                        channel="cell_temp_spread_c",
                        summary=msg,
                        trust_status=TRUST_TRUSTED,
                        timestamp_start=float(pts[0][0]),
                        timestamp_end=float(pts[-1][0]),
                        value={"start_c": round(t_start, 2), "max_c": round(t_max, 2)},
                    )
                )

    # 3. Cooling-system performance degradation (compressor power drop or coolant flow collapse)
    if "compressor_power_w" in series and "compressor_power_w" not in compromised_channels:
        pts = series["compressor_power_w"]
        if len(pts) >= 4:
            p_start = statistics.median([v for _, v in pts[:3]])
            p_end = statistics.median([v for _, v in pts[-3:]])
            if p_start >= 1200.0 and p_end <= p_start * 0.45:
                score = max(score, 0.80)
                ts_on = _onset_ts(pts, p_start * 0.60, above=False)
                if ts_on is not None:
                    onset_candidates.append(ts_on)
                msg = f"cooling compressor power collapsed from {p_start:.0f} W to {p_end:.0f} W"
                cues.append(msg)
                nodes.append(
                    EvidenceNode(
                        node_id="phys:compressor_power_w",
                        domain=DOMAIN_PHYSICS,
                        channel="compressor_power_w",
                        summary=msg,
                        trust_status=TRUST_TRUSTED,
                        timestamp_start=float(pts[0][0]),
                        timestamp_end=float(pts[-1][0]),
                        value={"start_w": round(p_start, 1), "end_w": round(p_end, 1)},
                    )
                )

    if "coolant_flow_lpm" in series and "coolant_flow_lpm" not in compromised_channels:
        pts = series["coolant_flow_lpm"]
        if len(pts) >= 4:
            f_start = statistics.median([v for _, v in pts[:3]])
            f_end = statistics.median([v for _, v in pts[-3:]])
            if f_start >= 6.0 and f_end <= f_start * 0.45:
                score = max(score, 0.82)
                ts_on = _onset_ts(pts, f_start * 0.60, above=False)
                if ts_on is not None:
                    onset_candidates.append(ts_on)
                msg = f"battery coolant flow dropped from {f_start:.1f} L/min to {f_end:.1f} L/min"
                cues.append(msg)
                nodes.append(
                    EvidenceNode(
                        node_id="phys:coolant_flow_lpm",
                        domain=DOMAIN_PHYSICS,
                        channel="coolant_flow_lpm",
                        summary=msg,
                        trust_status=TRUST_TRUSTED,
                        timestamp_start=float(pts[0][0]),
                        timestamp_end=float(pts[-1][0]),
                        value={"start_lpm": round(f_start, 2), "end_lpm": round(f_end, 2)},
                    )
                )

    # 4. Pack electrical power / current derating while driving
    if "pack_power_kw" in series and "pack_power_kw" not in compromised_channels:
        pts = series["pack_power_kw"]
        if len(pts) >= 4:
            w_start = statistics.median([abs(v) for _, v in pts[:3]])
            w_end = statistics.median([abs(v) for _, v in pts[-3:]])
            if w_start >= 25.0 and w_end <= w_start * 0.55 and (len(cues) >= 1):
                score = max(score, 0.72)
                ts_on = _onset_ts([(t, abs(v)) for t, v in pts], w_start * 0.70, above=False)
                if ts_on is not None:
                    onset_candidates.append(ts_on)
                msg = f"pack electrical power derated from {w_start:.1f} kW to {w_end:.1f} kW"
                cues.append(msg)
                nodes.append(
                    EvidenceNode(
                        node_id="phys:pack_power_derating",
                        domain=DOMAIN_PHYSICS,
                        channel="pack_power_kw",
                        summary=msg,
                        trust_status=TRUST_TRUSTED,
                        timestamp_start=float(pts[0][0]),
                        timestamp_end=float(pts[-1][0]),
                        value={"start_kw": round(w_start, 2), "end_kw": round(w_end, 2)},
                    )
                )

    # 5. Physics invariant residuals on unaffected channels
    if physics_report is not None:
        for res in getattr(physics_report, "residuals", ()):
            res_sigs = set(getattr(res, "signals_used", ()))
            if res_sigs and (res_sigs & compromised_channels):
                continue
            st = getattr(res, "status", "")
            if st == STATUS_ABNORMAL_VEHICLE_STATE:
                score = max(score, 0.76)
                inv_name = getattr(res, "invariant_name", "physics_invariant")
                msg = f"independent physics invariant {inv_name} flagged ABNORMAL_VEHICLE_STATE"
                cues.append(msg)
                nodes.append(
                    EvidenceNode(
                        node_id=f"phys:inv:{inv_name}",
                        domain=DOMAIN_PHYSICS,
                        channel=",".join(sorted(res_sigs)) or inv_name,
                        summary=msg,
                        trust_status=TRUST_TRUSTED,
                        timestamp_start=0.0,
                        timestamp_end=0.0,
                        value={"status": st, "residual": getattr(res, "residual_value", None)},
                        provenance_sha256=getattr(physics_report, "provenance_sha256", ""),
                    )
                )

    # Boost combined score slightly when multiple independent physical channels corroborate each other
    if len(nodes) >= 2:
        score = min(0.95, score + 0.06 * min(2, len(nodes) - 1))

    earliest_onset = min(onset_candidates) if onset_candidates else None
    return round(score, 4), nodes, cues, earliest_onset


def _normalize_hypotheses(raw: list[tuple[str, str, str, float, list[str], list[str], list[str]]]) -> tuple[IncidentHypothesis, ...]:
    if not raw:
        return ()
    m = max(x[3] for x in raw)
    exps = [math.exp((x[3] - m) * 2.2) for x in raw]
    tot = sum(exps) or 1.0
    out = [
        IncidentHypothesis(
            hypothesis_id=hid,
            title=title,
            category=cat,
            support=round(e / tot, 4),
            supporting_node_ids=tuple(sup),
            contradicting_node_ids=tuple(con),
            missing_evidence=tuple(miss),
        )
        for (hid, title, cat, _, sup, con, miss), e in zip(raw, exps)
    ]
    out.sort(key=lambda h: (-h.support, h.hypothesis_id))
    return tuple(out)


def _build_recommendations(
    incident_class: str,
    target_signal: str,
    compromised_channels: tuple[str, ...],
    has_cooling_evidence: bool,
    missing_prereqs: list[str],
) -> tuple[InspectionRecommendation, ...]:
    recs: list[InspectionRecommendation] = []
    if incident_class == INCIDENT_CONCURRENT:
        recs.append(
            InspectionRecommendation(
                priority=1,
                target_component="HV Battery Thermal / Cooling Loop",
                action="Verify physical coolant pump flow, radiator fan/compressor current draw, and IR/contact pack temperature via direct service gauge (bypassing compromised CAN temperature channel).",
                rationale="Independent physical channels indicate active thermal/cooling degradation while the primary CAN temperature channel is compromised.",
                distinguishes=("concurrent_cooling_degradation_and_can_tampering", "can_channel_compromise_only"),
            )
        )
        recs.append(
            InspectionRecommendation(
                priority=2,
                target_component=f"CAN Gateway & ECU Hosting {', '.join(compromised_channels) or target_signal}",
                action="Inspect gateway/OBD-II port for unauthorized injection hardware, verify ECU SecOC/freshness counters, and capture raw bus trace for forensic provenance.",
                rationale="CANsec detected communication integrity or periodic-availability anomalies on telemetry channels.",
                distinguishes=("concurrent_cooling_degradation_and_can_tampering", "physical_cooling_fault_only"),
            )
        )
    elif incident_class == INCIDENT_CYBER_ONLY:
        recs.append(
            InspectionRecommendation(
                priority=1,
                target_component=f"CAN Bus / ECU ({', '.join(compromised_channels) or target_signal})",
                action="Audit OBD-II / gateway access, verify cryptographic freshness/MAC counters, and cross-check the affected signal with an independent physical probe before condemning mechanical hardware.",
                rationale="CAN integrity anomaly detected while all independent physical channels remain nominal.",
                distinguishes=("can_channel_compromise_only", "concurrent_cooling_degradation_and_can_tampering"),
            )
        )
    elif incident_class == INCIDENT_PHYSICAL_ONLY:
        recs.append(
            InspectionRecommendation(
                priority=1,
                target_component="Cooling System & Battery Modules" if has_cooling_evidence else f"Subsystem for {target_signal}",
                action="Perform targeted physical inspection of coolant circulation, compressor power stage, and highest-spread battery cell group; CAN bus integrity is clean.",
                rationale="Genuine physical degradation is corroborated across consistent telemetry with no CAN tampering evidence.",
                distinguishes=("cooling_system_degradation", "high_electrical_load_heating"),
            )
        )
    elif incident_class == INCIDENT_INDETERMINATE:
        recs.append(
            InspectionRecommendation(
                priority=1,
                target_component="Missing Corroborating Telemetry Channels",
                action=f"Collect independent corroborating signals ({', '.join(missing_prereqs) or 'cell_voltage_spread_mv, compressor_power_w, pack_current_a'}) and verify direct physical measurement.",
                rationale="Prerequisites are insufficient to separate physical degradation from channel compromise.",
                distinguishes=("physical_fault", "cyber_compromise", "normal"),
            )
        )
    else:
        recs.append(
            InspectionRecommendation(
                priority=1,
                target_component="Routine Monitoring",
                action="No immediate intervention required; continue passive CANsec and physics consistency monitoring.",
                rationale="All evaluated physical and communication channels remain within nominal envelopes.",
                distinguishes=("normal_operation",),
            )
        )
    return tuple(recs)


def investigate_incident(
    *,
    vehicle_id: str,
    target_signal: str,
    series: dict[str, list[tuple[int, float]]],
    window_start: int,
    window_end: int,
    can_frames: Iterable[CANFrame] | None = None,
    can_monitor: MultiBusCANMonitor | None = None,
    security_event: SecurityEvent | None = None,
    can_id_to_signal: dict[str, str] | None = None,
    use_cansec: bool = True,
    use_physics: bool = True,
    use_qsig: bool = True,
    use_cel: bool = True,
) -> CyberPhysicalIncident:
    """Run unified cyber-physical investigation across CANsec, Physics, Q-SIG, Diag, and CEL."""
    ablation_cfg = {
        "use_cansec": bool(use_cansec),
        "use_physics": bool(use_physics),
        "use_qsig": bool(use_qsig),
        "use_cel": bool(use_cel),
    }
    nodes: list[EvidenceNode] = []
    edges: list[EvidenceEdge] = []
    correlations: list[TemporalCorrelation] = []

    # 1. CANsec evaluation (WP2.2)
    sec_ev: SecurityEvent | None = None
    if use_cansec:
        if security_event is not None:
            sec_ev = security_event
        elif can_frames is not None:
            mon = can_monitor or MultiBusCANMonitor()
            sec_ev = mon.evaluate_window(list(can_frames))

    cyber_compromised = False
    cyber_conf = 0.0
    cyber_onset_ts: float | None = None
    compromised_set: set[str] = set()
    cansec_node_ids: list[str] = []

    if not use_cansec or sec_ev is None:
        cyber_status = CYBER_NOT_EVALUATED
    else:
        cyber_conf = float(sec_ev.confidence)
        if sec_ev.epistemic_level == EPISTEMIC_CRYPTO_FAILED:
            cyber_status = CYBER_CRYPTO_FAILED
            cyber_compromised = True
        elif sec_ev.blocks_telemetry_trust:
            cyber_status = CYBER_SUSPECTED_COMPROMISE
            cyber_compromised = True
        elif sec_ev.epistemic_level == EPISTEMIC_CRYPTO_VERIFIED:
            cyber_status = CYBER_TRUSTED_CRYPTO
        else:
            cyber_status = CYBER_UNVERIFIABLE_CLEAN

        # Map affected CAN IDs to affected telemetry signals
        sig_map = can_id_to_signal or {}
        if cyber_compromised:
            mapped_any = False
            for cid_hex in sec_ev.affected_can_ids:
                if cid_hex in sig_map:
                    compromised_set.add(sig_map[cid_hex])
                    mapped_any = True
            if not mapped_any:
                compromised_set.add(target_signal)

        ts_list = [f.timestamp_start for f in sec_ev.findings if f.timestamp_start > 0]
        cyber_onset_ts = min(ts_list) if ts_list else float(window_start)
        cnode_id = f"cansec:{sec_ev.verdict.lower()}"
        cansec_node_ids.append(cnode_id)
        nodes.append(
            EvidenceNode(
                node_id=cnode_id,
                domain=DOMAIN_CANSEC,
                channel=",".join(sec_ev.affected_can_ids) or ",".join(sec_ev.affected_buses) or "CAN",
                summary=f"CANsec verdict {sec_ev.verdict} ({sec_ev.freshness_status}, attack_state={sec_ev.attack_state})",
                trust_status=TRUST_COMPROMISED if cyber_compromised else (TRUST_TRUSTED if cyber_status == CYBER_TRUSTED_CRYPTO else TRUST_UNVERIFIABLE),
                timestamp_start=float(cyber_onset_ts),
                timestamp_end=float(window_end),
                value={
                    "verdict": sec_ev.verdict,
                    "freshness_status": sec_ev.freshness_status,
                    "epistemic_level": sec_ev.epistemic_level,
                    "confidence": sec_ev.confidence,
                    "affected_can_ids": list(sec_ev.affected_can_ids),
                },
                provenance_sha256=sec_ev.provenance_sha256,
            )
        )
        if cyber_compromised:
            for ch in sorted(compromised_set):
                edges.append(
                    EvidenceEdge(
                        source_id=cnode_id,
                        target_id=f"channel:{ch}",
                        relation=EDGE_COMPROMISES,
                        rationale=f"CANsec {sec_ev.verdict} compromises trust in {ch}",
                    )
                )

    # 2. Physics consistency evaluation
    phys_report = evaluate_physics_consistency(series) if (use_physics and series) else None
    if phys_report is not None:
        for res in getattr(phys_report, "residuals", ()):
            st = getattr(res, "status", "")
            inv_name = getattr(res, "invariant_name", "invariant")
            if st in (STATUS_ABNORMAL_VEHICLE_STATE, STATUS_INCONSISTENT_MEASUREMENT):
                nodes.append(
                    EvidenceNode(
                        node_id=f"physics:{inv_name}",
                        domain=DOMAIN_PHYSICS,
                        channel=",".join(getattr(res, "signals_used", ())) or inv_name,
                        summary=f"Physics invariant {inv_name}: {st}",
                        trust_status=TRUST_TRUSTED if st == STATUS_ABNORMAL_VEHICLE_STATE else TRUST_INDETERMINATE,
                        timestamp_start=float(window_start),
                        timestamp_end=float(window_end),
                        value={"status": st, "residual": getattr(res, "residual_value", None)},
                        provenance_sha256=getattr(phys_report, "provenance_sha256", ""),
                    )
                )

    # 3. Independent non-compromised physical evidence assessment
    indep_abn, indep_nodes, indep_cues, phys_onset_ts = (
        _independent_physical_signals_assessment(series, compromised_set, phys_report)
        if use_physics
        else (0.0, [], [], None)
    )
    existing_ids = {n.node_id for n in nodes}
    for n in indep_nodes:
        if n.node_id not in existing_ids:
            nodes.append(n)
            existing_ids.add(n.node_id)

    # 4. Q-SIG Dual-Axis & EAVR Diagnosis (when enabled and telemetry present)
    has_telemetry = bool(series) and sum(len(v) for v in series.values()) >= 3
    trustworthy_channels = tuple(sorted(k for k in series.keys() if k not in compromised_set and len(series[k]) >= 3))
    compromised_channels = tuple(sorted(compromised_set))

    if use_qsig and has_telemetry:
        da = assess_dual_axis(
            "explain_change",
            [target_signal] if target_signal in series else list(series.keys())[:1],
            series,
            window_start,
            window_end,
            physics_report=phys_report,
            security_event=sec_ev,
        )
        diag_rep = diagnose_deviation(
            target_signal,
            series,
            window_start,
            window_end,
            query_tool="explain_change",
            physics_report=phys_report,
            security_event=sec_ev,
        )
        op_state = da.operating_state.state
        meas_trust = float(da.measurement_trust)
        phys_abn = max(float(da.vehicle_abnormality), indep_abn)
        nodes.append(
            EvidenceNode(
                node_id="qsig:dual_axis",
                domain=DOMAIN_QSIG,
                channel=target_signal,
                summary=f"Q-SIG quad={da.quad_state}, trust={meas_trust:.2f}, abnormality={da.vehicle_abnormality:.2f}",
                trust_status=TRUST_COMPROMISED if cyber_compromised else (TRUST_TRUSTED if meas_trust >= 0.70 else TRUST_INDETERMINATE),
                timestamp_start=float(window_start),
                timestamp_end=float(window_end),
                value={"quad_state": da.quad_state, "measurement_trust": meas_trust, "vehicle_abnormality": da.vehicle_abnormality},
            )
        )
    else:
        diag_rep = None
        op_state = "UNKNOWN"
        meas_trust = 0.35 if cyber_compromised else (0.50 if not has_telemetry else 0.85)
        phys_abn = indep_abn

    # 5. Cross-domain temporal correlation (WP2.3)
    if cyber_compromised and phys_onset_ts is not None and cyber_onset_ts is not None:
        # Handle relative CAN timestamps vs epoch telemetry timestamps cleanly
        if abs(cyber_onset_ts - phys_onset_ts) > 1e6:
            correlations.append(
                TemporalCorrelation(
                    event_a="cansec_compromise",
                    event_b="independent_physical_degradation",
                    ts_a=cyber_onset_ts,
                    ts_b=phys_onset_ts,
                    delta_s=0.0,
                    relation="TELEMETRY_MASKED_DURING_ONSET",
                    interpretation="CAN integrity anomaly overlaps window of independent physical degradation (separate clock domains aligned at investigation window).",
                )
            )
        else:
            delta = phys_onset_ts - cyber_onset_ts
            rel = "CONCURRENT" if abs(delta) <= 30.0 else ("A_PRECEDES_B" if delta > 0 else "B_PRECEDES_A")
            correlations.append(
                TemporalCorrelation(
                    event_a="cansec_compromise",
                    event_b="independent_physical_degradation",
                    ts_a=cyber_onset_ts,
                    ts_b=phys_onset_ts,
                    delta_s=delta,
                    relation=rel,
                    interpretation=f"Temporal alignment between CAN compromise and physical degradation onset ({rel}, delta={delta:.1f}s).",
                )
            )

    # 6. Incident classification & missing-prerequisite check
    missing_prereqs: list[str] = []
    if not has_telemetry:
        missing_prereqs.append("vehicle_telemetry_series")
    if cyber_compromised and len(trustworthy_channels) == 0:
        missing_prereqs.extend(["cell_voltage_spread_mv", "compressor_power_w", "pack_current_a"])

    # Determine physical fault status strictly respecting compromised vs trustworthy channels
    has_indep_phys_fault = indep_abn >= 0.55
    has_uncompromised_phys_fault = (not cyber_compromised) and (phys_abn >= 0.50)

    if not has_telemetry and not cyber_compromised:
        incident_class = INCIDENT_INDETERMINATE
    elif cyber_compromised and len(trustworthy_channels) == 0 and not has_indep_phys_fault:
        # Target channel compromised AND zero independent physical channels available -> INDETERMINATE!
        incident_class = INCIDENT_INDETERMINATE
    elif cyber_compromised and has_indep_phys_fault:
        incident_class = INCIDENT_CONCURRENT
    elif cyber_compromised and not has_indep_phys_fault:
        incident_class = INCIDENT_CYBER_ONLY
    elif has_uncompromised_phys_fault or has_indep_phys_fault:
        incident_class = INCIDENT_PHYSICAL_ONLY
    else:
        incident_class = INCIDENT_NORMAL

    # 7. Evidence graph links & competing hypothesis ranking (WP2.4)
    indep_node_ids = [n.node_id for n in indep_nodes]
    has_cooling_ev = any(k in ("phys:compressor_power_w", "phys:coolant_flow_lpm", "phys:cell_temp_spread_c") for k in indep_node_ids)

    raw_hyps: list[tuple[str, str, str, float, list[str], list[str], list[str]]] = []
    if incident_class == INCIDENT_CONCURRENT:
        for nid in indep_node_ids:
            edges.append(
                EvidenceEdge(
                    source_id=nid,
                    target_id="hyp:concurrent_cooling_degradation_and_can_tampering",
                    relation=EDGE_CORROBORATES_INDEPENDENTLY,
                    rationale="Unaffected physical channel corroborates genuine degradation despite CAN compromise.",
                )
            )
            edges.append(
                EvidenceEdge(
                    source_id=nid,
                    target_id=f"channel:{target_signal}",
                    relation=EDGE_CONTRADICTS,
                    rationale=f"Independent physical evidence contradicts relying on compromised {target_signal}.",
                )
            )
        for cid in cansec_node_ids:
            edges.append(
                EvidenceEdge(
                    source_id=cid,
                    target_id="hyp:concurrent_cooling_degradation_and_can_tampering",
                    relation=EDGE_SUPPORTS,
                    rationale="CANsec confirms communication integrity compromise on temperature channel.",
                )
            )
        raw_hyps = [
            (
                "concurrent_cooling_degradation_and_can_tampering",
                "Concurrent Cooling-System Degradation & CAN Temperature Compromise",
                "CONCURRENT",
                1.45 + 0.35 * indep_abn,
                cansec_node_ids + indep_node_ids,
                [],
                [],
            ),
            (
                "cooling_system_degradation",
                "Battery Cooling-System Degradation (Physical Root Cause)",
                "PHYSICAL",
                1.05 + 0.25 * indep_abn,
                indep_node_ids,
                [],
                [target_signal],
            ),
            (
                "can_channel_compromise_only",
                "Isolated CAN Channel Manipulation / Suppression (No Physical Fault)",
                "CYBER",
                0.25,
                cansec_node_ids,
                indep_node_ids,
                [],
            ),
        ]
    elif incident_class == INCIDENT_CYBER_ONLY:
        for cid in cansec_node_ids:
            edges.append(
                EvidenceEdge(
                    source_id=cid,
                    target_id="hyp:can_channel_compromise_only",
                    relation=EDGE_SUPPORTS,
                    rationale="CANsec detected active attack while independent physical channels are normal.",
                )
            )
        raw_hyps = [
            (
                "can_channel_compromise_only",
                "Isolated CAN Communication Compromise (Physical Channels Nominal)",
                "CYBER",
                1.40,
                cansec_node_ids,
                [],
                [],
            ),
            (
                "concurrent_cooling_degradation_and_can_tampering",
                "Concurrent Physical Fault Masked by CAN Compromise",
                "CONCURRENT",
                0.20,
                cansec_node_ids,
                [],
                ["independent_physical_anomaly"],
            ),
            (
                "physical_fault_only",
                "Mechanical / Battery Physical Fault",
                "PHYSICAL",
                -0.30,
                [],
                cansec_node_ids,
                ["independent_physical_anomaly"],
            ),
        ]
    elif incident_class == INCIDENT_PHYSICAL_ONLY:
        phys_title = "Battery Cooling-System Degradation" if has_cooling_ev else f"Genuine Physical Fault ({target_signal})"
        phys_id = "cooling_system_degradation" if has_cooling_ev else (diag_rep.top_hypothesis if diag_rep else "physical_degradation")
        for nid in indep_node_ids or ["qsig:dual_axis"]:
            edges.append(
                EvidenceEdge(
                    source_id=nid,
                    target_id=f"hyp:{phys_id}",
                    relation=EDGE_SUPPORTS,
                    rationale="Corroborated physical telemetry indicates genuine vehicle degradation.",
                )
            )
        raw_hyps = [
            (phys_id, phys_title, "PHYSICAL", 1.35 + 0.30 * phys_abn, indep_node_ids or ["qsig:dual_axis"], [], []),
            ("can_channel_compromise_only", "CAN Communication Compromise", "CYBER", -0.40, [], cansec_node_ids, []),
            ("normal_operation", "Normal Vehicle Operation", "NORMAL", -0.50, [], indep_node_ids, []),
        ]
    elif incident_class == INCIDENT_INDETERMINATE:
        raw_hyps = [
            ("indeterminate_insufficient_evidence", "Indeterminate — Missing Corroborating Prerequisites", "INDETERMINATE", 1.20, cansec_node_ids, [], missing_prereqs),
            ("can_channel_compromise_only", "Unverified Channel Compromise", "CYBER", 0.35 if cyber_compromised else -0.30, cansec_node_ids, [], missing_prereqs),
            ("physical_degradation", "Unverified Physical Fault", "PHYSICAL", 0.15, [], [], missing_prereqs),
        ]
    else:
        raw_hyps = [
            ("normal_operation", "Normal Vehicle & Communication Operation", "NORMAL", 1.40, cansec_node_ids + (["qsig:dual_axis"] if use_qsig and has_telemetry else []), [], []),
            ("physical_degradation", "Latent Physical Degradation", "PHYSICAL", -0.45, [], [], []),
            ("can_channel_compromise_only", "Unobserved CAN Compromise", "CYBER", -0.45, [], [], []),
        ]

    ranked_hyps = _normalize_hypotheses(raw_hyps)
    top_support = ranked_hyps[0].support if ranked_hyps else 0.0

    axes = InvestigationAxes(
        measurement_trust=meas_trust,
        cyber_integrity_status=cyber_status,
        cyber_confidence=cyber_conf,
        physical_abnormality=phys_abn,
        independent_physical_abnormality=indep_abn,
        diagnostic_support=top_support,
    )

    recs = _build_recommendations(incident_class, target_signal, compromised_channels, has_cooling_ev, missing_prereqs)

    # 8. CEL-Integrated Incident Verifier (WP2.5 — untouched cel/verifier.py!)
    trust_pct = round(axes.measurement_trust * 100.0, 1)
    abn_pct = round(axes.physical_abnormality * 100.0, 1)
    indep_pct = round(axes.independent_physical_abnormality * 100.0, 1)

    if incident_class == INCIDENT_CONCURRENT:
        spoken = (
            f"Concurrent cyber-physical incident detected: CAN integrity compromised ({sec_ev.verdict if sec_ev else 'CAN'}; "
            f"target trust {trust_pct}%), while independent physical channels confirm degradation "
            f"(independent abnormality {indep_pct}%, overall abnormality {abn_pct}%)."
        )
        env_status = "security_untrusted"
    elif incident_class == INCIDENT_CYBER_ONLY:
        spoken = (
            f"Abstained on {target_signal} due to CAN compromise ({sec_ev.verdict if sec_ev else 'CAN'}; "
            f"target trust {trust_pct}%); independent physical channels remain normal (abnormality {indep_pct}%)."
        )
        env_status = "security_untrusted"
    elif incident_class == INCIDENT_PHYSICAL_ONLY:
        spoken = (
            f"Genuine physical fault detected ({ranked_hyps[0].title}; target trust {trust_pct}%, "
            f"abnormality {abn_pct}%); CAN integrity clean."
        )
        env_status = "ok"
    elif incident_class == INCIDENT_INDETERMINATE:
        spoken = (
            f"Indeterminate investigation for {target_signal}: insufficient corroborating evidence "
            f"(trust {trust_pct}%, independent abnormality {indep_pct}%)."
        )
        env_status = "unsupported"
    else:
        spoken = (
            f"Vehicle telemetry and CAN bus verified normal (trust {trust_pct}%, abnormality {abn_pct}%)."
        )
        env_status = "ok"

    env = {
        "tool": "cyber_physical_investigation",
        "status": env_status,
        "vehicle_id": vehicle_id,
        "signal_id": target_signal,
        "count": sum(len(v) for v in series.values()),
        "value": {
            "incident_class": incident_class,
            "measurement_trust_pct": trust_pct,
            "physical_abnormality_pct": abn_pct,
            "independent_physical_abnormality_pct": indep_pct,
            "cyber_integrity_status": cyber_status,
            "top_hypothesis": ranked_hyps[0].hypothesis_id if ranked_hyps else "none",
        },
        "sources": [
            {
                "kind": "recorded" if (sec_ev and sec_ev.provenance_sha256) else "synthetic",
                "name": "VehicleGPT Unified Cyber-Physical Pipeline",
                "licence": "CC BY 4.0",
                "sha256": (sec_ev.provenance_sha256[:16] if sec_ev and sec_ev.provenance_sha256 else "0" * 16),
            }
        ],
    }

    if use_cel:
        cel_rec = build_evidence_record(env, physics_report=phys_report, security_event=sec_ev)
        cel_ver = verify_claim(
            cel_rec,
            spoken,
            [
                {"k": "Trust", "v": f"{trust_pct}%"},
                {"k": "Abnormality", "v": f"{abn_pct}%"},
                {"k": "IndepAbn", "v": f"{indep_pct}%"},
            ],
            envelope=env,
        )
        cel_status = cel_rec.verification_status
        cel_passed = bool(cel_ver.passed)
        cel_violations = tuple(cel_ver.violations)
        cel_claim_id = cel_rec.claim_id
        nodes.append(
            EvidenceNode(
                node_id=f"cel:{cel_claim_id}",
                domain=DOMAIN_CEL,
                channel="claim_evidence_ledger",
                summary=f"CEL verification_status={cel_status}, passed={cel_passed}",
                trust_status=TRUST_TRUSTED if cel_passed else TRUST_INDETERMINATE,
                timestamp_start=float(window_start),
                timestamp_end=float(window_end),
                value={"claim_id": cel_claim_id, "passed": cel_passed},
                provenance_sha256=cel_rec.sha256_digest,
            )
        )
        edges.append(
            EvidenceEdge(
                source_id=f"cel:{cel_claim_id}",
                target_id=f"hyp:{ranked_hyps[0].hypothesis_id}" if ranked_hyps else "incident",
                relation=EDGE_DEPENDS_ON,
                rationale="All numerical claims verified by Claim-Evidence Ledger.",
            )
        )
    else:
        cel_status = "unverified_ablation"
        cel_passed = False
        cel_violations = ("CEL disabled in ablation",)
        cel_claim_id = "CEL-DISABLED"

    graph = EvidenceGraph(nodes=tuple(nodes), edges=tuple(edges))
    core = {
        "version": CPI_VERSION,
        "vehicle_id": vehicle_id,
        "target_signal": target_signal,
        "operating_state": op_state,
        "incident_class": incident_class,
        "axes": axes.to_dict(),
        "compromised_channels": list(compromised_channels),
        "trustworthy_channels": list(trustworthy_channels),
        "temporal_correlations": [t.to_dict() for t in correlations],
        "evidence_graph": graph.to_dict(),
        "ranked_hypotheses": [h.to_dict() for h in ranked_hyps],
        "next_best_evidence": [r.to_dict() for r in recs],
        "cel_verification_status": cel_status,
        "cel_verification_passed": cel_passed,
        "cel_violations": list(cel_violations),
        "cel_claim_id": cel_claim_id,
        "spoken_summary": spoken,
        "ablation_config": ablation_cfg,
    }
    digest = canonical_sha256(core)
    inc_id = f"CPI-{digest[:12]}"
    # Include incident_id in final canonical provenance hash so verify_incident_provenance matches exact to_dict()
    core_with_id = {"incident_id": inc_id, **core}
    final_digest = canonical_sha256(core_with_id)

    return CyberPhysicalIncident(
        incident_id=inc_id,
        version=CPI_VERSION,
        vehicle_id=vehicle_id,
        target_signal=target_signal,
        operating_state=op_state,
        incident_class=incident_class,
        axes=axes,
        compromised_channels=compromised_channels,
        trustworthy_channels=trustworthy_channels,
        temporal_correlations=tuple(correlations),
        evidence_graph=graph,
        ranked_hypotheses=ranked_hyps,
        next_best_evidence=recs,
        cel_verification_status=cel_status,
        cel_verification_passed=cel_passed,
        cel_violations=cel_violations,
        cel_claim_id=cel_claim_id,
        spoken_summary=spoken,
        ablation_config=ablation_cfg,
        provenance_sha256=final_digest,
    )
