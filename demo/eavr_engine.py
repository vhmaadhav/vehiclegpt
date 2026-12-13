"""Integrated Evidence-Adaptive Vehicle Reasoning (EAVR) runtime engine.

Combines all four Phase 2 innovations in pure Python stdlib (zero third-party deps):
  1. Dual-Axis Q-SIG (`qsig.dual_axis`): Measurement Trust T_i(q) vs Vehicle-State
     Abnormality A_i(q) + Operating-State conditioning + 4-quadrant classification.
  2. Progressive Evidence Retrieval (`per.retriever`): Stage 1 events -> Stage 2
     1-minute rollups -> conditional Stage 3 raw 1 Hz with raw-row reduction metrics.
  3. Multi-Hypothesis Diagnostic Ranking (`diag.hypotheses`) + Expected Information
     Gain Next-Best Evidence (`diag.next_evidence`).
  4. Claim-Evidence Ledger (`cel`): Deterministic numeric & claim verification.

Also provides 5 provenance-labeled Hidden-Fault Investigation scenes for interactive
offline inspection (explicitly distinguishing REAL OBSERVED TELEMETRY vs SEEDED REPLAY).
"""
from __future__ import annotations

import datetime as dt
import time
from typing import Any

from cel import build_evidence_record, verify_claim
from diag.hypotheses import DiagnosticReport, diagnose_deviation
from diag.next_evidence import NextBestEvidence, recommend_next_evidence
from per.retriever import PERResult, retrieve_progressive_evidence
from physics import PhysicsConsistencyReport, evaluate_physics_consistency
from qsig.dual_axis import (
    HIGH_TRUST_FAULT,
    HIGH_TRUST_NORMAL,
    LOW_TRUST_INVESTIGATE,
    LOW_TRUST_SENSOR_FAULT,
    DualAxisReport,
    assess_dual_axis,
)
from . import catalogue as cat
from .store import Reader

# Authentic 20-frame excerpt from Beihang 515-EV Nature Communications 2025
# (DOI: 10.1038/s41467-025-56832-8, CC BY 4.0) Fig.3(c) disassembly-verified ISC EV.
_BEIHANG_ISC_SERIES: dict[str, list[tuple[int, float]]] = {
    "pack_voltage_v": [
        (1700001200, 360.971), (1700001230, 360.971), (1700001260, 360.969), (1700001290, 360.969),
        (1700001320, 360.928), (1700001350, 360.923), (1700001380, 360.884), (1700001410, 360.887),
        (1700001440, 360.883), (1700001470, 360.881), (1700001500, 360.878), (1700001530, 360.877),
        (1700001560, 360.875), (1700001590, 360.875), (1700001620, 360.828), (1700001650, 360.821),
        (1700001680, 360.823), (1700001710, 360.820), (1700001740, 360.823), (1700001770, 360.824),
    ],
    "cell_voltage_spread_mv": [
        (1700001200, 1396.0), (1700001230, 1397.0), (1700001260, 1398.0), (1700001290, 1400.0),
        (1700001320, 1464.0), (1700001350, 1465.0), (1700001380, 1534.0), (1700001410, 1535.0),
        (1700001440, 1536.0), (1700001470, 1538.0), (1700001500, 1541.0), (1700001530, 1541.0),
        (1700001560, 1543.0), (1700001590, 1544.0), (1700001620, 1606.0), (1700001650, 1610.0),
        (1700001680, 1611.0), (1700001710, 1612.0), (1700001740, 1612.0), (1700001770, 1613.0),
    ],
    "battery_temp_c": [
        (1700001200, 33.0), (1700001230, 33.0), (1700001260, 33.0), (1700001290, 33.0),
        (1700001320, 34.0), (1700001350, 34.0), (1700001380, 35.0), (1700001410, 35.0),
        (1700001440, 35.0), (1700001470, 35.0), (1700001500, 35.0), (1700001530, 35.0),
        (1700001560, 35.0), (1700001590, 35.0), (1700001620, 34.0), (1700001650, 35.0),
        (1700001680, 35.0), (1700001710, 35.0), (1700001740, 35.0), (1700001770, 35.0),
    ],
    "soc_pct": [
        (1700001200, 24.72), (1700001230, 24.72), (1700001260, 24.72), (1700001290, 24.73),
        (1700001320, 24.73), (1700001350, 24.73), (1700001380, 24.74), (1700001410, 24.74),
        (1700001440, 24.75), (1700001470, 24.75), (1700001500, 24.75), (1700001530, 24.76),
        (1700001560, 24.76), (1700001590, 24.77), (1700001620, 24.77), (1700001650, 24.77),
        (1700001680, 24.78), (1700001710, 24.78), (1700001740, 24.79), (1700001770, 24.79),
    ],
    "pack_current_a": [
        (1700001200, 0.0), (1700001230, 0.0), (1700001260, 0.0), (1700001290, 0.0),
        (1700001320, 0.0), (1700001350, 0.0), (1700001380, 0.0), (1700001410, 0.0),
        (1700001440, 0.0), (1700001470, 0.0), (1700001500, 0.0), (1700001530, 0.0),
        (1700001560, 0.0), (1700001590, 0.0), (1700001620, 0.0), (1700001650, 0.0),
        (1700001680, 0.0), (1700001710, 0.0), (1700001740, 0.0), (1700001770, 0.0),
    ],
}

# Authentic TUM CUPRA Born (CUP1, Zenodo 17532823, CC BY 4.0) UDS telemetry excerpt
# with seeded +273.15 K unit corruption on battery_temp_c.
_TUM_CUP1_TS = [1673378400 + i * 10 for i in range(20)]
_TUM_KELVIN_SERIES: dict[str, list[tuple[int, float]]] = {
    "speed_kmh": list(zip(_TUM_CUP1_TS, [
        31.82, 7.12, 0.84, 11.31, 28.55, 11.56, 0.51, 0.0, 0.0, 9.99,
        33.54, 46.58, 43.25, 47.51, 43.83, 19.02, 22.98, 39.91, 29.82, 13.71,
    ])),
    "soc_pct": list(zip(_TUM_CUP1_TS, [
        48.0, 48.0, 48.0, 48.0, 48.0, 48.0, 48.0, 48.0, 48.0, 48.0,
        47.6, 47.6, 47.6, 47.6, 47.6, 47.6, 47.6, 47.6, 47.6, 47.6,
    ])),
    "pack_voltage_v": list(zip(_TUM_CUP1_TS, [
        397.14, 395.44, 395.06, 392.54, 393.86, 396.34, 395.05, 395.14, 395.19, 392.91,
        390.73, 393.49, 392.68, 391.78, 396.54, 396.96, 390.92, 393.36, 396.11, 395.49,
    ])),
    # Seeded Kelvin offset (+273.15) on actual 11.09 °C battery temp readings
    "battery_temp_c": [(t, round(11.09 + 273.15 + (i % 3) * 0.05, 2)) for i, t in enumerate(_TUM_CUP1_TS)],
}

# Seeded replay for Scene 3: Competing thermal diagnostic investigation with step-2 evidence reveal.
# Initially only battery_temp_c + speed_kmh + soc_pct are observed (ambiguous: cooling fault vs
# high electrical load vs ambient heat vs cell fault). Revealing EIG-recommended companion signals
# resolves the diagnosis to cooling_system_abnormality and collapses Shannon entropy!
_THERMAL_TS = [1760100000 + i * 60 for i in range(25)]
_THERMAL_BASE_SERIES: dict[str, list[tuple[int, float]]] = {
    "battery_temp_c": [(t, round(46.0 + i * 0.42, 2)) for i, t in enumerate(_THERMAL_TS)],
    "speed_kmh": [(t, round(62.0 + (i % 5) * 3.5, 1)) for i, t in enumerate(_THERMAL_TS)],
    "soc_pct": [(t, round(74.0 - i * 0.25, 2)) for i, t in enumerate(_THERMAL_TS)],
}
_THERMAL_REVEALABLE_SIGNALS: dict[str, list[tuple[int, float]]] = {
    "compressor_power_w": [(t, round(140.0 + (i % 4) * 15.0, 1)) for i, t in enumerate(_THERMAL_TS)],
    "ambient_temp_c": [(t, round(21.5 + (i % 3) * 0.2, 2)) for i, t in enumerate(_THERMAL_TS)],
    "cell_voltage_spread_mv": [(t, round(18.0 + (i % 3) * 2.0, 1)) for i, t in enumerate(_THERMAL_TS)],
    "pack_current_a": [(t, round(22.0 + (i % 4) * 2.5, 1)) for i, t in enumerate(_THERMAL_TS)],
    "pack_voltage_v": [(t, round(384.0 - i * 0.12, 2)) for i, t in enumerate(_THERMAL_TS)],
}

# Seeded replay for Scene 5: Sparse / open-set telemetry (only 2 samples, missing companions).
_SPARSE_TS = [1760200000, 1760200900]
_SPARSE_SERIES: dict[str, list[tuple[int, float]]] = {
    "battery_temp_c": [(1760200000, 44.2), (1760200900, 45.1)],
}

SCENES_CATALOG: list[dict[str, Any]] = [
    {
        "scene_id": "beihang_isc_real",
        "title": "1. Genuine Internal Short Circuit (Beihang Fig.3c)",
        "provenance_badge": "REAL OBSERVED TELEMETRY",
        "provenance_detail": "Beihang 515-EV Nature Communications 2025 (CC BY 4.0) — disassembly-verified ISC vehicle.",
        "question": "Is this extreme cell voltage spread a genuine battery fault or a telemetry glitch?",
        "target_signal": "cell_voltage_spread_mv",
        "supports_reveal": False,
    },
    {
        "scene_id": "tum_kelvin_corrupt",
        "title": "2. Kelvin Unit Corruption on Production EV (TUM CUP1)",
        "provenance_badge": "SEEDED CORRUPTION ON REAL TELEMETRY",
        "provenance_detail": "TUM CUPRA Born CUP1 UDS telemetry (Zenodo 17532823, CC BY 4.0) with +273.15 K offset seeded on battery_temp_c.",
        "question": "Battery temperature reads ~284 °C — is the pack overheating or is the sensor corrupted?",
        "target_signal": "battery_temp_c",
        "supports_reveal": False,
    },
    {
        "scene_id": "thermal_hvac_multihyp",
        "title": "3. Competing Thermal / HVAC Hypotheses + EIG Next-Best Evidence",
        "provenance_badge": "SEEDED REPLAY",
        "provenance_detail": "Controlled multi-hypothesis EV thermal investigation with interactive step-2 companion-signal reveal.",
        "question": "Battery temperature rose from 46 °C to 56 °C while cruising — rank competing causes and choose next-best evidence.",
        "target_signal": "battery_temp_c",
        "supports_reveal": True,
        "revealable_signals": sorted(_THERMAL_REVEALABLE_SIGNALS.keys()),
    },
    {
        "scene_id": "ev_diag_per_sqlite",
        "title": "4. Live SQLite Progressive Evidence Retrieval (ev_diag Cold-Snap)",
        "provenance_badge": "LOCAL SQLITE TELEMETRY",
        "provenance_detail": "VehicleGPT local SQLite ev_diag store (2026-10-12 to 2026-10-20) evaluated via Stage 1->2->3 PER.",
        "question": "Investigate battery temperature & efficiency shift with minimal raw-row retrieval.",
        "target_signal": "battery_temp_c",
        "supports_reveal": False,
    },
    {
        "scene_id": "sparse_open_set",
        "title": "5. Sparse / Unknown Telemetry (Calibrated Abstention)",
        "provenance_badge": "SEEDED REPLAY",
        "provenance_detail": "Controlled sparse-telemetry testbed (2 samples, missing companion sensors) verifying calibrated abstention.",
        "question": "Only two battery temperature points exist in a 15-minute window — diagnose the root cause.",
        "target_signal": "battery_temp_c",
        "supports_reveal": False,
    },
]


def list_scenes() -> list[dict[str, Any]]:
    """Return metadata for the 5 curated EAVR Hidden-Fault Investigation scenes."""
    return [dict(s) for s in SCENES_CATALOG]


def _serialize_per(per_res: PERResult) -> dict[str, Any]:
    cost = per_res.cost
    stages = list(cost.stages_executed)
    highest_tier = f"stage_{stages[-1]}" if stages else "stage_1"
    # Estimate raw baseline rows for avoidance accounting (1 Hz over window or rollup*60)
    raw_baseline = max(cost.raw_rows, cost.rollup_rows * 60, 1)
    avoided_pct = max(0.0, 100.0 * (1.0 - (cost.raw_rows / float(raw_baseline)))) if not cost.escalated_to_raw else 0.0
    return {
        "mode": per_res.mode,
        "highest_tier": highest_tier,
        "stages_run": stages,
        "event_rows": cost.event_rows,
        "rollup_rows": cost.rollup_rows,
        "total_rows_read": cost.total_rows,
        "raw_rows_read": cost.raw_rows,
        "escalated_to_raw": bool(cost.escalated_to_raw),
        "escalation_reason": cost.escalation_reason,
        "raw_rows_avoided_pct": round(avoided_pct, 1),
        "events_found": per_res.events_found,
        "sample_count": per_res.sample_count,
        "latency_ms": round(float(cost.retrieval_ms), 2),
        "evidence_digest": per_res.evidence_digest,
    }


def _serialize_dual_axis(da: DualAxisReport) -> dict[str, Any]:
    op = da.operating_state
    op_state = op.state if hasattr(op, "state") else str(op)
    op_conf = round(float(op.confidence), 3) if hasattr(op, "confidence") else 1.0
    return {
        "operating_state": op_state,
        "operating_state_confidence": op_conf,
        "measurement_trust": round(float(da.measurement_trust), 4),
        "vehicle_abnormality": round(float(da.vehicle_abnormality), 4),
        "quad_state": da.quad_state,
        "should_abstain": bool(da.should_abstain),
        "should_escalate_per": bool(da.should_escalate_per),
        "next_best_evidence": list(da.next_best_evidence),
        "supporting_evidence": list(da.supporting_evidence[:4]),
        "contradictory_evidence": list(da.contradictory_evidence[:4]),
    }


def _serialize_diag(rep: DiagnosticReport) -> dict[str, Any]:
    return {
        "top_hypothesis": rep.top_hypothesis,
        "top_confidence": round(float(rep.top_confidence), 4),
        "margin_top2": round(float(rep.margin_top2), 4),
        "ambiguous": bool(rep.ambiguous),
        "ranked_hypotheses": [
            {
                "hypothesis_id": h.hypothesis_id,
                "title": h.title,
                "confidence": round(float(h.confidence), 4),
                "supporting": list(h.supporting_evidence[:3]),
                "contradicting": list(h.contradictory_evidence[:3]),
            }
            for h in rep.ranked_hypotheses[:5]
        ],
    }


def _serialize_nbe(nbe: NextBestEvidence) -> dict[str, Any]:
    return {
        "needed": bool(nbe.needed),
        "current_entropy_bits": round(float(nbe.current_entropy_bits), 4),
        "recommended_signal": nbe.recommended_signal,
        "expected_info_gain_bits": round(float(nbe.expected_info_gain_bits), 4),
        "distinguishes_hypotheses": list(nbe.distinguishes_hypotheses),
        "rationale": nbe.rationale,
    }


def assess_pipeline_eavr(
    reader: Reader,
    vehicle: str,
    family: str,
    target_signal: str,
    start_ts: int,
    end_ts: int,
) -> tuple[dict[str, Any], DualAxisReport]:
    """Run PER + Dual-Axis Q-SIG + conditional Multi-Hypothesis & EIG NBE for Pipeline.ask."""
    per_res = retrieve_progressive_evidence(
        reader, vehicle, family, target_signal, start_ts, end_ts, mode="per_qsig_cel",
    )
    da = per_res.dual_axis
    out: dict[str, Any] = {
        "dual_axis": _serialize_dual_axis(da),
        "per": _serialize_per(per_res),
    }
    if da.quad_state == HIGH_TRUST_FAULT or family in ("explain_change", "list_anomalies", "pre_event_replay"):
        # Load the window series from reader for physics consistency + multi-hypothesis attribution
        from qsig import extract_query_subgraph, load_window_series

        sub = extract_query_subgraph(family, [target_signal], available_signals=cat.SIGNAL_IDS)
        series = load_window_series(reader, vehicle, sub.all_signals, start_ts, end_ts)
        phys_rep = evaluate_physics_consistency(series, operating_state=da.operating_state)
        diag_rep = diagnose_deviation(
            target_signal, series, start_ts, end_ts, query_tool=family, physics_report=phys_rep,
        )
        unqueried = [s for s in cat.SIGNAL_IDS if s not in series or not series.get(s)]
        nbe = recommend_next_evidence(diag_rep, available_unqueried=unqueried, physics_report=phys_rep)
        out["physics"] = phys_rep.to_dict()
        out["diagnosis"] = _serialize_diag(diag_rep)
        out["next_best_evidence"] = _serialize_nbe(nbe)
    return out, da


def _build_scene_spoken_and_cel(
    scene_meta: dict[str, Any],
    da: DualAxisReport,
    diag_rep: DiagnosticReport | None,
    nbe: NextBestEvidence | None,
    *,
    sample_count: int = 0,
    per_summary: dict[str, Any] | None = None,
    physics_report: PhysicsConsistencyReport | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build deterministic spoken summary + verify every claim via CEL."""
    trust_pct = round(da.measurement_trust * 100.0, 1)
    abn_pct = round(da.vehicle_abnormality * 100.0, 1)
    if da.quad_state == LOW_TRUST_SENSOR_FAULT:
        spoken = (
            f"Abstained from vehicle fault diagnosis: measurement trust is {trust_pct}% "
            f"({da.quad_state}), indicating likely sensor or unit corruption rather than a genuine vehicle fault."
        )
        status = "signal_unreliable"
    elif da.quad_state == LOW_TRUST_INVESTIGATE:
        rec_sig = (nbe.recommended_signal if nbe and nbe.recommended_signal else
                   (da.next_best_evidence[0] if da.next_best_evidence else "companion telemetry"))
        spoken = (
            f"Abstained due to insufficient evidence: measurement trust is {trust_pct}% "
            f"({da.quad_state}). Collect {rec_sig} before diagnosing."
        )
        status = "insufficient_evidence"
    elif da.quad_state == HIGH_TRUST_FAULT and diag_rep is not None:
        top_h = diag_rep.ranked_hypotheses[0] if diag_rep.ranked_hypotheses else None
        top_pct = round(diag_rep.top_confidence * 100.0, 1)
        label = top_h.title if top_h else diag_rep.top_hypothesis
        spoken = (
            f"Genuine vehicle fault indicated ({da.quad_state}; measurement trust {trust_pct}%, "
            f"abnormality {abn_pct}%). Top hypothesis: {label} ({top_pct}% confidence)."
        )
        if nbe and nbe.needed and nbe.recommended_signal:
            spoken += f" Recommended next evidence: {nbe.recommended_signal} (entropy {round(nbe.current_entropy_bits, 2)} bits)."
        status = "ok"
    else:
        spoken = (
            f"Telemetry verified normal ({da.quad_state}; measurement trust {trust_pct}%, "
            f"abnormality {abn_pct}%)."
        )
        status = "ok"

    env = {
        "tool": "eavr_diagnose",
        "status": status,
        "vehicle_id": scene_meta["scene_id"],
        "signal_id": scene_meta["target_signal"],
        "count": sample_count,
        "args": {"scene_id": scene_meta["scene_id"], "signal": scene_meta["target_signal"]},
        "value": {
            "measurement_trust_pct": trust_pct,
            "vehicle_abnormality_pct": abn_pct,
            "top_confidence_pct": round(diag_rep.top_confidence * 100.0, 1) if diag_rep else 0.0,
            "entropy_bits": round(nbe.current_entropy_bits, 2) if nbe else 0.0,
            "raw_rows_avoided_pct": per_summary["raw_rows_avoided_pct"] if per_summary else 0.0,
        },
        "sources": [{
            "kind": "recorded" if "REAL" in scene_meta["provenance_badge"] else "synthetic",
            "name": scene_meta["provenance_detail"],
            "licence": "CC BY 4.0 / Local Demo",
            "sha256": "eavr000000000000",
        }],
    }
    rec = build_evidence_record(env, physics_report=physics_report)
    card_rows = [
        {"k": "Quadrant", "v": da.quad_state},
        {"k": "Trust", "v": f"{trust_pct}%"},
        {"k": "Abnormality", "v": f"{abn_pct}%"},
    ]
    ver = verify_claim(rec, spoken, card_rows, envelope=env)
    return spoken, {"record": rec.to_dict(), "verification": ver.to_dict()}


def run_scene(
    scene_id: str,
    db_path: str,
    *,
    reveal_signals: list[str] | None = None,
) -> dict[str, Any]:
    """Execute one of the 5 curated EAVR Hidden-Fault Investigation scenes."""
    t0 = time.perf_counter()
    meta = next((s for s in SCENES_CATALOG if s["scene_id"] == scene_id), None)
    if meta is None:
        raise ValueError(f"unknown EAVR scene: {scene_id!r}")

    reveal_set = [s for s in (reveal_signals or []) if isinstance(s, str)]
    per_summary: dict[str, Any] | None = None

    if scene_id == "beihang_isc_real":
        series = dict(_BEIHANG_ISC_SERIES)
        w0, w1 = 1700001200, 1700001770
        target = "cell_voltage_spread_mv"
        phys_rep = evaluate_physics_consistency(series)
        diag_rep = diagnose_deviation(target, series, w0, w1, query_tool="explain_change", physics_report=phys_rep)
        da = diag_rep.dual_axis
        nbe = recommend_next_evidence(diag_rep, available_unqueried=["speed_kmh", "ambient_temp_c"], physics_report=phys_rep)
    elif scene_id == "tum_kelvin_corrupt":
        series = dict(_TUM_KELVIN_SERIES)
        w0, w1 = _TUM_CUP1_TS[0], _TUM_CUP1_TS[-1]
        target = "battery_temp_c"
        phys_rep = evaluate_physics_consistency(series)
        diag_rep = diagnose_deviation(target, series, w0, w1, query_tool="signal_daily_mean", physics_report=phys_rep)
        da = diag_rep.dual_axis
        nbe = recommend_next_evidence(diag_rep, available_unqueried=["ambient_temp_c", "compressor_power_w"], physics_report=phys_rep)
    elif scene_id == "thermal_hvac_multihyp":
        series = dict(_THERMAL_BASE_SERIES)
        revealed_applied = []
        for sig in reveal_set:
            if sig in _THERMAL_REVEALABLE_SIGNALS:
                series[sig] = _THERMAL_REVEALABLE_SIGNALS[sig]
                revealed_applied.append(sig)
        w0, w1 = _THERMAL_TS[0], _THERMAL_TS[-1]
        target = "battery_temp_c"
        phys_rep = evaluate_physics_consistency(series)
        diag_rep = diagnose_deviation(target, series, w0, w1, query_tool="explain_change", physics_report=phys_rep)
        da = diag_rep.dual_axis
        remaining = [s for s in _THERMAL_REVEALABLE_SIGNALS if s not in series]
        nbe = recommend_next_evidence(diag_rep, available_unqueried=remaining, physics_report=phys_rep)
    elif scene_id == "ev_diag_per_sqlite":
        w0 = int(dt.datetime(2026, 10, 12, tzinfo=dt.timezone.utc).timestamp())
        w1 = int(dt.datetime(2026, 10, 20, tzinfo=dt.timezone.utc).timestamp())
        target = "battery_temp_c"
        reader = Reader(db_path, max_rows=200_000, max_ms=5000)
        try:
            per_res = retrieve_progressive_evidence(
                reader, "ev_diag", "explain_change", target, w0, w1, mode="per_qsig_cel",
            )
            per_summary = _serialize_per(per_res)
            from qsig import extract_query_subgraph, load_window_series

            sub = extract_query_subgraph("explain_change", [target], available_signals=cat.SIGNAL_IDS)
            series = load_window_series(reader, "ev_diag", sub.all_signals, w0, w1)
            phys_rep = evaluate_physics_consistency(series, operating_state=per_res.dual_axis.operating_state)
            diag_rep = diagnose_deviation(target, series, w0, w1, query_tool="explain_change", physics_report=phys_rep)
            da = diag_rep.dual_axis
            unqueried = [s for s in cat.SIGNAL_IDS if s not in series or not series.get(s)]
            nbe = recommend_next_evidence(diag_rep, available_unqueried=unqueried, physics_report=phys_rep)
        finally:
            reader.close()
    elif scene_id == "sparse_open_set":
        series = dict(_SPARSE_SERIES)
        w0, w1 = _SPARSE_TS[0], _SPARSE_TS[-1]
        target = "battery_temp_c"
        phys_rep = evaluate_physics_consistency(series)
        diag_rep = diagnose_deviation(target, series, w0, w1, query_tool="explain_change", physics_report=phys_rep)
        da = diag_rep.dual_axis
        nbe = recommend_next_evidence(
            diag_rep, available_unqueried=["soc_pct", "compressor_power_w", "ambient_temp_c", "speed_kmh"],
            physics_report=phys_rep,
        )
    else:
        raise ValueError(f"unsupported scene_id: {scene_id}")

    total_samples = sum(len(v) for v in series.values())
    spoken, cel_bundle = _build_scene_spoken_and_cel(
        meta, da, diag_rep, nbe, sample_count=total_samples, per_summary=per_summary, physics_report=phys_rep,
    )
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    out = {
        "scene": dict(meta),
        "observed_signals": sorted(series.keys()),
        "revealed_signals": [s for s in reveal_set if s in series],
        "spoken": spoken,
        "dual_axis": _serialize_dual_axis(da),
        "physics": phys_rep.to_dict(),
        "diagnosis": _serialize_diag(diag_rep),
        "next_best_evidence": _serialize_nbe(nbe),
        "cel": cel_bundle["record"],
        "cel_verification": cel_bundle["verification"],
        "wall_ms": wall_ms,
    }
    if per_summary is not None:
        out["per"] = per_summary
    return out


def diagnose_sqlite_window(
    db_path: str,
    vehicle: str,
    signal: str,
    start_day: str,
    end_day: str,
) -> dict[str, Any]:
    """Run live EAVR (PER + Dual-Axis Q-SIG + Multi-Hypothesis + EIG + CEL) on a SQLite vehicle window."""
    if vehicle not in cat.VEHICLES:
        raise ValueError(f"unknown vehicle: {vehicle!r}")
    if signal not in cat.SIGNAL_BY_ID:
        raise ValueError(f"unknown signal: {signal!r}")
    t0 = time.perf_counter()
    s_ts = int(dt.datetime.strptime(start_day, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp())
    e_ts = int((dt.datetime.strptime(end_day, "%Y-%m-%d") + dt.timedelta(days=1)).replace(tzinfo=dt.timezone.utc).timestamp())
    if e_ts <= s_ts:
        raise ValueError("end_day must be on or after start_day")

    reader = Reader(db_path, max_rows=200_000, max_ms=5000)
    try:
        per_res = retrieve_progressive_evidence(
            reader, vehicle, "explain_change", signal, s_ts, e_ts, mode="per_qsig_cel",
        )
        per_summary = _serialize_per(per_res)
        from qsig import extract_query_subgraph, load_window_series

        sub = extract_query_subgraph("explain_change", [signal], available_signals=cat.SIGNAL_IDS)
        series = load_window_series(reader, vehicle, sub.all_signals, s_ts, e_ts)
        phys_rep = evaluate_physics_consistency(series, operating_state=per_res.dual_axis.operating_state)
        diag_rep = diagnose_deviation(signal, series, s_ts, e_ts, query_tool="explain_change", physics_report=phys_rep)
        da = diag_rep.dual_axis
        unqueried = [s for s in cat.SIGNAL_IDS if s not in series or not series.get(s)]
        nbe = recommend_next_evidence(diag_rep, available_unqueried=unqueried, physics_report=phys_rep)
    finally:
        reader.close()

    meta = {
        "scene_id": f"live_{vehicle}_{signal}",
        "title": f"Live SQLite EAVR ({vehicle} / {signal})",
        "provenance_badge": "LOCAL SQLITE TELEMETRY",
        "provenance_detail": f"VehicleGPT SQLite {vehicle} ({start_day} to {end_day})",
        "target_signal": signal,
    }
    total_samples = sum(len(v) for v in series.values())
    spoken, cel_bundle = _build_scene_spoken_and_cel(
        meta, da, diag_rep, nbe, sample_count=total_samples, per_summary=per_summary, physics_report=phys_rep,
    )
    return {
        "scene": meta,
        "observed_signals": sorted(k for k, v in series.items() if v),
        "spoken": spoken,
        "dual_axis": _serialize_dual_axis(da),
        "physics": phys_rep.to_dict(),
        "per": per_summary,
        "diagnosis": _serialize_diag(diag_rep),
        "next_best_evidence": _serialize_nbe(nbe),
        "cel": cel_bundle["record"],
        "cel_verification": cel_bundle["verification"],
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _evaluate_cyber_physical_branch(
    meta: dict[str, Any],
    series: dict[str, list[tuple[int, float]]],
    w0: int,
    w1: int,
    target: str,
    security_event: Any | None,
) -> dict[str, Any]:
    phys_rep = evaluate_physics_consistency(series)
    diag_rep = diagnose_deviation(
        target, series, w0, w1, query_tool="explain_change",
        physics_report=phys_rep, security_event=security_event,
    )
    da = diag_rep.dual_axis
    nbe = recommend_next_evidence(diag_rep, available_unqueried=["cell_voltage_spread_mv"], physics_report=phys_rep)

    trust_pct = round(da.measurement_trust * 100.0, 1)
    abn_pct = round(da.vehicle_abnormality * 100.0, 1)
    temp_v = round(series["battery_temp_c"][-1][1], 1)
    volt_v = round(series["pack_voltage_v"][-1][1], 1)
    spd_v = round(series["speed_kmh"][-1][1], 1)

    if security_event is not None and security_event.blocks_telemetry_trust:
        spoken = (
            f"Abstained from certifying physically coherent telemetry ({temp_v} °C, {volt_v} V, {spd_v} km/h): "
            f"CAN monitor raised {security_event.verdict} with {security_event.freshness_status} "
            f"[{security_event.epistemic_level}], reducing measurement trust to {trust_pct}% ({da.quad_state})."
        )
        status = "security_untrusted"
    else:
        spoken = (
            f"Telemetry certified normal ({temp_v} °C, {volt_v} V, {spd_v} km/h; {da.quad_state}; "
            f"measurement trust {trust_pct}%, abnormality {abn_pct}%)."
        )
        status = "ok"

    env = {
        "tool": "eavr_cyber_physical_diagnose",
        "status": status,
        "vehicle_id": meta["scene_id"],
        "signal_id": target,
        "count": sum(len(v) for v in series.values()),
        "args": {"scene_id": meta["scene_id"], "signal": target, "with_cansec": security_event is not None},
        "value": {
            "battery_temp_c": temp_v,
            "pack_voltage_v": volt_v,
            "speed_kmh": spd_v,
            "measurement_trust_pct": trust_pct,
            "vehicle_abnormality_pct": abn_pct,
            "can_verdict": security_event.verdict if security_event is not None else "NONE",
            "can_freshness_status": security_event.freshness_status if security_event is not None else "NOT_CHECKED",
        },
        "sources": [{
            "kind": "synthetic",
            "name": meta["provenance_detail"],
            "licence": "CC BY 4.0 / Local Demo",
            "sha256": security_event.provenance_sha256[:16] if security_event is not None else "eavr000000000000",
        }],
    }
    rec = build_evidence_record(env, physics_report=phys_rep, security_event=security_event)
    card_rows = [
        {"k": "Quadrant", "v": da.quad_state},
        {"k": "Trust", "v": f"{trust_pct}%"},
        {"k": "Abnormality", "v": f"{abn_pct}%"},
    ]
    ver = verify_claim(rec, spoken, card_rows, envelope=env)
    return {
        "spoken": spoken,
        "dual_axis": _serialize_dual_axis(da),
        "physics": phys_rep.to_dict(),
        "diagnosis": _serialize_diag(diag_rep),
        "next_best_evidence": _serialize_nbe(nbe),
        "security_event": security_event.to_dict() if security_event is not None else None,
        "cel": rec.to_dict(),
        "cel_verification": ver.to_dict(),
    }


def run_cyber_physical_replay_showcase(*, signed_crypto: bool = False) -> dict[str, Any]:
    """Milestone 6 Showcase: physically coherent telemetry under synchronized CAN replay.

    Demonstrates explicitly why physics-only EAVR (M5 rt-05a) certifies coherent
    replayed values as HIGH_TRUST_NORMAL, whereas M6 EAVR + CANsec refuses to
    certify the telemetry and records full freshness/security evidence in CEL.
    """
    from cansec import (
        BUS_B_CAN,
        BUS_C_CAN,
        BUS_P_CAN,
        CANFrame,
        MultiBusCANMonitor,
        fit_bus_profile,
        sign_frame_mac,
    )

    t0_wall = time.perf_counter()
    ts_list = [1760300000 + i * 10 for i in range(12)]
    series: dict[str, list[tuple[int, float]]] = {
        "battery_temp_c": [(t, 32.4) for t in ts_list],
        "pack_voltage_v": [(t, 398.2) for t in ts_list],
        "speed_kmh": [(t, 64.0) for t in ts_list],
        "pack_current_a": [(t, 28.0) for t in ts_list],
        "pack_power_kw": [(t, round(398.2 * 28.0 / 1000.0, 3)) for t in ts_list],
        "soc_pct": [(t, round(71.0 - i * 0.05, 2)) for i, t in enumerate(ts_list)],
    }

    secret_key = b"vehiclegpt-m6-showcase-secoc-key"
    # Build benign calibration traffic on C-CAN (0x220 periodic 10ms) and P-CAN (0x310 periodic 20ms)
    train_c = [
        CANFrame(
            timestamp=i * 0.01,
            bus=BUS_C_CAN,
            can_id=0x220,
            dlc=8,
            data=bytes([i & 0x0F, (0x40 + (i % 5)), 0x10, 0x20, 0x30, 0x40, 0x50, 0x60]),
        )
        for i in range(80)
    ]
    train_p = [
        CANFrame(
            timestamp=i * 0.02,
            bus=BUS_P_CAN,
            can_id=0x310,
            dlc=8,
            data=bytes([(i * 2) & 0xFF, 0x9F, 0x12, 0x20, 0x32, 0x40, 0x00, 0x01]),
        )
        for i in range(60)
    ]
    profiles = {
        BUS_C_CAN: fit_bus_profile(BUS_C_CAN, train_c),
        BUS_P_CAN: fit_bus_profile(BUS_P_CAN, train_p),
        BUS_B_CAN: fit_bus_profile(BUS_B_CAN, []),
    }

    # Build attack window: coherent payloads replayed verbatim with beat collision + counter reset
    replayed_seq = [
        bytes([k & 0x0F, 0x41 + (k % 5), 0x10, 0x20, 0x30, 0x40, 0x50, 0x60])
        for k in range(8)
    ]
    window_frames: list[CANFrame] = []
    for i in range(8):
        ctr = i + 1
        d = replayed_seq[i]
        window_frames.append(
            CANFrame(
                timestamp=100.0 + i * 0.01,
                bus=BUS_C_CAN,
                can_id=0x220,
                dlc=8,
                data=d,
                mac_hex=sign_frame_mac(secret_key, BUS_C_CAN, 0x220, 8, d, ctr) if signed_crypto else None,
                freshness_counter=ctr if signed_crypto else None,
            )
        )
    # Inject verbatim replayed sequence shortly after with counter rollback (1..6) & short dt collision
    for j in range(6):
        ctr = j + 1  # rolled back counter!
        d = replayed_seq[j]
        window_frames.append(
            CANFrame(
                timestamp=100.082 + j * 0.002,
                bus=BUS_C_CAN,
                can_id=0x220,
                dlc=8,
                data=d,
                mac_hex=sign_frame_mac(secret_key, BUS_C_CAN, 0x220, 8, d, ctr) if signed_crypto else None,
                freshness_counter=ctr if signed_crypto else None,
            )
        )

    monitor = MultiBusCANMonitor(profiles, secret_key=secret_key if signed_crypto else None)
    sec_event = monitor.evaluate_window(window_frames)

    meta = {
        "scene_id": "m6_cyber_physical_replay_showcase",
        "title": "Coherent Telemetry Under Synchronized CAN Replay (M6 Cyber-Physical Showcase)",
        "provenance_badge": "SEEDED CYBER-PHYSICAL REPLAY SHOWCASE",
        "provenance_detail": "Controlled physically coherent EV telemetry [32.4 C, 398.2 V, 64 km/h] paired with CAN replay burst.",
        "target_signal": "battery_temp_c",
    }
    without_cansec = _evaluate_cyber_physical_branch(meta, series, ts_list[0], ts_list[-1], "battery_temp_c", None)
    with_cansec = _evaluate_cyber_physical_branch(meta, series, ts_list[0], ts_list[-1], "battery_temp_c", sec_event)
    return {
        "scene": meta,
        "signed_crypto": signed_crypto,
        "without_cansec": without_cansec,
        "with_cansec": with_cansec,
        "wall_ms": round((time.perf_counter() - t0_wall) * 1000.0, 2),
    }
