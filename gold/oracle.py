"""Deterministic Ground-Truth Oracle for the Automated Gold Benchmark Factory.

NEVER invokes an LLM to produce expected answers or labels. Every oracle record is
computed deterministically from:
  - VehicleGPT SQLite telemetry store (`demo/data/vehicle_demo.sqlite`)
  - Real external datasets (TUM 7-EV UDS, Beihang held-out real faults & held-out GIS
    normal VINs `gis_normal_5..9` ONLY, KU Leuven real 1 Hz BEV, Renumics 5-EV fleet)
  - Deterministic EAVR engines (`tools.run`, `assess_dual_axis`, `retrieve_progressive_evidence`,
    `diagnose_deviation`, `recommend_next_evidence`)

Pure Python stdlib (zero external dependencies).
"""
from __future__ import annotations

import os

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

GOLD_DIR = Path(__file__).resolve().parent
REPO_ROOT = GOLD_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo import pipeline, store  # noqa: E402
from demo.store import Reader  # noqa: E402
from diag import diagnose_deviation, recommend_next_evidence  # noqa: E402
from per import retrieve_progressive_evidence  # noqa: E402
from qsig import assess_dual_axis  # noqa: E402

DEFAULT_DATASETS_DIR = Path(os.environ.get("VEHICLEGPT_DATASETS_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "datasets")))

# Calibration VINs strictly excluded from benchmark generation to prevent VIN leakage!
FORBIDDEN_CALIBRATION_VINS = frozenset({
    "gis_normal_0",
    "gis_normal_1",
    "gis_normal_2",
    "gis_normal_3",
    "gis_normal_4",
})


def compute_oracle_digest(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def load_external_telemetry_pool(datasets_dir: Path = DEFAULT_DATASETS_DIR) -> dict[str, dict]:
    """Load pre-extracted held-out telemetry slices (enforcing VIN-level calibration exclusion)."""
    pool: dict[str, dict] = {}

    # 1. Beihang (4 disassembly-verified fault EVs + ONLY held-out normal VINs gis_normal_5..9)
    bh_path = datasets_dir / "beihang" / "beihang_real_faults_v1.json"
    if bh_path.exists():
        bh = json.loads(bh_path.read_text(encoding="utf-8"))
        for vid, v in bh["vehicles"].items():
            if vid in FORBIDDEN_CALIBRATION_VINS:
                continue  # Strict VIN-level split enforcement!
            pool[f"beihang:{vid}"] = {
                "source_dataset": "Beihang 515-EV (Nature Comm 2025, CC BY 4.0)",
                "vehicle_id": vid,
                "session_id": f"frames_{v['window_frames'][0]}_{v['window_frames'][1]}",
                "label": v["label"],
                "fault_code": v["fault_code"],
                "series": {s: [(int(t), float(x)) for t, x in pts] for s, pts in v["series"].items()},
            }

    # 2. TUM 7-EV real production UDS (2x VW ID.3 + 5x CUPRA Born)
    tum_path = datasets_dir / "tum_uds" / "tum_7ev_slices.json"
    if tum_path.exists():
        tum = json.loads(tum_path.read_text(encoding="utf-8"))
        for k, v in sorted(tum.items()):
            pool[f"tum:{v['vehicle_id']}"] = {
                "source_dataset": "TUM EV UDS (zenodo:17532823, CC BY 4.0)",
                "vehicle_id": v["vehicle_id"],
                "vehicle_model": v["vehicle_model"],
                "session_id": f"win_{v['window_start']}_{v['window_end']}",
                "window_start": int(v["window_start"]),
                "window_end": int(v["window_end"]),
                "series": {s: [(int(t), float(x)) for t, x in pts] for s, pts in v["series"].items() if pts},
            }

    # 3. Renumics 10-session 5-EV fleet telemetry
    ren_path = datasets_dir / "renumics" / "ev_multi_vehicle_slices.json"
    if ren_path.exists():
        ren = json.loads(ren_path.read_text(encoding="utf-8"))
        for sname, v in sorted(ren.items()):
            pool[f"renumics:{sname}"] = {
                "source_dataset": "Renumics Fleet Telemetry (CC-BY-SA-4.0)",
                "vehicle_id": v["vehicle_model"],
                "session_id": sname,
                "series": {s: [(int(t), float(x)) for t, x in pts] for s, pts in v["series"].items() if pts},
            }

    return pool


def oracle_nl_sqlite(
    pipe: pipeline.Pipeline,
    question: str,
    vehicle: str,
    reference_time: str = "",
) -> dict:
    """Deterministic SQLite oracle for natural-language & abstention vehicle queries (llm=None)."""
    ref_dt = None
    if reference_time:
        ref_dt = dt.datetime.fromisoformat(reference_time.replace("Z", "+00:00"))
    out = pipe.ask(question, vehicle=vehicle, reference_time=ref_dt)
    env = out["envelope"]
    return {
        "expected_intent": out["family"],
        "expected_tool_args": out.get("args", {}),
        "expected_status": out["status"],
        "expected_answer_or_abstention": "abstain" if out["status"] in (
            "unsupported", "ambiguous", "outside_retention", "signal_unavailable", "signal_unreliable"
        ) else "answer",
        "expected_spoken_reference": out["spoken"],
        "oracle_value": env.get("value"),
        "expected_supporting_evidence": [f"sqlite:{vehicle}:{out['family']}:{out['status']}"],
        "expected_contradictory_evidence": [],
        "telemetry_window": env.get("requested") or {},
    }


def oracle_dual_axis_case(
    target_signals: list[str],
    series: dict[str, list[tuple[int, float]]],
    window_start: int,
    window_end: int,
    *,
    query_tool: str = "signal_daily_mean",
) -> dict:
    """Deterministic Dual-Axis Q-SIG oracle."""
    da = assess_dual_axis(query_tool, target_signals, series, window_start, window_end)
    return {
        "expected_intent": "dual_axis_assessment",
        "expected_tool_args": {"target_signals": target_signals, "start_ts": window_start, "end_ts": window_end},
        "expected_quad_state": da.quad_state,
        "expected_measurement_trust": da.measurement_trust,
        "expected_vehicle_abnormality": da.vehicle_abnormality,
        "expected_operating_state": da.operating_state.state,
        "expected_answer_or_abstention": "abstain" if da.should_abstain else "answer",
        "expected_supporting_evidence": list(da.supporting_evidence),
        "expected_contradictory_evidence": list(da.contradictory_evidence),
        "expected_next_best_evidence": list(da.next_best_evidence),
        "telemetry_window": {"start_ts": window_start, "end_ts": window_end},
    }


def oracle_multi_hypothesis_case(
    target_signal: str,
    series: dict[str, list[tuple[int, float]]],
    window_start: int,
    window_end: int,
    *,
    available_unqueried: list[str] | None = None,
) -> dict:
    """Deterministic Multi-Hypothesis Diagnostic + Next-Best Evidence oracle."""
    rep = diagnose_deviation(target_signal, series, window_start, window_end, use_contradictory=True)
    nbe = recommend_next_evidence(rep, available_unqueried=available_unqueried)
    top = rep.ranked_hypotheses[0]
    all_contra = []
    for h in rep.ranked_hypotheses[1:4]:
        all_contra.extend(h.contradictory_evidence[:2])
    return {
        "expected_intent": "multi_hypothesis_diagnosis",
        "expected_tool_args": {"target_signal": target_signal, "start_ts": window_start, "end_ts": window_end},
        "expected_quad_state": rep.dual_axis.quad_state,
        "expected_top_hypothesis": rep.top_hypothesis,
        "expected_top3_hypotheses": [h.hypothesis_id for h in rep.ranked_hypotheses[:3]],
        "expected_top_confidence": rep.top_confidence,
        "expected_ambiguous": rep.ambiguous,
        "expected_supporting_evidence": list(top.supporting_evidence),
        "expected_contradictory_evidence": list(dict.fromkeys(all_contra)),
        "expected_temporal_evidence": top.temporal_evidence,
        "expected_next_best_evidence": nbe.recommended_signal,
        "expected_eig_bits": round(nbe.expected_info_gain_bits, 4),
        "expected_answer_or_abstention": "abstain" if rep.top_hypothesis in ("sensor_corruption", "unknown_unexplained") else "answer",
        "telemetry_window": {"start_ts": window_start, "end_ts": window_end},
    }


def oracle_per_case(
    reader: Reader,
    vehicle: str,
    query_tool: str,
    target_signal: str,
    window_start: int,
    window_end: int,
    *,
    corrupt_stage2: bool = False,
) -> dict:
    """Deterministic Progressive Evidence Retrieval oracle."""
    c_s2 = {target_signal: [(window_start + i * 60, 298.15) for i in range(20)]} if corrupt_stage2 else None
    res = retrieve_progressive_evidence(
        reader, vehicle, query_tool, target_signal, window_start, window_end,
        mode="per_qsig_cel", series_override_stage2=c_s2,
    )
    return {
        "expected_intent": "progressive_evidence_retrieval",
        "expected_tool_args": {"vehicle": vehicle, "tool": query_tool, "signal": target_signal, "start_ts": window_start, "end_ts": window_end},
        "expected_escalated_to_raw": res.cost.escalated_to_raw,
        "expected_stages": list(res.cost.stages_executed),
        "expected_quad_state": res.dual_axis.quad_state,
        "expected_mean": round(res.computed_mean, 3) if res.computed_mean is not None else None,
        "expected_raw_rows": res.cost.raw_rows,
        "expected_answer_or_abstention": "abstain" if res.dual_axis.should_abstain else "answer",
        "expected_supporting_evidence": list(res.dual_axis.supporting_evidence),
        "expected_contradictory_evidence": list(res.dual_axis.contradictory_evidence),
        "telemetry_window": {"start_ts": window_start, "end_ts": window_end},
    }
