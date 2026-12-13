#!/usr/bin/env python3
"""WP2 & WP3 Cross-Vehicle Generalisation & False-Alarm Reduction Experiment (Milestone 5).

Implements strict Leave-One-Vehicle-Out evaluation across:
  - TUM 7-EV Real UDS (tum_cup1..5, tum_id1..2)
  - Beihang 515-EV (gis_normal_5..9 normal + 4 disassembly-verified fault EVs reported explicitly)
  - Renumics 5-EV (5 OEM models, 10 sessions)

Strictly separates:
  1. Zero-Shot Protocol (0 target-vehicle calibration samples; fleet prior from other vehicles ONLY)
  2. Few-Shot Chronological Protocol (initial healthy window on target vehicle -> unseen later telemetry)

Compares all 5 Baseline Strategies (A_global, B_vehicle, C_op_state, D_trust_gated_adaptive, E_hybrid_hierarchical)
plus calibration strategies (Median+MAD vs Empirical Quantiles vs Op-State vs Conformal vs Hybrid) and
verifies Slow-Baseline Poisoning Defense (+0.4 degC/window gradual drift over 10 windows).
"""
from __future__ import annotations
import os

import argparse
import datetime as dt
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adaptation import (  # noqa: E402
    ACTION_FREEZE,
    ACTION_QUARANTINE,
    ACTION_UPDATE,
    STRATEGIES,
    ConformalCalibrator,
    GlobalFleetPrior,
    HierarchicalBaselineManager,
)
from physics import evaluate_physics_consistency  # noqa: E402
from qsig.dual_axis import HIGH_TRUST_FAULT, HIGH_TRUST_NORMAL, assess_dual_axis  # noqa: E402

DEFAULT_DATASETS_DIR = Path(os.environ.get("VEHICLEGPT_DATASETS_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "datasets")))
FORBIDDEN_BEIHANG_CAL = frozenset({"gis_normal_0", "gis_normal_1", "gis_normal_2", "gis_normal_3", "gis_normal_4"})


@dataclass(frozen=True)
class BaselineAdapter:
    status: str
    abnormality_score: float
    robust_z: float | None
    matched_condition: str | None
    explanation: str


def _wrap_est(est) -> dict[str, BaselineAdapter]:
    if est.envelope is None:
        return {
            est.signal_id: BaselineAdapter(
                status="INSUFFICIENT_CALIBRATION",
                abnormality_score=0.0,
                robust_z=None,
                matched_condition=None,
                explanation=est.explanation,
            )
        }
    return {
        est.signal_id: BaselineAdapter(
            status="ELEVATED_DEVIATION" if est.is_anomalous else "NORMAL",
            abnormality_score=est.abnormality_score,
            robust_z=est.nonconformity_a,
            matched_condition=est.envelope.scope,
            explanation=est.explanation,
        )
    }


def _load_real_vehicle_records(datasets_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Load real vehicle telemetry grouped by protocol and dataset (no Gold-200!)."""
    tum_records: list[dict[str, Any]] = []
    tum_path = datasets_dir / "tum_uds" / "tum_7ev_slices.json"
    if tum_path.exists():
        tum = json.loads(tum_path.read_text(encoding="utf-8"))
        for vid, vdata in sorted(tum.items()):
            ser = {k: [(int(t), float(v)) for t, v in pts] for k, pts in vdata["series"].items() if pts}
            bt = sorted(ser.get("battery_temp_c", []), key=lambda x: x[0])
            if len(bt) < 25:
                continue
            sp = int(0.55 * len(bt))
            t0, t_sp, t1 = bt[0][0], bt[sp - 1][0], bt[-1][0]
            cal_s = {k: [(t, v) for t, v in pts if t0 <= t <= t_sp] for k, pts in ser.items()}
            test_s = {k: [(t, v) for t, v in pts if t_sp < t <= t1] for k, pts in ser.items()}
            if len(test_s.get("battery_temp_c", [])) < 10:
                continue
            tum_records.append({
                "vehicle_id": vid,
                "source": "TUM_7EV",
                "target": "battery_temp_c",
                "cal_series": cal_s,
                "test_series": test_s,
                "full_series": ser,
                "s": test_s["battery_temp_c"][0][0],
                "e": test_s["battery_temp_c"][-1][0],
            })

    bh_cal: list[tuple[str, dict[str, list[tuple[int, float]]]]] = []
    bh_test_norm: list[dict[str, Any]] = []
    bh_test_fault: list[dict[str, Any]] = []
    bh_path = datasets_dir / "beihang" / "beihang_real_faults_v1.json"
    if bh_path.exists():
        bh = json.loads(bh_path.read_text(encoding="utf-8"))
        for vid, vd in sorted(bh["vehicles"].items()):
            ser = {k: [(int(t), float(v)) for t, v in pts] for k, pts in vd["series"].items() if pts}
            if vid in FORBIDDEN_BEIHANG_CAL:
                bh_cal.append((vid, ser))
            elif vid.startswith("gis_normal_"):
                bt = ser.get("battery_temp_c", [])
                half = len(bt) // 2
                bh_test_norm.append({
                    "vehicle_id": vid, "source": "Beihang_Normal", "target": "battery_temp_c",
                    "cal_series": {k: pts[:half] for k, pts in ser.items()},
                    "test_series": {k: pts[half:] for k, pts in ser.items()},
                    "full_series": ser, "s": bt[half][0], "e": bt[-1][0],
                })
            elif vid in ("beihang_isc", "beihang_ea", "beihang_tr", "beihang_el"):
                sp = ser.get("cell_voltage_spread_mv", [])
                bh_test_fault.append({
                    "vehicle_id": vid, "source": "Beihang_RealFault", "target": "cell_voltage_spread_mv",
                    "full_series": ser, "s": sp[0][0], "e": sp[-1][0],
                })

    ren_records: list[dict[str, Any]] = []
    ren_path = datasets_dir / "renumics" / "ev_multi_vehicle_slices.json"
    if ren_path.exists():
        ren = json.loads(ren_path.read_text(encoding="utf-8"))
        for sid, sd in sorted(ren.items()):
            ser = {k: [(int(t), float(v)) for t, v in pts] for k, pts in sd["series"].items() if pts}
            t_all = [t for pts in ser.values() for t, _ in pts]
            ren_records.append({
                "vehicle_id": sd.get("vehicle_model", sid), "session_id": sid,
                "source": "Renumics_5EV", "target": "battery_temp_c",
                "full_series": ser, "s": min(t_all), "e": max(t_all),
            })

    return {
        "tum": tum_records,
        "bh_cal": bh_cal,
        "bh_test_norm": bh_test_norm,
        "bh_test_fault": bh_test_fault,
        "renumics": ren_records,
    }


def _make_personalized_fault(rec: dict[str, Any], delta_c: float = 18.0) -> dict[str, list[tuple[int, float]]]:
    """Controlled thermal shift (+18 degC above vehicle's own healthy temp, staying <45 C globally)."""
    ser = dict(rec["test_series"])
    bt = ser["battery_temp_c"]
    ser["battery_temp_c"] = [(t, round(v + delta_c + i * 0.12, 2)) for i, (t, v) in enumerate(bt)]
    return ser


def _make_kelvin_corrupt(rec: dict[str, Any]) -> dict[str, list[tuple[int, float]]]:
    ser = dict(rec["test_series"])
    ser["battery_temp_c"] = [(t, round(v + 273.15, 2)) for t, v in ser["battery_temp_c"]]
    return ser


def run_zero_shot_loocv(data: dict[str, Any]) -> dict[str, Any]:
    """Zero-Shot Leave-One-Vehicle-Out: 0 target-vehicle samples used before evaluation."""
    tum = data["tum"]
    bh_cal = data["bh_cal"]
    bh_fault = data["bh_test_fault"]
    ren = data["renumics"]

    out: dict[str, Any] = {}
    # Strategies applicable in Zero-Shot (0 vehicle-specific samples -> B/C have no vehicle profile!)
    for strat in STRATEGIES:
        clean_total = clean_ok = 0
        corrupt_total = corrupt_ok = 0
        fault_total = fault_ok = 0
        bh_fault_ok = 0

        for i, rec in enumerate(tum):
            vid = rec["vehicle_id"]
            prior = GlobalFleetPrior()
            # Calibration fleet = all OTHER TUM full series + Beihang normal cal (excluding held-out vid!)
            fleet = [(other["vehicle_id"], other["full_series"]) for j, other in enumerate(tum) if j != i]
            fleet.extend(bh_cal)
            prior.fit(fleet, excluded_vehicles={vid})
            mgr = HierarchicalBaselineManager(fleet_prior=prior)

            # 1. Clean normal held-out vehicle
            est_n = mgr.assess_deviation(vid, "battery_temp_c", rec["test_series"], strategy=strat)
            ph_n = evaluate_physics_consistency(rec["test_series"])
            da_n = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], rec["test_series"], rec["s"], rec["e"],
                                    physics_report=ph_n, baseline_assessments=_wrap_est(est_n))
            clean_total += 1
            if da_n.quad_state == HIGH_TRUST_NORMAL:
                clean_ok += 1

            # 2. Kelvin corruption on held-out vehicle
            k_ser = _make_kelvin_corrupt(rec)
            est_k = mgr.assess_deviation(vid, "battery_temp_c", k_ser, strategy=strat)
            ph_k = evaluate_physics_consistency(k_ser)
            da_k = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], k_ser, rec["s"], rec["e"],
                                    physics_report=ph_k, baseline_assessments=_wrap_est(est_k))
            corrupt_total += 1
            if da_k.should_abstain:
                corrupt_ok += 1

        # 3. Beihang 4 real disassembly-verified fault EVs (strictly held-out, zero fault data in prior!)
        prior_bh = GlobalFleetPrior()
        prior_bh.fit(bh_cal, excluded_vehicles={f["vehicle_id"] for f in bh_fault})
        mgr_bh = HierarchicalBaselineManager(fleet_prior=prior_bh)
        for bf in bh_fault:
            est_f = mgr_bh.assess_deviation(bf["vehicle_id"], bf["target"], bf["full_series"], strategy=strat)
            ph_f = evaluate_physics_consistency(bf["full_series"])
            da_f = assess_dual_axis("explain_change", [bf["target"]], bf["full_series"], bf["s"], bf["e"],
                                    physics_report=ph_f, baseline_assessments=_wrap_est(est_f))
            fault_total += 1
            if da_f.quad_state == HIGH_TRUST_FAULT:
                fault_ok += 1
                bh_fault_ok += 1

        # 4. Renumics 10 real multi-OEM Kelvin sessions (0 OEM-specific cal)
        ren_ok = 0
        for rs in ren:
            ph_r = evaluate_physics_consistency(rs["full_series"])
            da_r = assess_dual_axis("signal_daily_mean", [rs["target"]], rs["full_series"], rs["s"], rs["e"], physics_report=ph_r)
            corrupt_total += 1
            if da_r.should_abstain:
                corrupt_ok += 1
                ren_ok += 1

        out[strat] = {
            "protocol": "zero_shot_loocv",
            "clean_normal": f"{clean_ok}/{clean_total}",
            "clean_false_alarm_rate": round(1.0 - clean_ok / max(1, clean_total), 4),
            "corruption_detected": f"{corrupt_ok}/{corrupt_total}",
            "beihang_real_faults": f"{bh_fault_ok}/{fault_total}",
            "renumics_sessions": f"{ren_ok}/{len(ren)}",
        }
    return out


def run_few_shot_loocv(data: dict[str, Any]) -> dict[str, Any]:
    """Few-Shot Chronological Protocol: initial healthy slice calibration -> unseen later telemetry."""
    tum = data["tum"]
    bh_cal = data["bh_cal"]
    bh_norm = data["bh_test_norm"]

    # Collect eligible personalized shift vehicles (where baseline temp <= 24 C so +18 C stays < 45 C!)
    pers_eligible = [r for r in tum if statistics.median(v for _, v in r["cal_series"]["battery_temp_c"]) <= 24.0]
    out: dict[str, Any] = {}

    for strat in STRATEGIES:
        clean_total = clean_ok = 0
        pers_total = pers_ok = 0
        corrupt_total = corrupt_ok = 0
        bh_norm_total = bh_norm_ok = 0

        for i, rec in enumerate(tum):
            vid = rec["vehicle_id"]
            prior = GlobalFleetPrior()
            fleet = [(other["vehicle_id"], other["full_series"]) for j, other in enumerate(tum) if j != i]
            fleet.extend(bh_cal)
            prior.fit(fleet, excluded_vehicles={vid})
            mgr = HierarchicalBaselineManager(fleet_prior=prior, min_provisional=12, min_calibrated=30)

            # Calibrate strictly on initial healthy slice of target vehicle
            ph_cal = evaluate_physics_consistency(rec["cal_series"])
            cal_bt = rec["cal_series"]["battery_temp_c"]
            da_cal = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], rec["cal_series"], cal_bt[0][0], cal_bt[-1][0], physics_report=ph_cal)
            mgr.update_adaptive(vid, rec["cal_series"], dual_axis=da_cal, physics_report=ph_cal, session_id=f"{vid}-fewshot-init")

            # Test 1: Held-out later normal slice
            est_n = mgr.assess_deviation(vid, "battery_temp_c", rec["test_series"], strategy=strat)
            ph_n = evaluate_physics_consistency(rec["test_series"])
            da_n = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], rec["test_series"], rec["s"], rec["e"],
                                    physics_report=ph_n, baseline_assessments=_wrap_est(est_n))
            clean_total += 1
            if da_n.quad_state == HIGH_TRUST_NORMAL:
                clean_ok += 1

            # Test 2: Held-out Kelvin corruption
            k_ser = _make_kelvin_corrupt(rec)
            est_k = mgr.assess_deviation(vid, "battery_temp_c", k_ser, strategy=strat)
            ph_k = evaluate_physics_consistency(k_ser)
            da_k = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], k_ser, rec["s"], rec["e"],
                                    physics_report=ph_k, baseline_assessments=_wrap_est(est_k))
            corrupt_total += 1
            if da_k.should_abstain:
                corrupt_ok += 1

            # Test 3: Controlled progressive personalized shift (+18 C, below global 50 C)
            if rec in pers_eligible:
                f_ser = _make_personalized_fault(rec, delta_c=18.0)
                est_f = mgr.assess_deviation(vid, "battery_temp_c", f_ser, strategy=strat)
                ph_f = evaluate_physics_consistency(f_ser)
                da_f = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], f_ser, rec["s"], rec["e"],
                                        physics_report=ph_f, baseline_assessments=_wrap_est(est_f))
                pers_total += 1
                if da_f.quad_state == HIGH_TRUST_FAULT:
                    pers_ok += 1

        # Also test held-out Beihang normal EVs (gis_normal_5..9) chronological few-shot
        prior_bh = GlobalFleetPrior()
        prior_bh.fit(bh_cal)
        mgr_bh = HierarchicalBaselineManager(fleet_prior=prior_bh, min_provisional=12, min_calibrated=30)
        for bn in bh_norm:
            vid = bn["vehicle_id"]
            cal_bt = bn["cal_series"]["battery_temp_c"]
            ph_c = evaluate_physics_consistency(bn["cal_series"])
            da_c = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], bn["cal_series"], cal_bt[0][0], cal_bt[-1][0], physics_report=ph_c)
            mgr_bh.update_adaptive(vid, bn["cal_series"], dual_axis=da_c, physics_report=ph_c, session_id=f"{vid}-half1")
            est_bn = mgr_bh.assess_deviation(vid, "battery_temp_c", bn["test_series"], strategy=strat)
            ph_bn = evaluate_physics_consistency(bn["test_series"])
            da_bn = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], bn["test_series"], bn["s"], bn["e"],
                                     physics_report=ph_bn, baseline_assessments=_wrap_est(est_bn))
            clean_total += 1
            bh_norm_total += 1
            if da_bn.quad_state == HIGH_TRUST_NORMAL:
                clean_ok += 1
                bh_norm_ok += 1

        out[strat] = {
            "protocol": "few_shot_chronological_loocv",
            "clean_normal": f"{clean_ok}/{clean_total}",
            "clean_false_alarm_rate": round(1.0 - clean_ok / max(1, clean_total), 4),
            "beihang_normal": f"{bh_norm_ok}/{bh_norm_total}",
            "personalized_shift_detected": f"{pers_ok}/{pers_total}",
            "personalized_recall": round(pers_ok / max(1, pers_total), 4),
            "corruption_detected": f"{corrupt_ok}/{corrupt_total}",
        }
    return out


def run_slow_poisoning_experiment() -> dict[str, Any]:
    """Prove adaptive baseline resists slow upward drift poisoning (+0.45 C/window over 10 windows)."""
    t0 = 1_767_000_000
    ts0 = [t0 + i * 30 for i in range(40)]
    healthy_init = {
        "speed_kmh": [(t, 58.0 + (i % 4) * 2.5) for i, t in enumerate(ts0)],
        "soc_pct": [(t, 76.0 - i * 0.2) for i, t in enumerate(ts0)],
        "battery_temp_c": [(t, 22.0 + (i % 3) * 0.3) for i, t in enumerate(ts0)],
        "pack_current_a": [(t, 26.0) for t in ts0],
        "ambient_temp_c": [(t, 20.0) for t in ts0],
    }

    mgr = HierarchicalBaselineManager(min_provisional=12, min_calibrated=30)
    ph0 = evaluate_physics_consistency(healthy_init)
    da0 = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], healthy_init, ts0[0], ts0[-1], physics_report=ph0)
    upd0 = mgr.update_adaptive("POISON-TEST-EV", healthy_init, dual_axis=da0, physics_report=ph0, session_id="init-clean")
    init_med = mgr.get_envelope("POISON-TEST-EV", "battery_temp_c", "DRIVING")[0].median

    actions = []
    drift_ok = 0
    for step in range(1, 11):
        ts_s = [t0 + step * 3600 + i * 30 for i in range(25)]
        shifted_temp = 22.0 + step * 0.65  # gradual +0.65 C per window up to +6.5 C
        cand = {
            "speed_kmh": [(t, 58.0 + (i % 4) * 2.5) for i, t in enumerate(ts_s)],
            "soc_pct": [(t, 76.0 - i * 0.2) for i, t in enumerate(ts_s)],
            "battery_temp_c": [(t, shifted_temp + (i % 3) * 0.3) for i, t in enumerate(ts_s)],
            "pack_current_a": [(t, 26.0) for t in ts_s],
            "ambient_temp_c": [(t, 20.0) for t in ts_s],
        }
        ph_s = evaluate_physics_consistency(cand)
        da_s = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], cand, ts_s[0], ts_s[-1], physics_report=ph_s)
        dec = mgr.update_adaptive("POISON-TEST-EV", cand, dual_axis=da_s, physics_report=ph_s, session_id=f"drift-{step}")
        actions.append({"step": step, "injected_temp_c": round(shifted_temp, 2), "action": dec.action, "reason": dec.reason})
        if dec.action in (ACTION_QUARANTINE, ACTION_FREEZE):
            drift_ok += 1

    final_med = mgr.get_envelope("POISON-TEST-EV", "battery_temp_c", "DRIVING")[0].median
    total_drift_absorbed = abs(final_med - init_med)
    # Must quarantine/freeze once drift leaves healthy band & limit absorbed shift < 1.5 C
    return {
        "initial_median_c": round(init_med, 3),
        "final_median_c": round(final_med, 3),
        "absorbed_shift_c": round(total_drift_absorbed, 3),
        "quarantined_or_frozen_steps": drift_ok,
        "poisoning_resisted": bool(total_drift_absorbed < 1.5 and drift_ok >= 5),
        "trace": actions,
    }


def run_calibration_and_opstate_comparison() -> dict[str, Any]:
    """Compare calibration methods (Median+MAD vs Op-State vs Conformal vs Hybrid) across heterogeneous EVs & states."""
    t0 = 1_768_000_000
    ts = [t0 + i * 30 for i in range(36)]
    # 4 unseen heterogeneous vehicles across driving + fast-charging
    fleet_specs = [
        ("CAL-EV-1", 16.0, 34.0),
        ("CAL-EV-2", 24.0, 42.0),
        ("CAL-EV-3", 32.0, 50.0),
    ]
    prior = GlobalFleetPrior()
    cal_sessions = []
    for vid, t_drv, t_fc in fleet_specs:
        cal_sessions.append((vid, {
            "speed_kmh": [(t, 60.0 + (i % 4) * 3.0) for i, t in enumerate(ts)],
            "soc_pct": [(t, 78.0 - i * 0.2) for i, t in enumerate(ts)],
            "battery_temp_c": [(t, t_drv + (i % 3) * 0.4) for i, t in enumerate(ts)],
            "pack_current_a": [(t, 30.0) for t in ts],
        }))
        cal_sessions.append((vid, {
            "speed_kmh": [(t, 0.0) for t in ts],
            "soc_pct": [(t, 25.0 + i * 1.1) for i, t in enumerate(ts)],
            "battery_temp_c": [(t, t_fc + i * 0.15) for i, t in enumerate(ts)],
            "pack_power_kw": [(t, -85.0) for t in ts],
            "pack_current_a": [(t, -210.0) for t in ts],
        }))

    heldout_vid = "UNSEEN-ARCTIC-EV"
    prior.fit(cal_sessions, excluded_vehicles={heldout_vid})
    mgr = HierarchicalBaselineManager(fleet_prior=prior, min_provisional=12, min_calibrated=30)

    # Fit empirical conformal threshold from calibration driving windows
    conf = ConformalCalibrator(alpha=0.05)
    p_drv = prior.get_prior("battery_temp_c", "DRIVING")
    all_drv_vals = [v for _, s in cal_sessions if s["speed_kmh"][0][1] > 5.0 for _, v in s["battery_temp_c"]]
    conf_res = conf.fit_residuals("battery_temp_c", all_drv_vals, p_drv)

    # Few-shot healthy observation on UNSEEN-ARCTIC-EV: 18 samples driving at 9 C, 18 samples FC at 31 C
    ts_fs = [t0 + 7200 + i * 30 for i in range(18)]
    arc_drv = {
        "speed_kmh": [(t, 56.0 + (i % 3) * 2.0) for i, t in enumerate(ts_fs)],
        "soc_pct": [(t, 75.0 - i * 0.2) for i, t in enumerate(ts_fs)],
        "battery_temp_c": [(t, 9.0 + (i % 3) * 0.3) for i, t in enumerate(ts_fs)],
        "pack_current_a": [(t, 26.0) for t in ts_fs],
    }
    arc_fc = {
        "speed_kmh": [(t, 0.0) for t in ts_fs],
        "soc_pct": [(t, 22.0 + i * 1.1) for i, t in enumerate(ts_fs)],
        "battery_temp_c": [(t, 31.0 + i * 0.15) for i, t in enumerate(ts_fs)],
        "pack_power_kw": [(t, -80.0) for t in ts_fs],
        "pack_current_a": [(t, -200.0) for t in ts_fs],
    }
    for s_tag, ser_c in (("drv", arc_drv), ("fc", arc_fc)):
        ph_c = evaluate_physics_consistency(ser_c)
        da_c = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], ser_c, ts_fs[0], ts_fs[-1], physics_report=ph_c)
        mgr.update_adaptive(heldout_vid, ser_c, dual_axis=da_c, physics_report=ph_c, session_id=f"fs-{s_tag}")

    # Test probes on unseen vehicle (later chronological windows):
    # 1) Normal driving at 9.5 C, 2) Normal FC at 32 C, 3) Abnormal driving thermal shift at 29 C (normal in FC/fleet, FAULT in Arctic driving!)
    ts_t = [t0 + 14400 + i * 30 for i in range(18)]
    probe_norm_drv = dict(arc_drv, battery_temp_c=[(t, 9.5 + (i % 3) * 0.3) for i, t in enumerate(ts_t)])
    probe_norm_fc = dict(arc_fc, battery_temp_c=[(t, 32.0 + i * 0.12) for i, t in enumerate(ts_t)])
    probe_flt_drv = dict(arc_drv, battery_temp_c=[(t, 29.0 + i * 0.25) for i, t in enumerate(ts_t)])
    probes = [
        ("norm_drv", probe_norm_drv, False),
        ("norm_fc", probe_norm_fc, False),
        ("flt_drv_shift", probe_flt_drv, True),
    ]

    strat_scores = {}
    for strat in STRATEGIES:
        ok = 0
        for _, p_ser, exp_fault in probes:
            est = mgr.assess_deviation(heldout_vid, "battery_temp_c", p_ser, strategy=strat, conformal_threshold=conf_res.threshold_nonconformity)
            ph_p = evaluate_physics_consistency(p_ser)
            da_p = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], p_ser, p_ser["battery_temp_c"][0][0], p_ser["battery_temp_c"][-1][0],
                                    physics_report=ph_p, baseline_assessments=_wrap_est(est))
            if (da_p.quad_state == HIGH_TRUST_FAULT) == exp_fault:
                ok += 1
        strat_scores[strat] = f"{ok}/{len(probes)}"

    return {
        "heldout_vehicle": heldout_vid,
        "conformal_alpha": conf_res.alpha,
        "conformal_threshold": conf_res.threshold_nonconformity,
        "exchangeability_holds": conf_res.exchangeability_assumption_holds,
        "strategy_scores_heterogeneous_opstate": strat_scores,
    }


def _render_md(report: dict[str, Any]) -> str:
    zs = report["zero_shot"]
    fs = report["few_shot"]
    pz = report["slow_poisoning"]
    lines = [
        "# EAVR Milestone 5 (WP2 & WP3) — Cross-Vehicle Generalisation & False-Alarm Reduction",
        "",
        f"Generated: `{report['timestamp_utc']}` · Pure Python stdlib · Strict Zero-Shot vs Few-Shot separation.",
        "",
        "## 1. Zero-Shot Leave-One-Vehicle-Out (0 Target-Vehicle Calibration Samples)",
        "",
        "| Strategy | TUM + Held-Out Clean Normal | Clean False-Alarm Rate | Corruption Detected | Beihang Real Faults (4 EVs) | Renumics Kelvin (10 Sessions) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in STRATEGIES:
        r = zs[s]
        lines.append(
            f"| `{s}` | {r['clean_normal']} | {r['clean_false_alarm_rate']*100:.1f}% | {r['corruption_detected']} | {r['beihang_real_faults']} | {r['renumics_sessions']} |"
        )

    lines.extend([
        "",
        "## 2. Few-Shot Chronological Leave-One-Vehicle-Out (Initial Healthy Slice -> Unseen Later Window)",
        "",
        "| Strategy | TUM + Beihang Clean Normal | Clean False-Alarm Rate | Personalized Fault Shift Detected | Corruption Detected |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for s in STRATEGIES:
        r = fs[s]
        lines.append(
            f"| `{s}` | {r['clean_normal']} | {r['clean_false_alarm_rate']*100:.1f}% | {r['personalized_shift_detected']} ({r['personalized_recall']*100:.1f}%) | {r['corruption_detected']} |"
        )

    lines.extend([
        "",
        "## 3. Slow-Baseline-Poisoning Defense Verification",
        "",
        f"- **Adversarial Trajectory:** `+0.65 °C/window` over 10 consecutive windows (reaching `+6.5 °C` drift under unchanged low load).",
        f"- **Initial vs Final Baseline Median:** `{pz['initial_median_c']} °C` -> `{pz['final_median_c']} °C` (max absorbed drift: **`{pz['absorbed_shift_c']} °C`**, `< 1.5 °C` bound).",
        f"- **Quarantined / Frozen Steps:** `{pz['quarantined_or_frozen_steps']}/10` · **Poisoning Resisted:** **`{pz['poisoning_resisted']}`**.",
        "",
    ])
    hc = report.get("heterogeneous_opstate_comparison", {})
    lines.extend([
        "",
        "## 4. Heterogeneous Op-State & Conformal Calibration Comparison (`UNSEEN-ARCTIC-EV`)",
        "",
        "| Strategy | Score (Normal Drive + Normal Fast-Charge + Arctic Drive Fault) |",
        "| --- | ---: |",
    ])
    for s in STRATEGIES:
        lines.append(f"| `{s}` | `{hc.get('strategy_scores_heterogeneous_opstate', {}).get(s)}` |")

    lines.extend([
        "",
        "## 5. Conformal Calibration Assumption Caveat",
        "",
        f"- Nonconformity scoring a(x) = |x - median(B)| / (MAD(B) + eps) (empirical `alpha=0.05`, calibrated threshold `{hc.get('conformal_threshold')}`) is evaluated empirically here. Because consecutive CAN/UDS telemetry windows are temporally correlated and grouped by vehicle, strict finite-sample exchangeable conformal coverage guarantees do **not** hold automatically (`exchangeability_holds={hc.get('exchangeability_holds')}`).",
    ])
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datasets-dir", type=Path, default=DEFAULT_DATASETS_DIR)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results/phase2/milestone5_cross_vehicle.json")
    ap.add_argument("--summary", type=Path, default=REPO_ROOT / "results/phase2/MILESTONE5_CROSS_VEHICLE.md")
    args = ap.parse_args(argv)

    data = _load_real_vehicle_records(args.datasets_dir)
    zs = run_zero_shot_loocv(data)
    fs = run_few_shot_loocv(data)
    pz = run_slow_poisoning_experiment()
    hc = run_calibration_and_opstate_comparison()
    report = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "zero_shot": zs,
        "few_shot": fs,
        "slow_poisoning": pz,
        "heterogeneous_opstate_comparison": hc,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.summary.write_text(_render_md(report), encoding="utf-8")

    print("ZERO-SHOT E_hybrid:", zs["E_hybrid_hierarchical"])
    print("FEW-SHOT  E_hybrid:", fs["E_hybrid_hierarchical"])
    print("POISONING:", {k: pz[k] for k in ("initial_median_c", "final_median_c", "absorbed_shift_c", "quarantined_or_frozen_steps", "poisoning_resisted")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
