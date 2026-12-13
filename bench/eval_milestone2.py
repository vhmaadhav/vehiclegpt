#!/usr/bin/env python3
"""EAVR Milestone 2 — Mandatory Experiments E5, E6, E7, E8, E9 (Section 9).

Pure Python stdlib (zero external dependencies at runtime).
Runs all five required controlled experiments & cross-dataset external validations:
  - E5: Existing Q-SIG (single-axis) vs Dual-Axis Q-SIG (T_i vs A_i)
  - E6: Earliest-Event Diagnosis vs Multi-Hypothesis Diagnostic Ranking
        (Top-1, Top-3, False Positives, Abstention/Ambiguity, Detection Delay)
  - E7: Without Contradictory Evidence vs With Contradictory Evidence
  - E8: Fixed Evidence Retrieval vs Next-Best Evidence Selection (EIG)
  - E9: Cross-Dataset External Evaluation — Renumics (10 sessions / 5 EVs) vs
        TUM 7-EV UDS (2x VW ID.3 + 5x CUPRA Born) vs Beihang 515-EV Real Faults
        (4 disassembly-verified fault EVs ISC/EA/TR/EL + 5 held-out normal GIS EVs
        + injected sensor corruption, strict vehicle-level separation)

Usage:
  python3 -m bench.eval_milestone2 --out results/phase2/milestone2_e5_e9.json \
      --summary results/phase2/MILESTONE2_SUMMARY.md
"""
from __future__ import annotations
import os

import argparse
import datetime as dt
import json
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.eval_phase2_eavr import run_e2_dual_axis  # noqa: E402
from diag import (  # noqa: E402
    diagnose_deviation,
    diagnose_earliest_event_baseline,
    recommend_next_evidence,
    shannon_entropy_bits,
)
from qsig import (  # noqa: E402
    HIGH_TRUST_FAULT,
    HIGH_TRUST_NORMAL,
    LOW_TRUST_INVESTIGATE,
    LOW_TRUST_SENSOR_FAULT,
    assess_dual_axis,
    assess_query_integrity,
    inject_fault,
)

DEFAULT_DATASETS_DIR = Path(os.environ.get("VEHICLEGPT_DATASETS_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "datasets")))


# ---------------------------------------------------------------------------
# Scenario Bank for Experiments E6, E7, E8 (18 Controlled Root-Cause Cases)
# ---------------------------------------------------------------------------
def _build_diagnostic_scenarios() -> list[dict]:
    t0 = 1_760_000_000
    ts = [t0 + i * 60 for i in range(30)]
    s_ts, e_ts = ts[0], ts[-1]

    def _base_drive():
        return {
            "speed_kmh": [(t, 52.0 + (i % 5) * 3.0) for i, t in enumerate(ts)],
            "soc_pct": [(t, 76.0 - i * 0.25) for i, t in enumerate(ts)],
            "battery_temp_c": [(t, 30.0 + (i % 3) * 0.3) for i, t in enumerate(ts)],
            "energy_kwh_100km": [(t, 16.0 + (i % 3) * 0.4) for i, t in enumerate(ts)],
            "compressor_power_w": [(t, 700.0 + (i % 3) * 40.0) for i, t in enumerate(ts)],
            "pack_current_a": [(t, 28.0 + (i % 3) * 3.0) for i, t in enumerate(ts)],
            "ambient_temp_c": [(t, 21.0 + (i % 2) * 0.3) for i, t in enumerate(ts)],
            "cell_voltage_spread_mv": [(t, 18.0 + (i % 3) * 2.0) for i, t in enumerate(ts)],
            "pack_voltage_v": [(t, 388.0 - i * 0.15) for i, t in enumerate(ts)],
        }

    cases: list[dict] = []

    # 1-3: High charge/discharge load (with distracting mild compressor ramp earlier!)
    for idx, (cur_a, pwr_kw, onset_i) in enumerate([(140.0, 55.0, 4), (175.0, 72.0, 5), (120.0, 48.0, 3)], start=1):
        d = _base_drive()
        # Distractor: compressor briefly high at step 1 to test earliest-event brittleness
        d["compressor_power_w"] = [(t, 1300.0 if i >= 1 else 600.0) for i, t in enumerate(ts)]
        d["pack_current_a"] = [(t, 25.0 if i < onset_i else cur_a + (i % 3) * 4.0) for i, t in enumerate(ts)]
        d["pack_power_kw"] = [(t, 10.0 if i < onset_i else pwr_kw) for i, t in enumerate(ts)]
        d["battery_temp_c"] = [(t, 33.0 if i < onset_i + 3 else 33.0 + (i - onset_i - 2) * 1.35) for i, t in enumerate(ts)]
        cases.append({
            "id": f"diag-load-{idx}", "target": "battery_temp_c", "gold": "high_charge_discharge_load",
            "onset_step": onset_i, "series": d, "s": s_ts, "e": e_ts,
        })

    # 4-6: Cooling system abnormality (compressor dead/weak while temp climbs to 62-68 C)
    for idx, (comp_w, end_t) in enumerate([(80.0, 64.0), (150.0, 60.0), (220.0, 68.0)], start=1):
        d = _base_drive()
        d["compressor_power_w"] = [(t, comp_w + (i % 2) * 15.0) for i, t in enumerate(ts)]
        step = (end_t - 34.0) / 29.0
        d["battery_temp_c"] = [(t, 34.0 + i * step) for i, t in enumerate(ts)]
        # Add brief early speed burst distractor
        d["speed_kmh"] = [(t, 98.0 if i == 1 else 55.0 + (i % 4) * 2.0) for i, t in enumerate(ts)]
        cases.append({
            "id": f"diag-cool-{idx}", "target": "battery_temp_c", "gold": "cooling_system_abnormality",
            "onset_step": 6, "series": d, "s": s_ts, "e": e_ts,
        })

    # 7-9: Internal cell imbalance / ISC fault (cell spread precedes thermal rise)
    for idx, (sp_mv, v_drop, onset_i) in enumerate([(220.0, 32.0, 5), (340.0, 42.0, 4), (165.0, 28.0, 6)], start=1):
        d = _base_drive()
        d["compressor_power_w"] = [(t, 1500.0 if i >= 2 else 700.0) for i, t in enumerate(ts)]
        d["cell_voltage_spread_mv"] = [(t, 20.0 if i < onset_i else sp_mv + i * 2.0) for i, t in enumerate(ts)]
        d["pack_voltage_v"] = [(t, 388.0 if i < onset_i else 388.0 - v_drop) for i, t in enumerate(ts)]
        d["battery_temp_c"] = [(t, 34.0 if i < onset_i + 3 else 34.0 + (i - onset_i - 2) * 1.4) for i, t in enumerate(ts)]
        cases.append({
            "id": f"diag-cell-{idx}", "target": "battery_temp_c", "gold": "cell_imbalance_internal_fault",
            "onset_step": onset_i, "series": d, "s": s_ts, "e": e_ts,
        })

    # 10-11: Elevated ambient temperature effect
    for idx, amb_c in enumerate([39.0, 42.0], start=1):
        d = _base_drive()
        d["ambient_temp_c"] = [(t, amb_c + (i % 3) * 0.4) for i, t in enumerate(ts)]
        d["battery_temp_c"] = [(t, amb_c + 6.0 + (i % 4) * 0.4) for i, t in enumerate(ts)]
        d["compressor_power_w"] = [(t, 1250.0 + (i % 3) * 40.0) for i, t in enumerate(ts)]
        cases.append({
            "id": f"diag-amb-{idx}", "target": "battery_temp_c", "gold": "ambient_thermal_effect",
            "onset_step": 0, "series": d, "s": s_ts, "e": e_ts,
        })

    # 12-14: Sensor corruption (Kelvin 298.15, spike, stuck-at — with active distractors!)
    d_k = _base_drive()
    d_k["battery_temp_c"] = [(t, 298.15 + (i % 2) * 0.1) for i, t in enumerate(ts)]
    d_k["compressor_power_w"] = [(t, 1400.0) for t in ts]
    cases.append({"id": "diag-sensor-kelvin", "target": "battery_temp_c", "gold": "sensor_corruption", "onset_step": 0, "series": d_k, "s": s_ts, "e": e_ts})

    d_sp, _ = inject_fault(_base_drive(), "battery_temp_c", "spike", seed=77)
    d_sp["pack_current_a"] = [(t, 85.0) for t in ts]
    cases.append({"id": "diag-sensor-spike", "target": "battery_temp_c", "gold": "sensor_corruption", "onset_step": 10, "series": d_sp, "s": s_ts, "e": e_ts})

    d_st, _ = inject_fault(_base_drive(), "battery_temp_c", "stuck_at", seed=78)
    d_st["ambient_temp_c"] = [(t, 38.0) for t in ts]
    cases.append({"id": "diag-sensor-stuck", "target": "battery_temp_c", "gold": "sensor_corruption", "onset_step": 0, "series": d_st, "s": s_ts, "e": e_ts})

    # 15-17: Energy/range drop scenarios (HVAC load, high-speed drag, cold ambient)
    d_hvac = _base_drive()
    d_hvac["compressor_power_w"] = [(t, 2400.0 + (i % 3) * 80.0) for i, t in enumerate(ts)]
    d_hvac["energy_kwh_100km"] = [(t, 24.5 + (i % 3) * 0.6) for i, t in enumerate(ts)]
    cases.append({"id": "diag-en-hvac", "target": "energy_kwh_100km", "gold": "hvac_auxiliary_load", "onset_step": 0, "series": d_hvac, "s": s_ts, "e": e_ts})

    d_spd = _base_drive()
    d_spd["speed_kmh"] = [(t, 118.0 + (i % 4) * 3.0) for i, t in enumerate(ts)]
    d_spd["energy_kwh_100km"] = [(t, 25.0 + (i % 3) * 0.5) for i, t in enumerate(ts)]
    cases.append({"id": "diag-en-speed", "target": "energy_kwh_100km", "gold": "high_speed_aero_drag", "onset_step": 0, "series": d_spd, "s": s_ts, "e": e_ts})

    d_cold = _base_drive()
    d_cold["ambient_temp_c"] = [(t, -6.0 + (i % 2) * 0.3) for i, t in enumerate(ts)]
    d_cold["battery_temp_c"] = [(t, 2.0 + (i % 2) * 0.2) for i, t in enumerate(ts)]
    d_cold["energy_kwh_100km"] = [(t, 24.0 + (i % 3) * 0.4) for i, t in enumerate(ts)]
    cases.append({"id": "diag-en-cold", "target": "energy_kwh_100km", "gold": "cold_ambient_effect", "onset_step": 0, "series": d_cold, "s": s_ts, "e": e_ts})

    # 18: Truly unknown / insufficient evidence (corroborating signals absent!)
    d_unk = {
        "speed_kmh": [(t, 54.0 + (i % 4) * 3.0) for i, t in enumerate(ts)],
        "soc_pct": [(t, 76.0 - i * 0.25) for i, t in enumerate(ts)],
        "battery_temp_c": [(t, 35.0 + i * 0.85) for i, t in enumerate(ts)],
    }
    cases.append({"id": "diag-unknown-sparse", "target": "battery_temp_c", "gold": "unknown_unexplained", "onset_step": 10, "series": d_unk, "s": s_ts, "e": e_ts})

    return cases


def _eval_diag_suite(cases: list[dict], *, use_contradictory: bool) -> dict:
    top1 = top3 = fp = amb = 0
    margins: list[float] = []
    delays_s: list[int] = []
    rows = []

    for c in cases:
        rep = diagnose_deviation(
            c["target"], c["series"], c["s"], c["e"], use_contradictory=use_contradictory
        )
        ranked_ids = [h.hypothesis_id for h in rep.ranked_hypotheses]
        is_t1 = ranked_ids[0] == c["gold"]
        is_t3 = c["gold"] in ranked_ids[:3]
        if is_t1:
            top1 += 1
        if is_t3:
            top3 += 1
        # False positive: confidently asserting a wrong specific physical fault on sensor_corruption or unknown
        if c["gold"] in ("sensor_corruption", "unknown_unexplained") and (not rep.ambiguous) and ranked_ids[0] != c["gold"]:
            fp += 1
        if rep.ambiguous:
            amb += 1
        margins.append(rep.margin_top2)

        # Detection delay: first timestamp where progressive prefix reaches gold top-1 (sampled at steps 5,10,15,20,25,30)
        det_delay = None
        if c["gold"] != "unknown_unexplained":
            for k in (5, 10, 15, 20, 25, 30):
                sub_s = {sig: pts[:k] for sig, pts in c["series"].items() if pts[:k]}
                sub_ts = [t for t, _ in sub_s[c["target"]]]
                if len(sub_ts) < 4:
                    continue
                r_k = diagnose_deviation(c["target"], sub_s, sub_ts[0], sub_ts[-1], use_contradictory=use_contradictory)
                if r_k.top_hypothesis == c["gold"]:
                    det_delay = max(0, (k - 1 - c["onset_step"]) * 60)
                    break
            if det_delay is not None:
                delays_s.append(det_delay)

        rows.append({
            "id": c["id"],
            "gold": c["gold"],
            "pred_top1": ranked_ids[0],
            "top3": ranked_ids[:3],
            "top_conf": rep.top_confidence,
            "margin_top2": rep.margin_top2,
            "ambiguous": rep.ambiguous,
            "top1_ok": is_t1,
            "delay_s": det_delay,
        })

    n = len(cases)
    return {
        "n": n,
        "top1": f"{top1}/{n}",
        "top1_acc": round(top1 / max(1, n), 4),
        "top3": f"{top3}/{n}",
        "top3_acc": round(top3 / max(1, n), 4),
        "false_positives": fp,
        "ambiguous_or_abstained": amb,
        "mean_margin_top2": round(statistics.fmean(margins), 4) if margins else 0.0,
        "median_detection_delay_s": round(statistics.median(delays_s), 1) if delays_s else None,
        "rows": rows,
    }


def run_e6_and_e7() -> tuple[dict, dict]:
    cases = _build_diagnostic_scenarios()
    # Earliest-event baseline
    ee_t1 = ee_fp = 0
    for c in cases:
        pred = diagnose_earliest_event_baseline(c["target"], c["series"])
        if pred == c["gold"]:
            ee_t1 += 1
        if c["gold"] in ("sensor_corruption", "unknown_unexplained") and pred != c["gold"]:
            ee_fp += 1

    mh_full = _eval_diag_suite(cases, use_contradictory=True)
    mh_nocontra = _eval_diag_suite(cases, use_contradictory=False)

    e6 = {
        "n": len(cases),
        "earliest_event": {
            "top1": f"{ee_t1}/{len(cases)}",
            "top1_acc": round(ee_t1 / len(cases), 4),
            "top3": f"{ee_t1}/{len(cases)} (single-output)",
            "false_positives": ee_fp,
            "abstention_capable": False,
        },
        "multi_hypothesis_ranking": mh_full,
    }
    e7 = {
        "n": len(cases),
        "without_contradictory": {k: v for k, v in mh_nocontra.items() if k != "rows"},
        "with_contradictory": {k: v for k, v in mh_full.items() if k != "rows"},
    }
    return e6, e7


# ---------------------------------------------------------------------------
# Experiment E8: Fixed Evidence Retrieval vs Next-Best Evidence Selection (EIG)
# ---------------------------------------------------------------------------
def run_e8_next_best_evidence() -> dict:
    """Start with partial telemetry (only target + speed + soc) on 11 thermal-cause cases.

    Compare adding 1 extra channel via:
      - Fixed order (`ambient_temp_c`, then `pack_voltage_v`, then `compressor_power_w`, ...)
      - EIG Next-Best Evidence (`recommend_next_evidence`)
    """
    cases = [c for c in _build_diagnostic_scenarios() if c["target"] == "battery_temp_c" and c["gold"] in (
        "high_charge_discharge_load", "cooling_system_abnormality", "cell_imbalance_internal_fault", "ambient_thermal_effect"
    )]
    fixed_order = ("ambient_temp_c", "pack_voltage_v", "compressor_power_w", "pack_current_a", "cell_voltage_spread_mv")

    init_t1 = 0
    fixed_1step_t1 = 0
    nbe_1step_t1 = 0
    fixed_ent_drop = []
    nbe_ent_drop = []
    fixed_steps_to_resolve = []
    nbe_steps_to_resolve = []

    for c in cases:
        full_ser = c["series"]
        base_keys = {"speed_kmh", "soc_pct", "battery_temp_c"}
        avail = [k for k in ("pack_current_a", "compressor_power_w", "cell_voltage_spread_mv", "ambient_temp_c", "pack_voltage_v") if k in full_ser]

        part_init = {k: full_ser[k] for k in base_keys if k in full_ser}
        rep0 = diagnose_deviation("battery_temp_c", part_init, c["s"], c["e"])
        h0 = shannon_entropy_bits([h.confidence for h in rep0.ranked_hypotheses])
        if rep0.top_hypothesis == c["gold"]:
            init_t1 += 1

        # Policy A: Fixed order retrieval (1 step + steps until top-1 == gold & confident)
        fix_ser = dict(part_init)
        fix_added = 0
        fix_resolved = len(avail)
        for idx, sig in enumerate(s for s in fixed_order if s in avail):
            fix_ser[sig] = full_ser[sig]
            fix_added += 1
            r_f = diagnose_deviation("battery_temp_c", fix_ser, c["s"], c["e"])
            if idx == 0:
                if r_f.top_hypothesis == c["gold"]:
                    fixed_1step_t1 += 1
                fixed_ent_drop.append(h0 - shannon_entropy_bits([h.confidence for h in r_f.ranked_hypotheses]))
            if r_f.top_hypothesis == c["gold"] and not r_f.ambiguous and fix_resolved == len(avail):
                fix_resolved = fix_added
        fixed_steps_to_resolve.append(fix_resolved)

        # Policy B: EIG Next-Best Evidence iterative selection
        nbe_ser = dict(part_init)
        rem = list(avail)
        nbe_resolved = len(avail)
        for step_i in range(len(avail)):
            cur_rep = diagnose_deviation("battery_temp_c", nbe_ser, c["s"], c["e"])
            nbe = recommend_next_evidence(cur_rep, available_unqueried=rem)
            pick = nbe.recommended_signal or (rem[0] if rem else None)
            if pick is None:
                break
            rem.remove(pick)
            nbe_ser[pick] = full_ser[pick]
            r_n = diagnose_deviation("battery_temp_c", nbe_ser, c["s"], c["e"])
            if step_i == 0:
                if r_n.top_hypothesis == c["gold"]:
                    nbe_1step_t1 += 1
                nbe_ent_drop.append(h0 - shannon_entropy_bits([h.confidence for h in r_n.ranked_hypotheses]))
            if r_n.top_hypothesis == c["gold"] and not r_n.ambiguous and nbe_resolved == len(avail):
                nbe_resolved = step_i + 1
        nbe_steps_to_resolve.append(nbe_resolved)

    n = len(cases)
    return {
        "n_cases": n,
        "initial_partial_top1": f"{init_t1}/{n}",
        "fixed_retrieval": {
            "after_1_signal_top1": f"{fixed_1step_t1}/{n}",
            "mean_entropy_reduction_bits_step1": round(statistics.fmean(fixed_ent_drop), 4) if fixed_ent_drop else 0.0,
            "mean_signals_to_resolve": round(statistics.fmean(fixed_steps_to_resolve), 2) if fixed_steps_to_resolve else 0.0,
        },
        "next_best_evidence_eig": {
            "after_1_signal_top1": f"{nbe_1step_t1}/{n}",
            "mean_entropy_reduction_bits_step1": round(statistics.fmean(nbe_ent_drop), 4) if nbe_ent_drop else 0.0,
            "mean_signals_to_resolve": round(statistics.fmean(nbe_steps_to_resolve), 2) if nbe_steps_to_resolve else 0.0,
        },
    }


# ---------------------------------------------------------------------------
# Experiment E9: Cross-Dataset External Evaluation (Renumics vs TUM vs Beihang)
# ---------------------------------------------------------------------------
def _eval_beihang(datasets_dir: Path) -> dict:
    p = datasets_dir / "beihang" / "beihang_real_faults_v1.json"
    if not p.exists():
        return {"skipped": f"missing {p}"}
    data = json.loads(p.read_text(encoding="utf-8"))
    split = data["vehicle_level_split"]
    vehicles = data["vehicles"]

    # Vehicle-level calibration strictly on calibration_normal_vins (GIS/0..4) — NEVER test VINs!
    cal_temps = []
    cal_spreads = []
    for vid in split["calibration_normal_vins"]:
        v = vehicles[vid]
        cal_temps.extend(x[1] for x in v["series"]["battery_temp_c"])
        cal_spreads.extend(x[1] for x in v["series"]["cell_voltage_spread_mv"])
    cal_info = {
        "calibration_vins": split["calibration_normal_vins"],
        "normal_temp_mean_c": round(statistics.fmean(cal_temps), 2),
        "normal_temp_max_c": round(max(cal_temps), 2),
        "normal_spread_max_mv": round(max(cal_spreads), 2),
    }

    per_vehicle = []
    # 1. Held-out real normal fleet vehicles (GIS/5..9)
    norm_ok = 0
    for vid in split["test_normal_vins"]:
        v = vehicles[vid]
        ser = {k: [(int(t), float(x)) for t, x in pts] for k, pts in v["series"].items()}
        ts = [t for t, _ in ser["battery_temp_c"]]
        da = assess_dual_axis("signal_daily_mean", ["battery_temp_c", "cell_voltage_spread_mv"], ser, ts[0], ts[-1])
        ok = (da.quad_state == HIGH_TRUST_NORMAL) and (not da.should_abstain)
        if ok:
            norm_ok += 1
        per_vehicle.append({
            "vehicle_id": vid, "group": "held_out_normal", "fault_code": "NORMAL",
            "quad_state": da.quad_state, "T": da.measurement_trust, "A": da.vehicle_abnormality,
            "abstain": da.should_abstain, "stats": v["stats"], "passed": ok,
        })

    # 2. Real disassembly-verified safety-fault vehicles (ISC, EA, TR, EL)
    fault_detected_high_trust = 0
    fault_diag_top3 = 0
    for vid in split["test_fault_vins"]:
        v = vehicles[vid]
        ser = {k: [(int(t), float(x)) for t, x in pts] for k, pts in v["series"].items()}
        ts = [t for t, _ in ser["cell_voltage_spread_mv"]]
        da = assess_dual_axis("signal_daily_mean", ["cell_voltage_spread_mv", "battery_temp_c"], ser, ts[0], ts[-1])
        diag_rep = diagnose_deviation("battery_temp_c", ser, ts[0], ts[-1])
        # Genuine safety fault must have high abnormality A >= 0.50 and NOT be suppressed as bad sensor!
        ok_fault = (da.vehicle_abnormality >= 0.50) and (not da.should_abstain)
        if ok_fault:
            fault_detected_high_trust += 1
        top3 = [h.hypothesis_id for h in diag_rep.ranked_hypotheses[:3]]
        if "cell_imbalance_internal_fault" in top3 or "high_charge_discharge_load" in top3:
            fault_diag_top3 += 1
        per_vehicle.append({
            "vehicle_id": vid, "group": "real_disassembly_fault", "fault_code": v["fault_code"],
            "quad_state": da.quad_state, "T": da.measurement_trust, "A": da.vehicle_abnormality,
            "abstain": da.should_abstain, "diag_top1": diag_rep.top_hypothesis, "diag_top3": top3,
            "stats": v["stats"], "passed": ok_fault,
        })

    # 3. Injected sensor corruption on the 5 held-out normal VINs (Kelvin unit mismatch & spike)
    sensor_caught = 0
    sensor_total = 0
    for idx, vid in enumerate(split["test_normal_vins"]):
        v = vehicles[vid]
        ser = {k: [(int(t), float(x)) for t, x in pts] for k, pts in v["series"].items()}
        ts = [t for t, _ in ser["battery_temp_c"]]
        # Kelvin mismatch
        s_k = dict(ser)
        s_k["battery_temp_c"] = [(t, round(x + 273.15, 2)) for t, x in ser["battery_temp_c"]]
        da_k = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], s_k, ts[0], ts[-1])
        sensor_total += 1
        ok_k = da_k.should_abstain and da_k.quad_state == LOW_TRUST_SENSOR_FAULT
        if ok_k:
            sensor_caught += 1
        # Spike corruption
        s_sp, _ = inject_fault(ser, "battery_temp_c", "spike", seed=300 + idx)
        da_sp = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], s_sp, ts[0], ts[-1])
        sensor_total += 1
        ok_sp = da_sp.should_abstain
        if ok_sp:
            sensor_caught += 1
        per_vehicle.append({
            "vehicle_id": f"{vid}_corrupt", "group": "injected_sensor_corruption", "fault_code": "SENSOR_CORRUPT",
            "kelvin_quad": da_k.quad_state, "spike_quad": da_sp.quad_state, "passed": ok_k and ok_sp,
        })

    return {
        "dataset": data["source"],
        "calibration": cal_info,
        "held_out_normal_accepted": f"{norm_ok}/{len(split['test_normal_vins'])}",
        "real_faults_detected_high_trust": f"{fault_detected_high_trust}/{len(split['test_fault_vins'])}",
        "real_faults_diag_top3": f"{fault_diag_top3}/{len(split['test_fault_vins'])}",
        "sensor_corruption_abstained": f"{sensor_caught}/{sensor_total}",
        "per_vehicle": per_vehicle,
    }


def _eval_tum(datasets_dir: Path) -> dict:
    p = datasets_dir / "tum_uds" / "tum_7ev_slices.json"
    if not p.exists():
        return {"skipped": f"missing {p}"}
    slices = json.loads(p.read_text(encoding="utf-8"))
    per_vehicle = []
    soc_clean = fault_ok = kelvin_ok = 0
    for k, v in sorted(slices.items()):
        ser = {s: [(int(t), float(val)) for t, val in pts] for s, pts in v["series"].items() if pts}
        s_ts, e_ts = int(v["window_start"]), int(v["window_end"])
        da_soc = assess_dual_axis("signal_daily_mean", ["soc_pct"], ser, s_ts, e_ts)
        if not da_soc.should_abstain:
            soc_clean += 1
        t_pts = ser["battery_temp_c"]
        t_s, t_e = t_pts[0][0], t_pts[-1][0]
        f_ser = {s: [(t, x) for t, x in pts if t_s <= t <= t_e] for s, pts in ser.items()}
        f_ser["battery_temp_c"] = [(t, round(32.0 + 46.0 * i / max(1, len(t_pts) - 1), 2)) for i, (t, _) in enumerate(t_pts)]
        f_ser["compressor_power_w"] = [(t, 2400.0) for t, _ in t_pts]
        da_f = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], f_ser, t_s, t_e)
        if da_f.quad_state == HIGH_TRUST_FAULT:
            fault_ok += 1
        c_ser = {s: [(t, x) for t, x in pts if t_s <= t <= t_e] for s, pts in ser.items()}
        c_ser["battery_temp_c"] = [(t, 298.15) for t, _ in t_pts]
        da_c = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], c_ser, t_s, t_e)
        if da_c.quad_state == LOW_TRUST_SENSOR_FAULT and da_c.should_abstain:
            kelvin_ok += 1
        per_vehicle.append({
            "vehicle_id": v["vehicle_id"], "model": v["vehicle_model"],
            "soc_quad": da_soc.quad_state, "soc_T": da_soc.measurement_trust,
            "fault_quad": da_f.quad_state, "fault_T": da_f.measurement_trust, "fault_A": da_f.vehicle_abnormality,
            "kelvin_quad": da_c.quad_state, "kelvin_T": da_c.measurement_trust,
        })
    n = len(slices)
    return {
        "dataset": "TUMFTM/electric-vehicle-uds-dataset (zenodo:17532823, CC BY 4.0)",
        "n_vehicles": n,
        "natural_soc_accepted": f"{soc_clean}/{n}",
        "genuine_fault_preserved": f"{fault_ok}/{n}",
        "kelvin_corruption_caught": f"{kelvin_ok}/{n}",
        "per_vehicle": per_vehicle,
    }


def _eval_renumics(datasets_dir: Path) -> dict:
    p = datasets_dir / "renumics" / "ev_multi_vehicle_slices.json"
    if not p.exists():
        return {"skipped": f"missing {p}"}
    slices = json.loads(p.read_text(encoding="utf-8"))
    per_session = []
    kelvin_ok = soc_ok = 0
    for sname, sdata in sorted(slices.items()):
        ser = {k: [(int(t), float(v)) for t, v in pts] for k, pts in sdata["series"].items() if pts}
        all_ts = [t for pts in ser.values() for t, _ in pts]
        s_ts, e_ts = min(all_ts), max(all_ts)
        da_k = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], ser, s_ts, e_ts)
        da_s = assess_dual_axis("signal_daily_mean", ["soc_pct"], ser, s_ts, e_ts)
        if da_k.should_abstain:
            kelvin_ok += 1
        if not da_s.should_abstain:
            soc_ok += 1
        per_session.append({
            "session": sname, "model": sdata["vehicle_model"], "op_state": da_s.operating_state.state,
            "kelvin_temp_quad": da_k.quad_state, "soc_quad": da_s.quad_state, "soc_T": da_s.measurement_trust,
        })
    n = len(slices)
    return {
        "dataset": "renumics/synthetic-vehicle-fleet-telemetry (CC-BY-SA-4.0)",
        "n_sessions": n,
        "models": sorted({v["vehicle_model"] for v in slices.values()}),
        "natural_kelvin_caught": f"{kelvin_ok}/{n}",
        "natural_soc_accepted": f"{soc_ok}/{n}",
        "per_session": per_session,
    }


def render_markdown(report: dict) -> str:
    e5 = report["e5_dual_axis_vs_qsig"]
    e6 = report["e6_earliest_vs_multihypothesis"]
    e7 = report["e7_contradictory_evidence_ablation"]
    e8 = report["e8_fixed_vs_next_best_evidence"]
    e9 = report["e9_cross_dataset_external"]

    lines = [
        "# EAVR Milestone 2 — Mandatory Experiments Report (E5–E9)",
        "",
        f"Generated: `{report['timestamp_utc']}`",
        "",
        "## Experiment E5 — Existing Q-SIG (Single-Axis) vs Dual-Axis Q-SIG",
        "",
        f"- **Dual-Axis 4-Regime Quad Exact Accuracy:** `{e5['dual_axis_quad_exact']}` (`{e5['dual_axis_quad_accuracy']*100:.1f}%`)",
        f"- **Normal Operating Regimes Accepted:** Single-Axis `{e5['normal_accepted']['single_axis']}` → Dual-Axis **`{e5['normal_accepted']['dual_axis']}`**",
        f"- **Genuine Corroborated Faults Preserved (NOT suppressed):** Single-Axis `{e5['genuine_fault_preserved']['single_axis']}` → Dual-Axis **`{e5['genuine_fault_preserved']['dual_axis']}`**",
        f"- **Sensor Corruption / Ambiguous Abstained:** Single-Axis `{e5['sensor_or_ambiguous_abstained']['single_axis']}` → Dual-Axis **`{e5['sensor_or_ambiguous_abstained']['dual_axis']}`**",
        "",
        "## Experiment E6 — Earliest-Event Diagnosis vs Multi-Hypothesis Ranking",
        "",
        "| Method | Top-1 | Top-3 | False Positives (on Sensor/Unknown) | Ambiguous/Abstained | Median Detection Delay |",
        "|---|---|---|---|---:|---:|",
        f"| `earliest_event` | `{e6['earliest_event']['top1']}` ({e6['earliest_event']['top1_acc']*100:.1f}%) | {e6['earliest_event']['top3']} | {e6['earliest_event']['false_positives']} | 0 (no abstention) | N/A |",
        f"| **`multi_hypothesis_ranking`** | **`{e6['multi_hypothesis_ranking']['top1']}` ({e6['multi_hypothesis_ranking']['top1_acc']*100:.1f}%)** | **`{e6['multi_hypothesis_ranking']['top3']}` ({e6['multi_hypothesis_ranking']['top3_acc']*100:.1f}%)** | **{e6['multi_hypothesis_ranking']['false_positives']}** | {e6['multi_hypothesis_ranking']['ambiguous_or_abstained']} | `{e6['multi_hypothesis_ranking']['median_detection_delay_s']} s` |",
        "",
        "## Experiment E7 — Without Contradictory Evidence vs With Contradictory Evidence",
        "",
        "| Configuration | Top-1 | Top-3 | False Positives | Mean Top-1/Top-2 Margin |",
        "|---|---|---|---:|---:|",
        f"| `without_contradictory` | `{e7['without_contradictory']['top1']}` ({e7['without_contradictory']['top1_acc']*100:.1f}%) | `{e7['without_contradictory']['top3']}` | {e7['without_contradictory']['false_positives']} | `{e7['without_contradictory']['mean_margin_top2']:.4f}` |",
        f"| **`with_contradictory`** | **`{e7['with_contradictory']['top1']}` ({e7['with_contradictory']['top1_acc']*100:.1f}%)** | **`{e7['with_contradictory']['top3']}`** | **{e7['with_contradictory']['false_positives']}** | **`{e7['with_contradictory']['mean_margin_top2']:.4f}`** |",
        "",
        "## Experiment E8 — Fixed Evidence Retrieval vs Next-Best Evidence (EIG)",
        "",
        f"- **Initial partial-telemetry Top-1 (before retrieval):** `{e8['initial_partial_top1']}`",
        "",
        "| Retrieval Policy | Top-1 After 1 Extra Signal | Mean Step-1 Entropy Drop (bits) | Mean Extra Signals to Resolve |",
        "|---|---:|---:|---:|",
        f"| `fixed_order` | `{e8['fixed_retrieval']['after_1_signal_top1']}` | `{e8['fixed_retrieval']['mean_entropy_reduction_bits_step1']:.4f}` | `{e8['fixed_retrieval']['mean_signals_to_resolve']}` |",
        f"| **`next_best_evidence_eig`** | **`{e8['next_best_evidence_eig']['after_1_signal_top1']}`** | **`{e8['next_best_evidence_eig']['mean_entropy_reduction_bits_step1']:.4f}`** | **`{e8['next_best_evidence_eig']['mean_signals_to_resolve']}`** |",
        "",
        "## Experiment E9 — Cross-Dataset External Evaluation (Renumics vs TUM 7-EV vs Beihang Real Faults)",
        "",
    ]
    rn = e9["renumics"]
    tum = e9["tum_7ev"]
    bh = e9["beihang"]
    if "skipped" not in rn:
        lines.append(
            f"- **Renumics (10 sessions / 5 EV models, synthetic):** Natural Kelvin temp defect caught **`{rn['natural_kelvin_caught']}`**, clean `soc_pct` accepted **`{rn['natural_soc_accepted']}`**."
        )
    if "skipped" not in tum:
        lines.append(
            f"- **TUM 7-EV UDS (2× VW ID.3 + 5× CUPRA Born, real):** Natural `soc_pct` accepted **`{tum['natural_soc_accepted']}`**, genuine corroborated thermal faults preserved **`{tum['genuine_fault_preserved']}`**, Kelvin corruption caught **`{tum['kelvin_corruption_caught']}`**."
        )
    if "skipped" not in bh:
        lines.extend([
            f"- **Beihang 515-EV Real Faults (VIN-level split: 5 cal normal `GIS/0..4`, 5 held-out normal `GIS/5..9`, 4 real disassembly-verified fault EVs `ISC`/`EA`/`TR`/`EL`):**",
            f"  - Held-out normal fleet VINs accepted (`HIGH_TRUST_NORMAL`): **`{bh['held_out_normal_accepted']}`**",
            f"  - Real disassembly-verified safety faults detected & preserved (NOT suppressed): **`{bh['real_faults_detected_high_trust']}`** (Top-3 diagnostic attribution: `{bh['real_faults_diag_top3']}`)",
            f"  - Injected sensor corruption on held-out normal VINs abstained: **`{bh['sensor_corruption_abstained']}`**",
            "",
            "### Beihang Per-Vehicle Results (Strict VIN-Level Held-Out Set)",
            "",
            "| Vehicle ID | Group | Fault Code | Quad State | Trust $T$ | Abnormality $A$ | Max Spread (mV) | Max Temp (°C) |",
            "|---|---|---|---|---:|---:|---:|---:|",
        ])
        for pv in bh["per_vehicle"]:
            if pv["group"] == "injected_sensor_corruption":
                continue
            st = pv["stats"]
            lines.append(
                f"| `{pv['vehicle_id']}` | `{pv['group']}` | `{pv['fault_code']}` | `{pv['quad_state']}` | "
                f"{pv['T']:.2f} | {pv['A']:.2f} | {st['max_spread_mv']:.1f} | {st['max_temp_c']:.1f} |"
            )
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datasets-dir", type=Path, default=DEFAULT_DATASETS_DIR)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--summary", type=Path, default=None)
    args = ap.parse_args(argv)

    e5 = run_e2_dual_axis()
    e6, e7 = run_e6_and_e7()
    e8 = run_e8_next_best_evidence()
    e9 = {
        "renumics": _eval_renumics(args.datasets_dir),
        "tum_7ev": _eval_tum(args.datasets_dir),
        "beihang": _eval_beihang(args.datasets_dir),
    }
    report = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "e5_dual_axis_vs_qsig": e5,
        "e6_earliest_vs_multihypothesis": e6,
        "e7_contradictory_evidence_ablation": e7,
        "e8_fixed_vs_next_best_evidence": e8,
        "e9_cross_dataset_external": e9,
    }
    md = render_markdown(report)
    print(md)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
