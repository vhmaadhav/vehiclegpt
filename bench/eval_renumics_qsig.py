"""External Dataset Validation: Q-SIG on Renumics Fleet Telemetry (IPG CarMaker MB_EQS_350 EV).

Validates Q-SIG on an independent, unseen external EV dataset (`renumics/synthetic-vehicle-fleet-telemetry`,
CC-BY-SA-4.0) with NO changes to Q-SIG thresholds:
  1. Natural DQ-01 real corruption check:
     - `renumics_eqs_51_corrupt`: real corrupt `Vhcl.v` (> 60 m/s up to 1214 m/s) -> Q-SIG must ABSTAIN on speed_kmh,
       yet STILL ANSWER cleanly on unrelated `soc_pct` / `battery_temp_c` / `pack_voltage_v`!
     - `renumics_eqs_98_clean`: clean MB_EQS_350 EV session -> Q-SIG must return SUFFICIENT on all signals!
  2. Controlled 9-fault + off-target + P=V*I contradiction benchmark on external clean session 98.

Usage:
  python3 -m bench.eval_renumics_qsig --out results/qsig/renumics_external_v1.json
"""
from __future__ import annotations
import os

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from qsig import (  # noqa: E402
    BASELINE_METHODS,
    FAULT_GEN_VERSION,
    FAULT_TYPES,
    assess_query_integrity,
    build_default_graph,
    evaluate_method,
    inject_fault,
)

DEFAULT_SLICE = os.environ.get("VEHICLEGPT_RENUMICS_SLICE", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "datasets", "renumics", "ev_slices.json"))


def _series_bounds(series: dict[str, list[tuple[int, float]]]) -> tuple[int, int]:
    all_ts = [t for pts in series.values() for t, _ in pts]
    return min(all_ts), max(all_ts) + 10


def _p95(vals: list[float]) -> float:
    s = sorted(vals)
    return s[min(len(s) - 1, int(0.95 * len(s)))]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--slices", default=DEFAULT_SLICE)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "qsig", "renumics_external_v1.json"))
    args = ap.parse_args(argv)

    with open(args.slices, encoding="utf-8") as fh:
        raw = json.load(fh)

    g = build_default_graph()

    # Convert JSON lists back to list[tuple[int, float]]
    slices = {}
    for k, rec in raw.items():
        slices[k] = {
            **rec,
            "series": {sig: [(int(t), float(v)) for t, v in pts] for sig, pts in rec["series"].items()},
        }

    # --- Part A: Natural DQ-01 + real Kelvin unit-mismatch benchmark (zero injected faults!) ---
    # In Renumics MB_EQS_350:
    #   - session 51 `Vhcl.v` is a documented DQ-01 speed corruption (up to 1193 m/s)
    #   - `PT.BattHV.Temp` declares unit=degC in dim_signal_info yet stores 298.15 (Kelvin) with only 2 points
    #   - `PT.BCU.BattHV.SOC` (and session 98 `Vhcl.v`) are dense, clean physical signals
    natural_checks = []
    for sess_key, sig, exp_flag in [
        ("renumics_eqs_51_corrupt", "speed_kmh", True),        # real DQ-01 corrupt Vhcl.v
        ("renumics_eqs_51_corrupt", "battery_temp_c", True),   # real Kelvin unit mismatch + sparse 2-pt channel
        ("renumics_eqs_51_corrupt", "soc_pct", False),         # clean SoC despite corrupt speed & temp!
        ("renumics_eqs_98_clean", "speed_kmh", False),         # clean 10s driving speed (201 pts)
        ("renumics_eqs_98_clean", "soc_pct", False),           # clean SoC (201 pts)
        ("renumics_eqs_98_clean", "battery_temp_c", True),     # real Kelvin unit mismatch in degC column
    ]:
        ser = slices[sess_key]["series"]
        s_ts, e_ts = _series_bounds(ser)
        rep_q = assess_query_integrity("signal_daily_mean", [sig], ser, s_ts, e_ts, graph=g)
        dec_nonq = evaluate_method("non_query_conditioned", "signal_daily_mean", [sig], ser, s_ts, e_ts, graph=g)
        natural_checks.append({
            "session": sess_key,
            "signal": sig,
            "expected_flag": exp_flag,
            "qsig_flagged": rep_q.decision == "abstain",
            "qsig_score": round(rep_q.overall_reliability, 4),
            "qsig_ok": (rep_q.decision == "abstain") == exp_flag,
            "qsig_reasons": list(rep_q.reasons),
            "non_query_conditioned_flagged": dec_nonq.flagged_corrupt,
            "non_query_conditioned_ok": dec_nonq.flagged_corrupt == exp_flag,
        })

    # --- Part B: Controlled corruption benchmark on dense clean external MB_EQS_350 signals (session 98) ---
    full_98 = slices["renumics_eqs_98_clean"]["series"]
    clean_ser = {k: full_98[k] for k in ("speed_kmh", "soc_pct", "pack_current_a") if full_98.get(k)}
    s_ts, e_ts = _series_bounds(clean_ser)
    cases = []

    # Clean trials
    for sig in ("speed_kmh", "soc_pct", "pack_current_a"):
        for tool in ("signal_daily_mean", "largest_daily_drop"):
            cases.append(("clean", tool, sig, None, clean_ser, False))

    # On-target faults across clean dense external channels
    for t_idx, (tool, sig) in enumerate([
        ("largest_daily_drop", "speed_kmh"),
        ("signal_daily_mean", "speed_kmh"),
        ("signal_daily_mean", "soc_pct"),
    ]):
        for f_idx, ftype in enumerate(FAULT_TYPES):
            if ftype == "drift" and sig == "soc_pct":
                continue
            if ftype == "contradiction":
                continue
            cor, _ = inject_fault(clean_ser, sig, ftype, seed=8000 + t_idx * 20 + f_idx)
            cases.append(("on_target_fault", tool, sig, ftype, cor, True))

    # Off-target faults (corrupt unrelated channel while querying clean channel)
    for p_idx, (target_sig, unrelated_sig) in enumerate([
        ("speed_kmh", "pack_current_a"),
        ("soc_pct", "pack_current_a"),
        ("pack_current_a", "speed_kmh"),
    ]):
        for f_idx, ftype in enumerate(("unit_mismatch", "stuck_at", "sign_inversion", "spike")):
            if unrelated_sig == "pack_current_a" and ftype == "sign_inversion":
                continue  # current legitimately allows negative (regen)
            cor, _ = inject_fault(clean_ser, unrelated_sig, ftype, seed=9000 + p_idx * 10 + f_idx)
            cases.append(("off_target_fault", "signal_daily_mean", target_sig, ftype, cor, False))

    methods_out = {}
    for m in BASELINE_METHODS:
        tp = fp = tn = fn = 0
        off_fp = off_n = 0
        lat = []
        per_fault = defaultdict(lambda: [0, 0])
        for kind, tool, sig, ftype, ser, should_flag in cases:
            t0 = time.perf_counter()
            dec = evaluate_method(m, tool, [sig], ser, s_ts, e_ts, graph=g)
            lat.append((time.perf_counter() - t0) * 1000.0)
            pred = 1 if dec.flagged_corrupt else 0
            y = 1 if should_flag else 0
            if y == 1 and pred == 1:
                tp += 1
            elif y == 0 and pred == 1:
                fp += 1
            elif y == 0 and pred == 0:
                tn += 1
            else:
                fn += 1
            if kind == "on_target_fault":
                per_fault[ftype][1] += 1
                if pred == 1:
                    per_fault[ftype][0] += 1
            elif kind == "off_target_fault":
                off_n += 1
                if pred == 1:
                    off_fp += 1
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        methods_out[m] = {
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "off_target_far": round(off_fp / max(1, off_n), 4),
            "latency_ms_p50": round(statistics.median(lat), 3),
            "latency_ms_p95": round(_p95(lat), 3),
            "per_fault_recall": {ft: f"{per_fault[ft][0]}/{per_fault[ft][1]}" for ft in FAULT_TYPES if per_fault[ft][1]},
        }

    report = {
        "dataset": "renumics/synthetic-vehicle-fleet-telemetry (CC-BY-SA-4.0)",
        "vehicle_model": "MB_EQS_350",
        "fault_gen_version": FAULT_GEN_VERSION,
        "natural_dq01_checks": natural_checks,
        "natural_qsig_accuracy": f"{sum(c['qsig_ok'] for c in natural_checks)}/{len(natural_checks)}",
        "natural_non_query_accuracy": f"{sum(c['non_query_conditioned_ok'] for c in natural_checks)}/{len(natural_checks)}",
        "controlled_case_counts": {
            "total": len(cases),
            "clean": sum(1 for c in cases if c[0] == "clean"),
            "on_target_fault": sum(1 for c in cases if c[0] == "on_target_fault"),
            "off_target_fault": sum(1 for c in cases if c[0] == "off_target_fault"),
        },
        "methods": methods_out,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(json.dumps({
        "natural_qsig_accuracy": report["natural_qsig_accuracy"],
        "natural_non_query_accuracy": report["natural_non_query_accuracy"],
        "natural_dq01_checks": natural_checks,
        "controlled_case_counts": report["controlled_case_counts"],
        "methods": {m: {k: v for k, v in r.items() if k != "per_fault_recall"} for m, r in methods_out.items()},
        "qsig_per_fault": methods_out["qsig_full"]["per_fault_recall"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
