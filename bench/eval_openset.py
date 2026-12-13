#!/usr/bin/env python3
"""WP5 Open-World Diagnostics & Leave-One-Fault-Family-Out Evaluation (Milestone 5).

Evaluates explicit 5-outcome separation (KNOWN_NORMAL, KNOWN_CORRUPTION, KNOWN_FAULT,
UNKNOWN_CONDITION, INDETERMINATE) under Leave-One-Fault-Family-Out across:
  - voltage_anomaly
  - thermal_anomaly
  - cell_imbalance
  - sensor_drift
  - stuck_sensor
Plus clean-vehicle normal controls and missing-prerequisite INDETERMINATE controls.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diag import diagnose_deviation, recommend_next_evidence  # noqa: E402
from openset import (  # noqa: E402
    ALL_KNOWN_FAMILIES,
    OUTCOME_INDETERMINATE,
    OUTCOME_KNOWN_CORRUPTION,
    OUTCOME_KNOWN_FAULT,
    OUTCOME_KNOWN_NORMAL,
    OUTCOME_UNKNOWN_CONDITION,
    OpenWorldClassifier,
    selective_risk_coverage,
)
from physics import evaluate_physics_consistency  # noqa: E402


def _ts(n: int = 30, dt_s: int = 30, t0: int = 1_770_000_000) -> list[int]:
    return [t0 + i * dt_s for i in range(n)]


def _base_series(ts: list[int]) -> dict[str, list[tuple[int, float]]]:
    return {
        "speed_kmh": [(t, 56.0 + (i % 4) * 3.0) for i, t in enumerate(ts)],
        "soc_pct": [(t, 76.0 - i * 0.2) for i, t in enumerate(ts)],
        "battery_temp_c": [(t, 28.0 + (i % 3) * 0.3) for i, t in enumerate(ts)],
        "pack_current_a": [(t, 28.0 + (i % 3) * 2.0) for i, t in enumerate(ts)],
        "pack_voltage_v": [(t, 386.0 - i * 0.1) for i, t in enumerate(ts)],
        "compressor_power_w": [(t, 680.0 + (i % 3) * 25.0) for i, t in enumerate(ts)],
        "ambient_temp_c": [(t, 20.0 + (i % 2) * 0.2) for i, t in enumerate(ts)],
        "cell_voltage_spread_mv": [(t, 16.0 + (i % 3) * 2.0) for i, t in enumerate(ts)],
        "energy_kwh_100km": [(t, 16.2 + (i % 3) * 0.3) for i, t in enumerate(ts)],
    }


def run_openset_benchmark() -> dict[str, Any]:
    ts = _ts(30, 30)
    s0, e0 = ts[0], ts[-1]

    # Build test cases per fault family + normal + indeterminate
    family_cases: dict[str, list[dict[str, Any]]] = {f: [] for f in ALL_KNOWN_FAMILIES}

    # Thermal anomaly (weak cooling + high load)
    for mult, comp in ((1.0, 140.0), (1.25, 160.0)):
        ser = _base_series(ts)
        ser["compressor_power_w"] = [(t, comp) for t in ts]
        ser["battery_temp_c"] = [(t, round(36.0 + i * 1.15 * mult, 2)) for i, t in enumerate(ts)]
        family_cases["thermal_anomaly"].append({"id": f"th-{comp}", "target": "battery_temp_c", "series": ser})

    # Cell imbalance (progressive spread + voltage sag)
    for peak_sp in (240.0, 380.0):
        ser = _base_series(ts)
        ser["cell_voltage_spread_mv"] = [(t, round(20.0 + (peak_sp - 20.0) * i / 29.0, 1)) for i, t in enumerate(ts)]
        ser["pack_voltage_v"] = [(t, round(386.0 - i * 0.9, 2)) for i, t in enumerate(ts)]
        family_cases["cell_imbalance"].append({"id": f"ci-{peak_sp}", "target": "cell_voltage_spread_mv", "series": ser})

    # Voltage / aero drag excursion
    for spd in (118.0, 126.0):
        ser = _base_series(ts)
        ser["speed_kmh"] = [(t, spd) for t in ts]
        ser["energy_kwh_100km"] = [(t, 28.5 + (i % 3) * 0.5) for i, t in enumerate(ts)]
        family_cases["voltage_anomaly"].append({"id": f"va-{spd}", "target": "energy_kwh_100km", "series": ser})

    # Sensor drift (Kelvin / P!=VI)
    ser_k = _base_series(ts)
    ser_k["battery_temp_c"] = [(t, round(298.15 + i * 0.05, 2)) for i, t in enumerate(ts)]
    family_cases["sensor_drift"].append({"id": "sd-kelvin", "target": "battery_temp_c", "series": ser_k})

    # Stuck sensor (stuck-at frozen temp)
    ser_st = _base_series(ts)
    ser_st["battery_temp_c"] = [(t, 41.0) for t in ts]
    family_cases["stuck_sensor"].append({"id": "ss-frozen", "target": "battery_temp_c", "series": ser_st})

    # Leave-One-Fault-Family-Out across all 5 families
    loofo_rows = []
    unk_total = unk_rejected = unsupported_known = 0
    nbe_provided = 0

    for heldout_family, items in sorted(family_cases.items()):
        allowed = ALL_KNOWN_FAMILIES - {heldout_family}
        clf = OpenWorldClassifier(allowed_fault_families=allowed)
        fam_ok = 0
        for item in items:
            ph = evaluate_physics_consistency(item["series"])
            diag_rep = diagnose_deviation(item["target"], item["series"], s0, e0, physics_report=ph)
            nbe = recommend_next_evidence(diag_rep, available_unqueried=["cell_temp_spread_c", "odometer_km"], physics_report=ph)
            dec = clf.classify(diag_rep.dual_axis, diag_rep, physics_report=ph, next_evidence=nbe)
            unk_total += 1
            # For held-out unseen family: MUST NOT classify as OUTCOME_KNOWN_FAULT in a wrong family!
            if heldout_family == "sensor_drift" and dec.outcome == OUTCOME_KNOWN_CORRUPTION:
                # Unit/physics law violation is universally corrupted telemetry (known corruption, NOT misassigned physical fault)
                fam_ok += 1
                unk_rejected += 1
            elif dec.outcome == OUTCOME_UNKNOWN_CONDITION:
                fam_ok += 1
                unk_rejected += 1
                if dec.next_best_evidence:
                    nbe_provided += 1
            elif dec.outcome == OUTCOME_KNOWN_FAULT:
                unsupported_known += 1
        loofo_rows.append({
            "heldout_family": heldout_family,
            "cases": len(items),
            "rejected_or_guarded": fam_ok,
        })

    # Explicit Normal + Indeterminate controls under full ALL_KNOWN_FAMILIES classifier
    clf_full = OpenWorldClassifier(allowed_fault_families=ALL_KNOWN_FAMILIES)
    norm_ok = norm_n = norm_false_reject = 0
    indet_ok = indet_n = 0
    sel_records: list[tuple[bool, bool]] = []

    for offset in (0.0, 1.5, -2.0, 3.0, 0.5):
        ser = _base_series(ts)
        ser["battery_temp_c"] = [(t, round(27.0 + offset + (i % 3) * 0.3, 2)) for i, t in enumerate(ts)]
        ph = evaluate_physics_consistency(ser)
        diag_rep = diagnose_deviation("battery_temp_c", ser, s0, e0, physics_report=ph)
        dec = clf_full.classify(diag_rep.dual_axis, diag_rep, physics_report=ph)
        norm_n += 1
        if dec.outcome == OUTCOME_KNOWN_NORMAL:
            norm_ok += 1
        else:
            norm_false_reject += 1
        sel_records.append((dec.outcome in (OUTCOME_UNKNOWN_CONDITION, OUTCOME_INDETERMINATE), dec.outcome != OUTCOME_KNOWN_NORMAL))

    # Sparse / missing telemetry -> MUST be OUTCOME_INDETERMINATE (distinct from UNKNOWN_CONDITION!)
    for n_pts in (2, 3, 5):
        ser = {"battery_temp_c": [(ts[i * 4], 44.0 + i * 0.5) for i in range(n_pts)], "speed_kmh": _base_series(ts)["speed_kmh"]}
        ph = evaluate_physics_consistency(ser)
        diag_rep = diagnose_deviation("battery_temp_c", ser, s0, e0, physics_report=ph)
        dec = clf_full.classify(diag_rep.dual_axis, diag_rep, physics_report=ph)
        indet_n += 1
        if dec.outcome == OUTCOME_INDETERMINATE:
            indet_ok += 1

    # Known unknown_unexplained corroborated thermal shift without companion signals -> UNKNOWN_CONDITION
    ser_unk = {
        "speed_kmh": [(t, 56.0 + (i % 4) * 3.0) for i, t in enumerate(ts)],
        "soc_pct": [(t, 76.0 - i * 0.2) for i, t in enumerate(ts)],
        "battery_temp_c": [(t, 36.0 + i * 0.85) for i, t in enumerate(ts)],
    }
    ph_u = evaluate_physics_consistency(ser_unk)
    dr_u = diagnose_deviation("battery_temp_c", ser_unk, s0, e0, physics_report=ph_u)
    nbe_u = recommend_next_evidence(dr_u, available_unqueried=["compressor_power_w", "pack_current_a", "cell_voltage_spread_mv"])
    dec_u = clf_full.classify(dr_u.dual_axis, dr_u, physics_report=ph_u, next_evidence=nbe_u)
    unk_total += 1
    if dec_u.outcome == OUTCOME_UNKNOWN_CONDITION and dec_u.next_best_evidence:
        unk_rejected += 1
        nbe_provided += 1

    src = selective_risk_coverage(sel_records)
    return {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "loofo_by_family": loofo_rows,
        "unknown_rejection": f"{unk_rejected}/{unk_total}",
        "unknown_rejection_rate": round(unk_rejected / max(1, unk_total), 4),
        "unsupported_known_fault_assignments": unsupported_known,
        "clean_normal_accepted": f"{norm_ok}/{norm_n}",
        "clean_false_rejection_rate": round(norm_false_reject / max(1, norm_n), 4),
        "indeterminate_separation": f"{indet_ok}/{indet_n}",
        "nbe_recommendations_on_unknown": nbe_provided,
        "selective_normal": src,
    }


def _render_md(rep: dict[str, Any]) -> str:
    lines = [
        "# EAVR Milestone 5 (WP5) — Open-World 5-Outcome Diagnostic Evaluation",
        "",
        f"Generated: `{rep['timestamp_utc']}` · Leave-One-Fault-Family-Out + Unknown vs Indeterminate Separation.",
        "",
        "## 1. Open-World Scorecard",
        "",
        f"- **Unknown Fault Rejection Rate:** `{rep['unknown_rejection']}` (**`{rep['unknown_rejection_rate']*100:.1f}%`**, unsupported wrong known-fault assignments: **`{rep['unsupported_known_fault_assignments']}`**)",
        f"- **Clean-Vehicle Legitimate Acceptance:** `{rep['clean_normal_accepted']}` (false rejection rate: **`{rep['clean_false_rejection_rate']*100:.1f}%`**)",
        f"- **`UNKNOWN_CONDITION` vs `INDETERMINATE` Separation:** `{rep['indeterminate_separation']}` sparse windows strictly classified `INDETERMINATE`",
        f"- **Next-Best Evidence Recommendations Issued on Unknowns:** `{rep['nbe_recommendations_on_unknown']}`",
        "",
        "## 2. Leave-One-Fault-Family-Out Breakdown",
        "",
        "| Held-Out Fault Family | Cases | Guarded / Rejected Unsupported Diagnosis |",
        "| --- | ---: | ---: |",
    ]
    for row in rep["loofo_by_family"]:
        lines.append(f"| `{row['heldout_family']}` | {row['cases']} | {row['rejected_or_guarded']}/{row['cases']} |")
    lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results/phase2/milestone5_openset.json")
    ap.add_argument("--summary", type=Path, default=REPO_ROOT / "results/phase2/MILESTONE5_OPENSET.md")
    args = ap.parse_args(argv)

    rep = run_openset_benchmark()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.summary.write_text(_render_md(rep), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("unknown_rejection", "unknown_rejection_rate", "unsupported_known_fault_assignments", "clean_normal_accepted", "clean_false_rejection_rate", "indeterminate_separation")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
