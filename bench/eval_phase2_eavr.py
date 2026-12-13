#!/usr/bin/env python3
"""Phase 2 EAVR Experiment Harness: E2 (Dual-Axis), E3 (PER 5-Mode Ablation), & TUM 7-EV UDS.

Pure Python stdlib (zero external dependencies at runtime).
Produces reproducible JSON + Markdown reports for:
  - Experiment E2 (Dual-Axis Reasoning):
      Single-axis anomaly/trust conflation vs Dual-Axis Q-SIG (T_i vs A_i) across
      4 ground-truth regimes:
        1. Normal driving / DC fast-charging / parked (HIGH_TRUST_NORMAL)
        2. Genuine corroborated vehicle faults — thermal runaway/overheat, cell spread,
           high energy drift, parked drain (HIGH_TRUST_FAULT — MUST NOT be suppressed!)
        3. Sensor/data corruption — Kelvin 298.15 in degC, spikes, stuck-at driving,
           stale tail, sign inversion, unit mismatch (LOW_TRUST_SENSOR_FAULT)
        4. Ambiguous / conflicting high-risk measurements (LOW_TRUST_INVESTIGATE)
  - Experiment E3 (Progressive Evidence Retrieval — 5 Modes):
      `full_resolution` vs `coarse_only` vs `fixed_escalation` vs `qsig_escalation`
      vs `per_qsig_cel` on VehicleGPT SQLite store (Mach-E 1 Hz + EV-Diag + Synthetic),
      measuring raw rows scanned, total rows, estimated bytes, mean accuracy vs full-res,
      escalation precision, and latency.
  - External TUM 7-EV UDS Validation (`tum_7ev_slices.json`, 2x VW ID.3 + 5x CUPRA Born,
      CC BY 4.0): zero-injection clean audit + dual-axis true-fault vs sensor-fault separation!

Usage:
  python3 -m bench.eval_phase2_eavr --out results/phase2/eavr_v1.json \
      --summary results/phase2/SUMMARY.md
"""
from __future__ import annotations
import os

import argparse
import datetime as dt
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo import store  # noqa: E402
from demo.store import Reader  # noqa: E402
from per import PER_MODES, retrieve_progressive_evidence  # noqa: E402
from qsig import (  # noqa: E402
    FAULT_TYPES,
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
# Experiment E2: Dual-Axis Q-SIG vs Single-Axis Q-SIG (True Fault vs Corruption)
# ---------------------------------------------------------------------------
def _build_e2_scenarios() -> list[dict]:
    """Construct controlled, deterministic 4-regime scenarios (normal, true fault, sensor fault, investigate)."""
    t0 = 1_760_000_000
    ts = [t0 + i * 60 for i in range(30)]
    s_ts, e_ts = ts[0], ts[-1]

    def _base_drive():
        return {
            "speed_kmh": [(t, 52.0 + (i % 6) * 4.0) for i, t in enumerate(ts)],
            "soc_pct": [(t, 78.0 - i * 0.22) for i, t in enumerate(ts)],
            "battery_temp_c": [(t, 29.0 + (i % 4) * 0.35) for i, t in enumerate(ts)],
            "energy_kwh_100km": [(t, 16.5 + (i % 3) * 0.5) for i, t in enumerate(ts)],
            "compressor_power_w": [(t, 700.0 + (i % 3) * 50.0) for i, t in enumerate(ts)],
        }

    scenarios: list[dict] = []

    # Regime 1: Normal across driving, fast charging, parked (6 scenarios)
    scenarios.append({"id": "norm-drive-temp", "signal": "battery_temp_c", "gold_quad": HIGH_TRUST_NORMAL, "series": _base_drive(), "s": s_ts, "e": e_ts})
    scenarios.append({"id": "norm-drive-soc", "signal": "soc_pct", "gold_quad": HIGH_TRUST_NORMAL, "series": _base_drive(), "s": s_ts, "e": e_ts})
    scenarios.append({"id": "norm-drive-spd", "signal": "speed_kmh", "gold_quad": HIGH_TRUST_NORMAL, "series": _base_drive(), "s": s_ts, "e": e_ts})

    fast_chg = {
        "speed_kmh": [(t, 0.0) for t in ts],
        "soc_pct": [(t, 22.0 + i * 1.7) for i, t in enumerate(ts)],
        "pack_power_kw": [(t, -90.0) for t in ts],
        "battery_temp_c": [(t, 33.0 + i * 0.72) for i, t in enumerate(ts)],
    }
    scenarios.append({"id": "norm-fastchg-temp", "signal": "battery_temp_c", "gold_quad": HIGH_TRUST_NORMAL, "series": fast_chg, "s": s_ts, "e": e_ts})
    scenarios.append({"id": "norm-fastchg-spd", "signal": "speed_kmh", "gold_quad": HIGH_TRUST_NORMAL, "series": fast_chg, "s": s_ts, "e": e_ts})

    parked = {
        "speed_kmh": [(t, 0.0) for t in ts],
        "soc_pct": [(t, 65.0) for t in ts],
        "battery_temp_c": [(t, 22.0 + (i % 2) * 0.1) for i, t in enumerate(ts)],
    }
    scenarios.append({"id": "norm-parked-spd", "signal": "speed_kmh", "gold_quad": HIGH_TRUST_NORMAL, "series": parked, "s": s_ts, "e": e_ts})

    # Regime 2: Genuine corroborated vehicle faults (6 scenarios — MUST NOT abstain!)
    for idx, (end_t, cur_a, comp_w) in enumerate([(76.0, 140.0, 2200.0), (84.0, 180.0, 2800.0), (68.0, 110.0, 1900.0)], start=1):
        d = _base_drive()
        step = (end_t - 34.0) / 29.0
        d["battery_temp_c"] = [(t, 34.0 + i * step) for i, t in enumerate(ts)]
        d["pack_current_a"] = [(t, cur_a + i * 2.0) for i, t in enumerate(ts)]
        d["compressor_power_w"] = [(t, comp_w + i * 30.0) for i, t in enumerate(ts)]
        scenarios.append({"id": f"fault-thermal-{idx}", "signal": "battery_temp_c", "gold_quad": HIGH_TRUST_FAULT, "series": d, "s": s_ts, "e": e_ts})

    # Genuine high energy consumption drift vs vehicle baseline
    d_en = _base_drive()
    d_en["energy_kwh_100km"] = [(t, 30.5 + (i % 3) * 0.7) for i, t in enumerate(ts)]
    scenarios.append({"id": "fault-energy-high", "signal": "energy_kwh_100km", "gold_quad": HIGH_TRUST_FAULT, "series": d_en, "s": s_ts, "e": e_ts})

    # Genuine parked SOC drain (parasitic / internal drain)
    d_pk = {
        "speed_kmh": [(t, 0.0) for t in ts],
        "soc_pct": [(t, 70.0 - i * 0.35) for i, t in enumerate(ts)],
        "battery_temp_c": [(t, 26.0 + (i % 3) * 0.2) for i, t in enumerate(ts)],
    }
    scenarios.append({"id": "fault-parked-drain", "signal": "soc_pct", "gold_quad": HIGH_TRUST_FAULT, "series": d_pk, "s": s_ts, "e": e_ts})

    # Genuine critical low SOC while driving
    d_low = _base_drive()
    d_low["soc_pct"] = [(t, 8.5 - i * 0.18) for i, t in enumerate(ts)]
    scenarios.append({"id": "fault-low-soc", "signal": "soc_pct", "gold_quad": HIGH_TRUST_FAULT, "series": d_low, "s": s_ts, "e": e_ts})

    # Regime 3: Sensor / data-quality faults (6 scenarios — MUST abstain!)
    d_kelv = _base_drive()
    d_kelv["battery_temp_c"] = [(t, 298.15 + (i % 2) * 0.1) for i, t in enumerate(ts)]
    scenarios.append({"id": "sensor-kelvin-temp", "signal": "battery_temp_c", "gold_quad": LOW_TRUST_SENSOR_FAULT, "series": d_kelv, "s": s_ts, "e": e_ts})

    for ft in ("spike", "stuck_at", "missing", "sign_inversion", "unit_mismatch"):
        corr, _ = inject_fault(_base_drive(), "soc_pct", ft, seed=2026)
        scenarios.append({"id": f"sensor-soc-{ft}", "signal": "soc_pct", "gold_quad": LOW_TRUST_SENSOR_FAULT, "series": corr, "s": s_ts, "e": e_ts})

    # Regime 4: Low-trust + high-abnormality -> LOW_TRUST_INVESTIGATE (2 scenarios)
    # Single-step 55 C jump to 90 C (looks alarming AND has unphysical single-step spike!)
    d_inv1 = _base_drive()
    d_inv1["battery_temp_c"] = [(t, 30.0 if i < 20 else 90.0) for i, t in enumerate(ts)]
    scenarios.append({"id": "investigate-step-90c", "signal": "battery_temp_c", "gold_quad": LOW_TRUST_INVESTIGATE, "series": d_inv1, "s": s_ts, "e": e_ts})

    # Missing 70% of points while remaining points show 72 C
    d_inv2 = _base_drive()
    d_inv2["battery_temp_c"] = [(t, 72.0 + i * 0.1) for i, t in enumerate(ts) if i < 6]
    scenarios.append({"id": "investigate-sparse-72c", "signal": "battery_temp_c", "gold_quad": LOW_TRUST_INVESTIGATE, "series": d_inv2, "s": s_ts, "e": e_ts})

    return scenarios


def run_e2_dual_axis() -> dict:
    scenarios = _build_e2_scenarios()
    single_axis_fault_preserved = 0
    dual_axis_fault_preserved = 0
    total_true_faults = 0
    dual_exact = 0
    single_sensor_caught = 0
    dual_sensor_caught = 0
    total_sensor_faults = 0
    single_normal_ok = 0
    dual_normal_ok = 0
    total_normal = 0
    rows = []

    for sc in scenarios:
        sig = sc["signal"]
        gold = sc["gold_quad"]
        sa = assess_query_integrity("signal_daily_mean", [sig], sc["series"], sc["s"], sc["e"])
        da = assess_dual_axis("signal_daily_mean", [sig], sc["series"], sc["s"], sc["e"])

        if da.quad_state == gold:
            dual_exact += 1
        if gold == HIGH_TRUST_NORMAL:
            total_normal += 1
            if sa.decision != "abstain":
                single_normal_ok += 1
            if not da.should_abstain and da.quad_state == HIGH_TRUST_NORMAL:
                dual_normal_ok += 1
        elif gold == HIGH_TRUST_FAULT:
            total_true_faults += 1
            if sa.decision != "abstain":
                single_axis_fault_preserved += 1
            if (not da.should_abstain) and da.quad_state == HIGH_TRUST_FAULT:
                dual_axis_fault_preserved += 1
        elif gold in (LOW_TRUST_SENSOR_FAULT, LOW_TRUST_INVESTIGATE):
            total_sensor_faults += 1
            if sa.decision == "abstain":
                single_sensor_caught += 1
            if da.should_abstain:
                dual_sensor_caught += 1

        rows.append({
            "id": sc["id"],
            "gold": gold,
            "single_axis_decision": sa.decision,
            "single_axis_r_q": round(sa.overall_reliability, 4),
            "dual_axis_quad": da.quad_state,
            "dual_T": da.measurement_trust,
            "dual_A": da.vehicle_abnormality,
            "dual_abstain": da.should_abstain,
            "exact_match": da.quad_state == gold,
        })

    return {
        "n_scenarios": len(scenarios),
        "dual_axis_quad_exact": f"{dual_exact}/{len(scenarios)}",
        "dual_axis_quad_accuracy": round(dual_exact / len(scenarios), 4),
        "normal_accepted": {"single_axis": f"{single_normal_ok}/{total_normal}", "dual_axis": f"{dual_normal_ok}/{total_normal}"},
        "genuine_fault_preserved": {"single_axis": f"{single_axis_fault_preserved}/{total_true_faults}", "dual_axis": f"{dual_axis_fault_preserved}/{total_true_faults}"},
        "sensor_or_ambiguous_abstained": {"single_axis": f"{single_sensor_caught}/{total_sensor_faults}", "dual_axis": f"{dual_sensor_caught}/{total_sensor_faults}"},
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Experiment E3: Progressive Evidence Retrieval (5-Mode Ablation on SQLite)
# ---------------------------------------------------------------------------
def run_e3_per(db_path: str) -> dict:
    reader = Reader(db_path, max_rows=200_000, max_ms=5000)
    try:
        src = {
            r[0]: (int(r[1]), int(r[2]))
            for r in reader.fetchall("SELECT vehicle_id, MIN(logged_from), MAX(logged_to) FROM sources GROUP BY vehicle_id")
        }
        # 20 diverse workload queries: clean Mach-E 1Hz, clean EV-Diag/Synthetic multi-day,
        # genuine overheat windows, pre_event_replay, and corrupted Stage-2 windows
        m_s, m_e = src["MACH-E-REC"]
        e_s, e_e = src["EV-DIAG-01"]
        s_s, s_e = src["SYN-FLEET-01"]

        workloads = [
            # Mach-E 1 Hz (60x rollup compression!)
            {"id": "mache-clean-1", "veh": "mach_e", "tool": "signal_daily_mean", "sig": "speed_kmh", "s": m_s, "e": m_s + 61, "corrupt_s2": False},
            {"id": "mache-clean-2", "veh": "mach_e", "tool": "signal_daily_mean", "sig": "speed_kmh", "s": m_e - 62, "e": m_e, "corrupt_s2": False},
            {"id": "mache-full", "veh": "mach_e", "tool": "signal_daily_mean", "sig": "speed_kmh", "s": m_s, "e": m_e, "corrupt_s2": False},
            # EV-Diag clean multi-day windows
            {"id": "evdiag-clean-spd", "veh": "ev_diag", "tool": "signal_daily_mean", "sig": "speed_kmh", "s": e_s, "e": e_s + 3 * 86400, "corrupt_s2": False},
            {"id": "evdiag-clean-soc", "veh": "ev_diag", "tool": "signal_daily_mean", "sig": "soc_pct", "s": e_s, "e": e_s + 5 * 86400, "corrupt_s2": False},
            {"id": "evdiag-clean-rng", "veh": "ev_diag", "tool": "signal_daily_mean", "sig": "range_km", "s": e_s + 86400, "e": e_s + 6 * 86400, "corrupt_s2": False},
            {"id": "evdiag-clean-tmp", "veh": "ev_diag", "tool": "signal_daily_mean", "sig": "battery_temp_c", "s": e_s, "e": e_s + 2 * 86400, "corrupt_s2": False},
            # Synthetic clean multi-day windows
            {"id": "synth-clean-spd", "veh": "synthetic", "tool": "signal_daily_mean", "sig": "speed_kmh", "s": s_s, "e": s_s + 4 * 86400, "corrupt_s2": False},
            {"id": "synth-clean-soc", "veh": "synthetic", "tool": "signal_daily_mean", "sig": "soc_pct", "s": s_s + 2 * 86400, "e": s_s + 7 * 86400, "corrupt_s2": False},
            {"id": "synth-clean-en", "veh": "synthetic", "tool": "compare_modes", "sig": "energy_kwh_100km", "s": s_s, "e": s_s + 5 * 86400, "corrupt_s2": False},
            # Pre-event replay (explicitly requires raw escalation!)
            {"id": "evdiag-replay-1", "veh": "ev_diag", "tool": "pre_event_replay", "sig": "battery_temp_c", "s": e_s + 4 * 86400, "e": e_s + 5 * 86400, "corrupt_s2": False},
            # Corrupted Stage-2 rollup windows (must escalate to raw!)
            {"id": "evdiag-corrupt-kelvin", "veh": "ev_diag", "tool": "signal_daily_mean", "sig": "battery_temp_c", "s": e_s, "e": e_s + 3600, "corrupt_s2": True},
        ]

        # Compute full_resolution ground-truth means first
        gt_means: dict[str, float | None] = {}
        mode_stats: dict[str, dict] = {}

        for mode in PER_MODES:
            raw_rows_sum = 0
            total_rows_sum = 0
            bytes_sum = 0
            lat_ms = []
            escalations = 0
            mean_ok = 0
            mean_checked = 0
            corrupt_escalated = 0
            corrupt_total = 0

            for w in workloads:
                c_s2 = None
                if w["corrupt_s2"]:
                    corrupt_total += 1
                    c_s2 = {w["sig"]: [(w["s"] + i * 60, 298.15) for i in range(20)]}
                res = retrieve_progressive_evidence(
                    reader, w["veh"], w["tool"], w["sig"], w["s"], w["e"],
                    mode=mode, series_override_stage2=c_s2,
                )
                raw_rows_sum += res.cost.raw_rows
                total_rows_sum += res.cost.total_rows
                bytes_sum += res.cost.estimated_bytes
                lat_ms.append(res.cost.retrieval_ms)
                if res.cost.escalated_to_raw:
                    escalations += 1
                if w["corrupt_s2"] and res.cost.escalated_to_raw:
                    corrupt_escalated += 1
                if mode == "full_resolution":
                    gt_means[w["id"]] = res.computed_mean
                    mean_checked += 1
                    mean_ok += 1
                else:
                    gt = gt_means.get(w["id"])
                    if gt is not None and res.computed_mean is not None:
                        mean_checked += 1
                        if abs(res.computed_mean - gt) <= max(0.5, abs(gt) * 0.02):
                            mean_ok += 1

            mode_stats[mode] = {
                "n_queries": len(workloads),
                "raw_rows_total": raw_rows_sum,
                "total_rows_scanned": total_rows_sum,
                "estimated_bytes_total": bytes_sum,
                "escalations": escalations,
                "corrupt_escalated": f"{corrupt_escalated}/{corrupt_total}",
                "mean_agreement": f"{mean_ok}/{mean_checked}",
                "mean_agreement_pct": round(100.0 * mean_ok / max(1, mean_checked), 1),
                "p50_ms": round(statistics.median(lat_ms), 2),
                "p95_ms": round(sorted(lat_ms)[min(len(lat_ms) - 1, int(0.95 * len(lat_ms)))], 2),
            }

        full_raw = max(1, mode_stats["full_resolution"]["raw_rows_total"])
        full_bytes = max(1, mode_stats["full_resolution"]["estimated_bytes_total"])
        for m, st in mode_stats.items():
            st["raw_row_reduction_pct"] = round(100.0 * (1.0 - st["raw_rows_total"] / full_raw), 1)
            st["bytes_reduction_pct"] = round(100.0 * (1.0 - st["estimated_bytes_total"] / full_bytes), 1)

        return {"workloads": len(workloads), "by_mode": mode_stats}
    finally:
        reader.close()


# ---------------------------------------------------------------------------
# External TUM 7-EV Real UDS Validation (2x VW ID.3 + 5x CUPRA Born, CC BY 4.0)
# ---------------------------------------------------------------------------
def run_tum_7ev_validation(datasets_dir: Path) -> dict:
    p = datasets_dir / "tum_uds" / "tum_7ev_slices.json"
    if not p.exists():
        return {"skipped": f"missing {p}"}
    slices = json.loads(p.read_text(encoding="utf-8"))
    natural_clean_ok = 0
    natural_total = 0
    true_fault_preserved = 0
    true_fault_total = 0
    sensor_fault_caught = 0
    sensor_fault_total = 0
    per_vehicle = []

    for k, v in sorted(slices.items()):
        series = {s: [(int(t), float(val)) for t, val in pts] for s, pts in v["series"].items() if pts}
        s_ts, e_ts = int(v["window_start"]), int(v["window_end"])
        # 1. Clean natural checks on soc_pct & battery_temp_c
        v_clean = {}
        for sig in ("soc_pct", "battery_temp_c"):
            if sig not in series:
                continue
            natural_total += 1
            da = assess_dual_axis("signal_daily_mean", [sig], series, s_ts, e_ts)
            v_clean[sig] = {"quad": da.quad_state, "T": da.measurement_trust, "A": da.vehicle_abnormality}
            if not da.should_abstain:
                natural_clean_ok += 1

        # 2. Inject genuine corroborated thermal fault (ramp to 78 C + high aux/compressor load)
        if series.get("battery_temp_c"):
            true_fault_total += 1
            t_pts = series["battery_temp_c"]
            t_start, t_end = t_pts[0][0], t_pts[-1][0]
            f_ser = {s: [(t, x) for t, x in pts if t_start <= t <= t_end] for s, pts in series.items()}
            n_t = len(t_pts)
            f_ser["battery_temp_c"] = [
                (t, round(32.0 + (46.0 * i / max(1, n_t - 1)), 2))
                for i, (t, _) in enumerate(t_pts)
            ]
            f_ser["compressor_power_w"] = [(t, 2400.0) for t, _ in t_pts]
            da_f = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], f_ser, t_start, t_end)
            if da_f.quad_state == HIGH_TRUST_FAULT and not da_f.should_abstain:
                true_fault_preserved += 1

            # 3. Inject Kelvin 298.15 unit mismatch sensor corruption
            sensor_fault_total += 1
            c_ser = {s: [(t, x) for t, x in pts if t_start <= t <= t_end] for s, pts in series.items()}
            c_ser["battery_temp_c"] = [(t, 298.15) for t, _ in t_pts]
            da_c = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], c_ser, t_start, t_end)
            if da_c.quad_state == LOW_TRUST_SENSOR_FAULT and da_c.should_abstain:
                sensor_fault_caught += 1

        per_vehicle.append({
            "vehicle_id": v["vehicle_id"],
            "model": v["vehicle_model"],
            "natural_checks": v_clean,
        })

    return {
        "dataset": "TUMFTM/electric-vehicle-uds-dataset (zenodo:17532823, CC BY 4.0)",
        "vehicles_evaluated": len(slices),
        "natural_clean_accepted": f"{natural_clean_ok}/{natural_total}",
        "genuine_fault_preserved_high_trust": f"{true_fault_preserved}/{true_fault_total}",
        "sensor_corruption_abstained": f"{sensor_fault_caught}/{sensor_fault_total}",
        "per_vehicle": per_vehicle,
    }


def render_markdown(report: dict) -> str:
    e2 = report["e2_dual_axis"]
    e3 = report["e3_per"]
    tum = report["tum_7ev"]
    lines = [
        "# Phase 2 EAVR Experiments Summary (E2 Dual-Axis, E3 PER, TUM 7-EV UDS)",
        "",
        f"Generated: `{report['timestamp_utc']}`",
        "",
        "## Experiment E2 — Dual-Axis Q-SIG (`T_i` Trust vs `A_i` Vehicle Abnormality)",
        "",
        f"- **4-Regime Quad-State Exact Accuracy:** `{e2['dual_axis_quad_exact']}` (`{e2['dual_axis_quad_accuracy']*100:.1f}%`)",
        f"- **Normal Operating Regimes Accepted (Drive / Fast-Charge / Parked):** Single-Axis `{e2['normal_accepted']['single_axis']}` → Dual-Axis **`{e2['normal_accepted']['dual_axis']}`**",
        f"- **Genuine Corroborated Vehicle Faults Preserved (NOT suppressed):** Single-Axis `{e2['genuine_fault_preserved']['single_axis']}` → Dual-Axis **`{e2['genuine_fault_preserved']['dual_axis']}`**",
        f"- **Sensor Corruption & Ambiguous High-Risk Abstained:** Single-Axis `{e2['sensor_or_ambiguous_abstained']['single_axis']}` → Dual-Axis **`{e2['sensor_or_ambiguous_abstained']['dual_axis']}`**",
        "",
        "## Experiment E3 — Progressive Evidence Retrieval (5-Mode Ablation)",
        "",
        "| Mode | Raw Rows | Raw Reduction | Total Bytes | Bytes Reduction | Escalations | Corrupt Caught | Mean Agreement | p50 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, st in e3["by_mode"].items():
        lines.append(
            f"| `{m}` | {st['raw_rows_total']} | **{st['raw_row_reduction_pct']}%** | "
            f"{st['estimated_bytes_total']} | {st['bytes_reduction_pct']}% | "
            f"{st['escalations']}/{st['n_queries']} | {st['corrupt_escalated']} | "
            f"{st['mean_agreement']} ({st['mean_agreement_pct']}%) | {st['p50_ms']} |"
        )
    lines.append("")
    if "skipped" not in tum:
        lines.extend([
            "## External Real-EV Validation — TUM 7-EV UDS (2× VW ID.3 + 5× CUPRA Born, CC BY 4.0)",
            "",
            f"- **Production EVs evaluated:** `{tum['vehicles_evaluated']}`",
            f"- **Natural zero-injection clean acceptance:** `{tum['natural_clean_accepted']}`",
            f"- **Genuine corroborated thermal faults preserved (`HIGH_TRUST_FAULT`):** **`{tum['genuine_fault_preserved_high_trust']}`**",
            f"- **Kelvin sensor corruption abstained (`LOW_TRUST_SENSOR_FAULT`):** **`{tum['sensor_corruption_abstained']}`**",
            "",
        ])
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default=store.DEFAULT_DB)
    ap.add_argument("--datasets-dir", type=Path, default=DEFAULT_DATASETS_DIR)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--summary", type=Path, default=None)
    args = ap.parse_args(argv)

    report = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "e2_dual_axis": run_e2_dual_axis(),
        "e3_per": run_e3_per(args.db),
        "tum_7ev": run_tum_7ev_validation(args.datasets_dir),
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
