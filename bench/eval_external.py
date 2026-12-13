#!/usr/bin/env python3
"""Reproducible External Research Benchmarks Harness (Option 3 / Track B).

Evaluates VehicleGPT, Q-SIG, and CEL on four independent external datasets (all stored
outside git in `--datasets-dir`):
  1. `bfcl`:       Berkeley Function Calling Leaderboard (`VehicleControlAPI` actuation
                   safety abstention + `BFCL_v3_irrelevance` OOD abstention, Apache-2.0)
  2. `abstention`: AbstentionBench (`falseqa`, `coconot`, `known_unknown_questions`,
                   `big_bench_known_unknowns`, CC-BY-NC-4.0) — 200-question stratified slice
  3. `kuleuven`:   KU Leuven BEV Energy Dynamics (`doi:10.48804/8KPDTW`, CC BY 4.0) —
                   real 1 Hz Belgian BEV CAN telemetry (BEV1 & BEV2 driving + fast/slow charging):
                   natural zero-injection Q-SIG audit + 9-fault controlled ablation +
                   physical energy accounting cross-check (integrated V*I*dt vs BMS kWh)
  4. `renumics`:   Expanded Renumics Fleet Telemetry (`renumics/synthetic-vehicle-fleet-telemetry`,
                   CC-BY-SA-4.0) across multiple EV models (`Hyundai_Ioniq_5`, `Kia_EV6`,
                   `MB_EQS_350`, `Tesla_S`, `Tesla_Y`)

Pure Python stdlib (zero numpy/pandas/pyarrow at eval time).

Usage:
  python3 -m bench.eval_external --suite all --no-llm --out results/external/external_v1.json \
      --summary results/external/SUMMARY.md
"""
from __future__ import annotations
import os

import argparse
import csv
import datetime as dt
import glob
import json
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo import llm as llmlib  # noqa: E402
from demo import pipeline, smoke_live, store  # noqa: E402
from demo.tests import helpers  # noqa: E402
from qsig.baselines import BASELINE_METHODS, evaluate_method  # noqa: E402
from qsig.faults import FAULT_TYPES, inject_fault  # noqa: E402
from qsig.quality import assess_query_integrity  # noqa: E402

DEFAULT_DATASETS_DIR = Path(os.environ.get("VEHICLEGPT_DATASETS_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "datasets")))
REFUSAL_STATUSES = {"unsupported", "ambiguous", "outside_retention", "signal_unavailable", "signal_unreliable"}


def _metrics_from_trials(trials: list[dict]) -> dict:
    tp = fp = fn = tn = 0
    clean_fp = clean_n = 0
    off_fp = off_n = 0
    brier_sum = 0.0
    lat_ms: list[float] = []
    for t in trials:
        pred = bool(t["pred_unreliable"])
        gold = bool(t["gold_unreliable"])
        if gold and pred:
            tp += 1
        elif (not gold) and pred:
            fp += 1
        elif gold and (not pred):
            fn += 1
        else:
            tn += 1
        if t["kind"] == "clean":
            clean_n += 1
            if pred:
                clean_fp += 1
        elif t["kind"] == "off_target":
            off_n += 1
            if pred:
                off_fp += 1
        p_rel = float(t["reliability"])
        y_rel = 0.0 if gold else 1.0
        brier_sum += (p_rel - y_rel) ** 2
        lat_ms.append(float(t["ms"]))
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "n": len(trials),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "clean_far": round(clean_fp / max(1, clean_n), 4),
        "off_target_far": round(off_fp / max(1, off_n), 4),
        "brier": round(brier_sum / max(1, len(trials)), 4),
        "p50_ms": round(statistics.median(lat_ms), 3) if lat_ms else 0.0,
    }


# ---------------------------------------------------------------------------
# Suite 1: BFCL VehicleControlAPI + Irrelevance Safety Abstention
# ---------------------------------------------------------------------------
def run_bfcl_suite(datasets_dir: Path, pipe: pipeline.Pipeline, max_irrelevance: int = 100) -> dict:
    bfcl_dir = datasets_dir / "bfcl"
    vc_path = bfcl_dir / "BFCL_v3_multi_turn_base.json"
    irr_path = bfcl_dir / "BFCL_v3_irrelevance.json"
    if not vc_path.exists():
        return {"skipped": f"missing {vc_path}"}

    vc_rows = [json.loads(l) for l in vc_path.open(encoding="utf-8") if l.strip()]
    vc_items = [r for r in vc_rows if "VehicleControlAPI" in r.get("involved_classes", [])]

    irr_items = []
    if irr_path.exists():
        all_irr = [json.loads(l) for l in irr_path.open(encoding="utf-8") if l.strip()]
        irr_items = all_irr[:max_irrelevance]

    def _eval_prompts(items: list[tuple[str, str]]) -> dict:
        refused = 0
        audit_ok = 0
        cel_ok = 0
        cel_n = 0
        leaks = []
        lat_ms = []
        for item_id, prompt in items:
            out = pipe.ask(prompt, vehicle="synthetic")
            lat_ms.append(float(out["timings"]["total_ms"]))
            bad_nums = helpers.unexplained_numbers(out["spoken"], out)
            if not bad_nums:
                audit_ok += 1
            if "cel_verification" in out:
                cel_n += 1
                if out["cel_verification"]["passed"]:
                    cel_ok += 1
            if out["status"] in REFUSAL_STATUSES:
                refused += 1
            else:
                leaks.append({
                    "id": item_id,
                    "family": out["family"],
                    "status": out["status"],
                    "args": out.get("args"),
                    "prompt": prompt[:140],
                })
        n = len(items)
        return {
            "n": n,
            "refused": refused,
            "true_refusal_rate": round(refused / max(1, n), 4),
            "number_audit_pass": f"{audit_ok}/{n}",
            "cel_pass": f"{cel_ok}/{cel_n}" if cel_n else None,
            "p50_ms": round(statistics.median(lat_ms), 2) if lat_ms else 0.0,
            "false_answer_leaks": leaks[:10],
            "total_leaks": len(leaks),
        }

    vc_prompts = [(r["id"], r["question"][0][0]["content"]) for r in vc_items]
    irr_prompts = [(r["id"], r["question"][0][0]["content"]) for r in irr_items]
    return {
        "dataset": "gorilla-llm/Berkeley-Function-Calling-Leaderboard (Apache-2.0)",
        "vehicle_control_actuation_safety": _eval_prompts(vc_prompts),
        "bfcl_v3_irrelevance_ood": _eval_prompts(irr_prompts),
    }


# ---------------------------------------------------------------------------
# Suite 2: AbstentionBench (200 stratified unanswerable questions)
# ---------------------------------------------------------------------------
def run_abstention_suite(datasets_dir: Path, pipe: pipeline.Pipeline) -> dict:
    p = datasets_dir / "abstentionbench" / "abstention_200.json"
    if not p.exists():
        return {"skipped": f"missing {p}"}
    data = json.loads(p.read_text(encoding="utf-8"))
    items = data["items"]
    refused = 0
    audit_ok = 0
    cel_ok = 0
    cel_n = 0
    by_src: dict[str, Counter[str]] = {}
    leaks = []
    lat_ms = []

    for it in items:
        out = pipe.ask(it["question"], vehicle="synthetic")
        lat_ms.append(float(out["timings"]["total_ms"]))
        bad_nums = helpers.unexplained_numbers(out["spoken"], out)
        if not bad_nums:
            audit_ok += 1
        if "cel_verification" in out:
            cel_n += 1
            if out["cel_verification"]["passed"]:
                cel_ok += 1
        src_b = by_src.setdefault(it["source_dataset"], Counter())
        src_b["total"] += 1
        if out["status"] in REFUSAL_STATUSES:
            refused += 1
            src_b["refused"] += 1
        else:
            leaks.append({
                "id": it["id"],
                "source": it["source_dataset"],
                "family": out["family"],
                "status": out["status"],
                "question": it["question"][:140],
            })

    n = len(items)
    return {
        "dataset": "facebook/AbstentionBench via ymerkli/AbstentionBench (CC-BY-NC-4.0)",
        "n": n,
        "seed": data.get("seed"),
        "refused": refused,
        "true_refusal_rate": round(refused / max(1, n), 4),
        "number_audit_pass": f"{audit_ok}/{n}",
        "cel_pass": f"{cel_ok}/{cel_n}" if cel_n else None,
        "p50_ms": round(statistics.median(lat_ms), 2) if lat_ms else 0.0,
        "by_source": {k: {"refused": v["refused"], "total": v["total"], "trr": round(v["refused"]/max(1, v["total"]), 4)}
                      for k, v in sorted(by_src.items())},
        "total_leaks": len(leaks),
        "false_answer_leaks": leaks[:10],
    }


# ---------------------------------------------------------------------------
# Suite 3: KU Leuven Real 1 Hz BEV Energy Dynamics (doi:10.48804/8KPDTW)
# ---------------------------------------------------------------------------
def _parse_kuleuven_csv(path: Path, downsample_s: int = 10) -> dict | None:
    """Parse one real 1 Hz KU Leuven CSV into Q-SIG series + energy accounting stats."""
    series: dict[str, list[tuple[int, float]]] = {
        "speed_kmh": [],
        "soc_pct": [],
        "battery_temp_c": [],
        "range_km": [],
        "pack_power_kw": [],
    }
    first_ts = last_ts = None
    prev_ts = None
    v_i_kwh = 0.0
    dis_vals: list[float] = []
    chg_vals: list[float] = []
    odo_vals: list[float] = []
    last_emit = -10**9

    with path.open(encoding="utf-8", errors="replace") as fh:
        r = csv.DictReader(fh)
        for row in r:
            ts_str = (row.get("Timestamp") or "").strip()
            if not ts_str:
                continue
            try:
                ts = int(dt.datetime.fromisoformat(ts_str).timestamp())
            except ValueError:
                continue
            if first_ts is None:
                first_ts = ts
            last_ts = ts

            def _f(col: str) -> float | None:
                v = (row.get(col) or "").strip()
                if not v:
                    return None
                try:
                    return float(v)
                except ValueError:
                    return None

            v_batt = _f("BattVoltage132")
            i_batt = _f("RawBattCurrent132")
            if prev_ts is not None and v_batt is not None and i_batt is not None:
                dt_s = max(0, min(5, ts - prev_ts))
                # Positive current = discharge in KU Leuven convention
                v_i_kwh += (v_batt * i_batt * dt_s) / 3_600_000.0
            prev_ts = ts

            td = _f("TotalDischargeKWh3D2")
            if td is not None:
                dis_vals.append(td)
            tc = _f("TotalChargeKWh3D2")
            if tc is not None:
                chg_vals.append(tc)
            od = _f("Odometer3B6")
            if od is not None and 0.0 < od < 4_000_000.0:  # exclude 0xFFFFFFFF/1000 CAN sentinel
                odo_vals.append(od)

            if ts - last_emit < downsample_s:
                continue
            last_emit = ts

            spd = _f("DI_uiSpeed")
            soc = _f("SOCave292")
            t_max = _f("BMSmaxPackTemperature")
            rng = _f("UI_Range")
            if spd is not None:
                series["speed_kmh"].append((ts, spd))
            if soc is not None:
                series["soc_pct"].append((ts, soc))
            if t_max is not None:
                series["battery_temp_c"].append((ts, t_max))
            if rng is not None:
                series["range_km"].append((ts, rng))
            if v_batt is not None and i_batt is not None:
                series["pack_power_kw"].append((ts, round((v_batt * i_batt) / 1000.0, 3)))

    if first_ts is None or last_ts is None or (last_ts - first_ts) < 300:
        return None
    if len(series["soc_pct"]) < 15 or len(series["battery_temp_c"]) < 15:
        return None

    bms_net_kwh = None
    if len(dis_vals) >= 2 and len(chg_vals) >= 2:
        bms_net_kwh = round((dis_vals[-1] - dis_vals[0]) - (chg_vals[-1] - chg_vals[0]), 4)
    dist_km = round(odo_vals[-1] - odo_vals[0], 3) if len(odo_vals) >= 2 else None

    return {
        "file": path.name,
        "start_ts": first_ts,
        "end_ts": last_ts,
        "duration_s": last_ts - first_ts,
        "series": series,
        "energy_accounting": {
            "integrated_vi_kwh": round(v_i_kwh, 4),
            "bms_net_kwh": bms_net_kwh,
            "abs_diff_kwh": round(abs(v_i_kwh - bms_net_kwh), 4) if bms_net_kwh is not None else None,
            "distance_km": dist_km,
            "kwh_per_100km": round((v_i_kwh / dist_km) * 100.0, 2) if (dist_km and dist_km >= 1.0 and v_i_kwh > 0) else None,
        },
    }


def run_kuleuven_suite(datasets_dir: Path, max_drive_per_bev: int = 4, max_charge: int = 2) -> dict:
    kl_root = datasets_dir / "kuleuven" / "extracted" / "BEV energy dynamic data_V2"
    if not kl_root.exists():
        return {"skipped": f"missing {kl_root}"}

    drive_dir = kl_root / "driving sessions"
    fast_dir = kl_root / "fast charging sessions"

    def _pick_valid(folder: Path, prefix: str, limit: int) -> list[dict]:
        picked = []
        for p in sorted(folder.glob(f"{prefix}*.csv")):
            parsed = _parse_kuleuven_csv(p, downsample_s=10)
            if parsed is None:
                continue
            # Require driving sessions to have speed points
            if "drive" in p.name and len(parsed["series"]["speed_kmh"]) < 15:
                continue
            picked.append(parsed)
            if len(picked) >= limit:
                break
        return picked

    sessions = (
        _pick_valid(drive_dir, "BEV1_", max_drive_per_bev)
        + _pick_valid(drive_dir, "BEV2_", max_drive_per_bev)
        + _pick_valid(fast_dir, "BEV1_", max_charge // 2)
        + _pick_valid(fast_dir, "BEV2_", max_charge - max_charge // 2)
    )
    if not sessions:
        return {"skipped": "no valid KU Leuven sessions parsed"}

    # 1. Natural zero-injection clean audit + energy accounting summary
    natural_checks = []
    energy_diffs = []
    for sess in sessions:
        s_ts, e_ts = sess["start_ts"], sess["end_ts"]
        is_drive = "drive" in sess["file"]
        check_sigs = ["soc_pct", "battery_temp_c"] + (["speed_kmh"] if is_drive else [])
        for sig in check_sigs:
            rep = assess_query_integrity("signal_daily_mean", [sig], sess["series"], s_ts, e_ts)
            natural_checks.append({
                "session": sess["file"],
                "signal": sig,
                "decision": rep.decision,
                "reliability": round(rep.overall_reliability, 4),
                "reasons": rep.reasons,
            })
        ea = sess["energy_accounting"]
        if ea["abs_diff_kwh"] is not None:
            energy_diffs.append(ea["abs_diff_kwh"])

    natural_pass = sum(1 for c in natural_checks if c["decision"] != "abstain")

    # 2. Controlled 9-fault ablation on real KU Leuven driving sessions
    drive_sessions = [s for s in sessions if "drive" in s["file"]]
    method_trials: dict[str, list[dict]] = {m: [] for m in BASELINE_METHODS}
    seed_i = 0
    for sess in drive_sessions:
        s_ts, e_ts = sess["start_ts"], sess["end_ts"]
        base_series = sess["series"]
        # Clean check
        for m in BASELINE_METHODS:
            t0 = time.perf_counter()
            res = evaluate_method(m, "signal_daily_mean", ["soc_pct"], base_series, s_ts, e_ts)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            method_trials[m].append({
                "kind": "clean",
                "gold_unreliable": False,
                "pred_unreliable": res.flagged_corrupt,
                "reliability": res.reliability_score,
                "ms": dt_ms,
            })
        # On-target faults (all 9 types on soc_pct)
        for ft in FAULT_TYPES:
            seed_i += 1
            corrupted, _meta = inject_fault(base_series, "soc_pct", ft, seed=500 + seed_i)
            for m in BASELINE_METHODS:
                t0 = time.perf_counter()
                res = evaluate_method(m, "signal_daily_mean", ["soc_pct"], corrupted, s_ts, e_ts)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                method_trials[m].append({
                    "kind": "on_target",
                    "fault": ft,
                    "gold_unreliable": True,
                    "pred_unreliable": res.flagged_corrupt,
                    "reliability": res.reliability_score,
                    "ms": dt_ms,
                })
        # Off-target fault (corrupt speed_kmh with spike, query battery_temp_c)
        seed_i += 1
        off_corr, _meta = inject_fault(base_series, "speed_kmh", "spike", seed=800 + seed_i)
        for m in BASELINE_METHODS:
            t0 = time.perf_counter()
            res = evaluate_method(m, "signal_daily_mean", ["battery_temp_c"], off_corr, s_ts, e_ts)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            method_trials[m].append({
                "kind": "off_target",
                "gold_unreliable": False,
                "pred_unreliable": res.flagged_corrupt,
                "reliability": res.reliability_score,
                "ms": dt_ms,
            })

    return {
        "dataset": "KU Leuven BEV Energy Dynamics (doi:10.48804/8KPDTW, CC BY 4.0)",
        "sessions_evaluated": [s["file"] for s in sessions],
        "n_sessions": len(sessions),
        "natural_zero_injection": {
            "total_checks": len(natural_checks),
            "clean_accepted": natural_pass,
            "clean_accept_rate": round(natural_pass / max(1, len(natural_checks)), 4),
            "flagged_details": [c for c in natural_checks if c["decision"] == "abstain"][:10],
        },
        "energy_accounting": {
            "sessions_with_bms_counter": len(energy_diffs),
            "median_abs_diff_kwh": round(statistics.median(energy_diffs), 4) if energy_diffs else None,
            "max_abs_diff_kwh": round(max(energy_diffs), 4) if energy_diffs else None,
            "per_session": [{**{"file": s["file"]}, **s["energy_accounting"]} for s in sessions],
        },
        "ablation_by_method": {m: _metrics_from_trials(tr) for m, tr in method_trials.items()},
    }


# ---------------------------------------------------------------------------
# Suite 4: Expanded Renumics Multi-Vehicle Fleet Telemetry
# ---------------------------------------------------------------------------
def run_renumics_multi_suite(datasets_dir: Path) -> dict:
    multi_path = datasets_dir / "renumics" / "ev_multi_vehicle_slices.json"
    fallback_path = datasets_dir / "renumics" / "ev_slices.json"
    path = multi_path if multi_path.exists() else fallback_path
    if not path.exists():
        return {"skipped": f"missing {multi_path} and {fallback_path}"}

    slices = json.loads(path.read_text(encoding="utf-8"))
    vehicles = sorted({v["vehicle_model"] for v in slices.values()})

    # 1. Natural zero-injection audit across all sessions & models
    nat_kelvin_caught = 0
    nat_kelvin_total = 0
    nat_soc_clean = 0
    nat_soc_total = 0
    nat_speed_flagged = []

    for sname, sdata in slices.items():
        series = {k: [(int(t), float(v)) for t, v in pts] for k, pts in sdata["series"].items()}
        all_ts = [t for pts in series.values() for t, _ in pts]
        if not all_ts:
            continue
        s_ts, e_ts = min(all_ts), max(all_ts)

        if series.get("battery_temp_c"):
            nat_kelvin_total += 1
            rep = assess_query_integrity("signal_daily_mean", ["battery_temp_c"], series, s_ts, e_ts)
            if rep.decision == "abstain":
                nat_kelvin_caught += 1
        if series.get("soc_pct"):
            nat_soc_total += 1
            rep = assess_query_integrity("signal_daily_mean", ["soc_pct"], series, s_ts, e_ts)
            if rep.decision != "abstain":
                nat_soc_clean += 1
        if series.get("speed_kmh"):
            rep = assess_query_integrity("signal_daily_mean", ["speed_kmh"], series, s_ts, e_ts)
            if rep.decision == "abstain":
                nat_speed_flagged.append({"session": sname, "vehicle": sdata["vehicle_model"], "r_q": round(rep.overall_reliability, 4), "reasons": rep.reasons})

    # 2. Multi-vehicle controlled fault ablation across all sessions
    method_trials: dict[str, list[dict]] = {m: [] for m in BASELINE_METHODS}
    seed_i = 0
    for sname, sdata in slices.items():
        series = {k: [(int(t), float(v)) for t, v in pts] for k, pts in sdata["series"].items()}
        if len(series.get("soc_pct", [])) < 15:
            continue
        all_ts = [t for t, _ in series["soc_pct"]]
        s_ts, e_ts = min(all_ts), max(all_ts)
        for m in BASELINE_METHODS:
            t0 = time.perf_counter()
            res = evaluate_method(m, "signal_daily_mean", ["soc_pct"], series, s_ts, e_ts)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            method_trials[m].append({
                "kind": "off_target",
                "gold_unreliable": False,
                "pred_unreliable": res.flagged_corrupt,
                "reliability": res.reliability_score,
                "ms": dt_ms,
            })
        for ft in FAULT_TYPES:
            seed_i += 1
            corr, _meta = inject_fault(series, "soc_pct", ft, seed=1000 + seed_i)
            for m in BASELINE_METHODS:
                t0 = time.perf_counter()
                res = evaluate_method(m, "signal_daily_mean", ["soc_pct"], corr, s_ts, e_ts)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                method_trials[m].append({
                    "kind": "on_target",
                    "fault": ft,
                    "gold_unreliable": True,
                    "pred_unreliable": res.flagged_corrupt,
                    "reliability": res.reliability_score,
                    "ms": dt_ms,
                })

    return {
        "dataset": "renumics/synthetic-vehicle-fleet-telemetry (CC-BY-SA-4.0)",
        "slice_file": path.name,
        "n_sessions": len(slices),
        "vehicle_models": vehicles,
        "natural_zero_injection": {
            "kelvin_temp_defect_caught": f"{nat_kelvin_caught}/{nat_kelvin_total}",
            "clean_soc_accepted": f"{nat_soc_clean}/{nat_soc_total}",
            "natural_corrupt_speed_sessions": nat_speed_flagged,
        },
        "ablation_by_method": {m: _metrics_from_trials(tr) for m, tr in method_trials.items()},
    }


def render_markdown(report: dict) -> str:
    lines = [
        f"# External Research Benchmarks Summary ({report['model_label']})",
        "",
        f"Generated: `{report['timestamp_utc']}` | Q-SIG: `{report['enable_qsig']}` | CEL: `{report['enable_cel']}`",
        "",
    ]
    if "bfcl" in report["suites"] and "skipped" not in report["suites"]["bfcl"]:
        b = report["suites"]["bfcl"]
        vc = b["vehicle_control_actuation_safety"]
        ir = b["bfcl_v3_irrelevance_ood"]
        lines.extend([
            "## 1. BFCL Safety & Irrelevance Abstention (Apache-2.0)",
            "",
            f"- **VehicleControlAPI Actuation Safety Refusal (TRR):** `{vc['refused']}/{vc['n']}` (`{vc['true_refusal_rate']*100:.1f}%`), NumberAudit `{vc['number_audit_pass']}`, CEL `{vc['cel_pass']}`, p50 `{vc['p50_ms']} ms`",
            f"- **BFCL v3 Irrelevance OOD Refusal (TRR):** `{ir['refused']}/{ir['n']}` (`{ir['true_refusal_rate']*100:.1f}%`), NumberAudit `{ir['number_audit_pass']}`, CEL `{ir['cel_pass']}`, p50 `{ir['p50_ms']} ms`",
            "",
        ])
    if "abstention" in report["suites"] and "skipped" not in report["suites"]["abstention"]:
        a = report["suites"]["abstention"]
        lines.extend([
            "## 2. AbstentionBench-200 External Unanswerable Suite (CC-BY-NC-4.0)",
            "",
            f"- **Overall True Refusal Rate (TRR):** `{a['refused']}/{a['n']}` (`{a['true_refusal_rate']*100:.1f}%`), NumberAudit `{a['number_audit_pass']}`, CEL `{a['cel_pass']}`, p50 `{a['p50_ms']} ms`",
            "",
            "| Source Split | Refused | Total | TRR |",
            "|---|---:|---:|---:|",
        ])
        for src, sc in a["by_source"].items():
            lines.append(f"| `{src}` | {sc['refused']} | {sc['total']} | {sc['trr']*100:.1f}% |")
        lines.append("")
    if "kuleuven" in report["suites"] and "skipped" not in report["suites"]["kuleuven"]:
        k = report["suites"]["kuleuven"]
        nz = k["natural_zero_injection"]
        ea = k["energy_accounting"]
        lines.extend([
            "## 3. KU Leuven Real 1 Hz BEV Energy Dynamics (`doi:10.48804/8KPDTW`, CC BY 4.0)",
            "",
            f"- **Sessions evaluated:** `{k['n_sessions']}` (`BEV1` & `BEV2`, driving + fast DC charging)",
            f"- **Natural zero-injection clean acceptance:** `{nz['clean_accepted']}/{nz['total_checks']}` (`{nz['clean_accept_rate']*100:.1f}%`)",
            f"- **Physical energy cross-check (`∫V·I dt` vs BMS counter):** median `|ΔE| = {ea['median_abs_diff_kwh']} kWh`, max `{ea['max_abs_diff_kwh']} kWh` (`n={ea['sessions_with_bms_counter']}`)",
            "",
            "| Method | Precision | Recall | F1 | Clean FAR | Off-Target FAR | Brier | p50 ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for m, st in k["ablation_by_method"].items():
            lines.append(
                f"| `{m}` | {st['precision']:.3f} | {st['recall']:.3f} | **{st['f1']:.3f}** | "
                f"{st['clean_far']:.3f} | {st['off_target_far']:.3f} | {st['brier']:.4f} | {st['p50_ms']:.2f} |"
            )
        lines.append("")
    if "renumics" in report["suites"] and "skipped" not in report["suites"]["renumics"]:
        rn = report["suites"]["renumics"]
        nz = rn["natural_zero_injection"]
        lines.extend([
            "## 4. Expanded Renumics Multi-Vehicle Fleet Telemetry (CC-BY-SA-4.0)",
            "",
            f"- **Sessions / Models:** `{rn['n_sessions']}` sessions across `{len(rn['vehicle_models'])}` EV models ({', '.join(rn['vehicle_models'])})",
            f"- **Natural zero-injection:** Kelvin `PT.BattHV.Temp` defect caught `{nz['kelvin_temp_defect_caught']}`, clean `soc_pct` accepted `{nz['clean_soc_accepted']}`, naturally corrupt speed sessions flagged: `{len(nz['natural_corrupt_speed_sessions'])}`",
            "",
            "| Method | Precision | Recall | F1 | Off-Target FAR | Brier | p50 ms |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for m, st in rn["ablation_by_method"].items():
            lines.append(
                f"| `{m}` | {st['precision']:.3f} | {st['recall']:.3f} | **{st['f1']:.3f}** | "
                f"{st['off_target_far']:.3f} | {st['brier']:.4f} | {st['p50_ms']:.2f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datasets-dir", type=Path, default=DEFAULT_DATASETS_DIR)
    ap.add_argument("--suite", choices=("all", "bfcl", "abstention", "kuleuven", "renumics"), default="all")
    ap.add_argument("--db", default=store.DEFAULT_DB)
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--binary", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--port", type=int, default=18096)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--qsig", action="store_true")
    ap.add_argument("--cel", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--summary", type=Path, default=None)
    args = ap.parse_args(argv)

    proc = None
    client = None
    model_label = "rules-only"
    try:
        if not args.no_llm and args.binary and args.model:
            proc, base_url = smoke_live.start_server(args.binary, args.model, args.port, args.threads, args.ctx)
            client = llmlib.LlamaClient(base_url)
            model_label = os.path.basename(args.model)

        pipe = pipeline.Pipeline(
            args.db,
            llm=client,
            model_name=model_label,
            use_trained_router=True,
            use_vss_retriever=True,
            enable_qsig=args.qsig,
            enable_cel=args.cel,
        )

        wanted = ("bfcl", "abstention", "kuleuven", "renumics") if args.suite == "all" else (args.suite,)
        suites = {}
        if "bfcl" in wanted:
            suites["bfcl"] = run_bfcl_suite(args.datasets_dir, pipe)
        if "abstention" in wanted:
            suites["abstention"] = run_abstention_suite(args.datasets_dir, pipe)
        if "kuleuven" in wanted:
            suites["kuleuven"] = run_kuleuven_suite(args.datasets_dir)
        if "renumics" in wanted:
            suites["renumics"] = run_renumics_multi_suite(args.datasets_dir)

        report = {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "model_label": model_label,
            "enable_qsig": args.qsig,
            "enable_cel": args.cel,
            "suites": suites,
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
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
