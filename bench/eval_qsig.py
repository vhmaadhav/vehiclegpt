"""Q-SIG vs Baselines & CEL Verification Ablation Harness (Experiments E2, E3, E4, E5).

Compares 5 signal-integrity methods across clean windows, all 9 on-target fault types,
and off-target (query-irrelevant) faults on `ev_diag` and `synthetic` telemetry:
  1. simple_range_rules
  2. statistical_anomaly
  3. generic_kg
  4. non_query_conditioned
  5. qsig_full  (query-conditioned r_i(q) = g(z_i, q, G_q))

Also evaluates the 3 independent CEL deterministic checks on clean and adversarially
tampered explanations.

Usage:
  python3 -m bench.eval_qsig --out results/qsig/ablation_v1.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from cel import build_evidence_record, verify_claim  # noqa: E402
from demo import catalogue as cat  # noqa: E402
from demo import pipeline as pipelib  # noqa: E402
from demo import store  # noqa: E402
from qsig import (  # noqa: E402
    BASELINE_METHODS,
    FAULT_GEN_VERSION,
    FAULT_TYPES,
    build_default_graph,
    evaluate_method,
    inject_fault,
    load_window_series,
)

OUT_DIR = os.path.join(ROOT, "results", "qsig")


def _ts(day_iso: str, end: bool = False) -> int:
    d = dt.date.fromisoformat(day_iso)
    base = cat.day_to_ts(d)
    return base + cat.DAY_S if end else base


def _brier_and_ece(probs: list[float], labels: list[int], n_bins: int = 10) -> tuple[float, float]:
    n = len(probs)
    if n == 0:
        return 0.0, 0.0
    brier = sum((p - y) ** 2 for p, y in zip(probs, labels)) / n
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idxs = [
            i for i, p in enumerate(probs)
            if (lo <= p <= hi if b == n_bins - 1 else lo <= p < hi)
        ]
        if not idxs:
            continue
        avg_p = sum(probs[i] for i in idxs) / len(idxs)
        avg_y = sum(labels[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_p - avg_y)
    return round(brier, 4), round(ece, 4)


def _p95(vals: list[float]) -> float:
    s = sorted(vals)
    return s[min(len(s) - 1, int(0.95 * len(s)))]


def build_benchmark_cases(db_path: str) -> list[dict]:
    """Build deterministic clean + on-target (9 faults) + off-target corruption trials."""
    reader = store.Reader(db_path)
    windows = [
        ("ev_diag", "2026-10-02", "2026-10-08", ("speed_kmh", "soc_pct", "battery_temp_c", "energy_kwh_100km", "range_km", "compressor_power_w")),
        ("ev_diag", "2026-10-15", "2026-10-21", ("speed_kmh", "soc_pct", "battery_temp_c", "energy_kwh_100km", "range_km", "compressor_power_w")),
        ("synthetic", "2026-10-03", "2026-10-09", ("speed_kmh", "soc_pct", "battery_temp_c", "energy_kwh_100km", "range_km")),
    ]
    loaded = []
    try:
        for veh, d0, d1, sigs in windows:
            s_ts, e_ts = _ts(d0), _ts(d1, end=True)
            series = load_window_series(reader, veh, sigs, s_ts, e_ts)
            loaded.append((veh, d0, d1, s_ts, e_ts, sigs, series))
    finally:
        reader.close()

    cases: list[dict] = []
    cid = 0

    def add(kind: str, veh: str, tool: str, target_sig: str, fault_type: str | None,
            corrupted_sig: str | None, series: dict, s_ts: int, e_ts: int, should_flag: bool):
        nonlocal cid
        cid += 1
        cases.append({
            "id": f"qsig-{cid:03d}",
            "kind": kind,  # "clean" | "on_target_fault" | "off_target_fault"
            "vehicle": veh,
            "tool": tool,
            "target_signal": target_sig,
            "fault_type": fault_type,
            "corrupted_signal": corrupted_sig,
            "start_ts": s_ts,
            "end_ts": e_ts,
            "should_flag": should_flag,
            "series": series,
        })

    # 1. Clean controls across all vehicles, signals, and query tools
    for veh, _d0, _d1, s_ts, e_ts, sigs, base_series in loaded:
        for sig in sigs:
            for tool in ("signal_daily_mean", "largest_daily_drop"):
                add("clean", veh, tool, sig, None, None, base_series, s_ts, e_ts, False)
        add("clean", veh, "explain_change", "range_km", None, None, base_series, s_ts, e_ts, False)

    # 2. On-target faults: all 9 fault types across representative target signals & tools
    # (Skip drift on naturally monotonic SoC/range; test drift on temperature, speed, energy, compressor)
    target_plan = [
        ("signal_daily_mean", "battery_temp_c"),
        ("largest_daily_drop", "speed_kmh"),
        ("signal_daily_mean", "range_km"),
        ("compare_modes", "energy_kwh_100km"),
        ("signal_daily_mean", "soc_pct"),
    ]
    for w_idx, (veh, _d0, _d1, s_ts, e_ts, sigs, base_series) in enumerate(loaded):
        for t_idx, (tool, sig) in enumerate(target_plan):
            if sig not in sigs:
                continue
            for f_idx, ftype in enumerate(FAULT_TYPES):
                if ftype == "drift" and sig in ("soc_pct", "range_km"):
                    continue
                if ftype == "contradiction" and sig == "battery_temp_c":
                    continue
                corrupted, _spec = inject_fault(
                    base_series, sig, ftype, seed=1000 + w_idx * 100 + t_idx * 10 + f_idx
                )
                add("on_target_fault", veh, tool, sig, ftype, sig, corrupted, s_ts, e_ts, True)

    # 3. Off-target (query-irrelevant) faults: corrupt an unrelated channel while querying a clean target
    off_target_pairs = [
        ("speed_kmh", "battery_temp_c", "signal_daily_mean"),
        ("speed_kmh", "compressor_power_w", "signal_daily_mean"),
        ("battery_temp_c", "range_km", "signal_daily_mean"),
        ("battery_temp_c", "soc_pct", "largest_daily_drop"),
        ("soc_pct", "battery_temp_c", "signal_daily_mean"),
        ("range_km", "compressor_power_w", "signal_daily_mean"),
    ]
    for w_idx, (veh, _d0, _d1, s_ts, e_ts, sigs, base_series) in enumerate(loaded):
        for p_idx, (target_sig, unrelated_sig, tool) in enumerate(off_target_pairs):
            if target_sig not in sigs or unrelated_sig not in sigs:
                continue
            for ftype in ("unit_mismatch", "stuck_at", "sign_inversion", "spike"):
                corrupted, _spec = inject_fault(
                    base_series, unrelated_sig, ftype, seed=5000 + w_idx * 100 + p_idx * 10
                )
                add("off_target_fault", veh, tool, target_sig, ftype, unrelated_sig, corrupted, s_ts, e_ts, False)

    return cases


def evaluate_cel_ablation(db_path: str) -> dict:
    """Evaluate CEL verifier (E4) on clean pipeline outputs and adversarial tampered explanations."""
    pipe = pipelib.Pipeline(db_path, use_trained_router=True, use_vss_retriever=True,
                            enable_qsig=True, enable_cel=True)
    clean_queries = [
        ("ev_diag", "What was the daily average battery temperature from 2026-10-03 to 2026-10-07?"),
        ("ev_diag", "Why did my range drop between 2026-10-01 and 2026-10-28?"),
        ("ev_diag", "When did range show the largest drop between 2026-10-01 and 2026-10-14?"),
        ("ev_diag", "Show detected anomalies from 2026-10-01 to 2026-10-28."),
        ("ev_diag", "Summarize highway and urban trips from 2026-10-01 to 2026-10-28."),
        ("ev_diag", "What happened in the 180 seconds before the battery overheating warning on 2026-10-06?"),
        ("synthetic", "Compare energy consumption between city and highway driving from 2026-10-03 to 2026-10-07."),
        ("mach_e", "Show the energy consumption from 2026-10-01 to 2026-10-02."),
    ]
    clean_pass = 0
    tamper_total = 0
    tamper_caught = 0
    tamper_by_check = {"numeric_fabrication": 0, "direction_contradiction": 0, "abstained_leak": 0}

    for veh, q in clean_queries:
        res = pipe.ask(q, veh)
        ver = res["cel_verification"]
        if ver["passed"]:
            clean_pass += 1

        # Reconstruct record for adversarial tamper checks
        rec = build_evidence_record(res["envelope"])
        # 1. Numeric fabrication tamper
        tamper_total += 1
        v_num = verify_claim(rec, res["spoken"] + " Estimated cost was 987.65 dollars.", res["card"], envelope=res["envelope"])
        if not v_num.passed and not v_num.check_numeric_provenance:
            tamper_caught += 1
            tamper_by_check["numeric_fabrication"] += 1

        # 2. Direction contradiction tamper on explain_change
        if res["family"] == "explain_change":
            tamper_total += 1
            bad_spoken = res["spoken"].replace("dropped", "rose")
            v_dir = verify_claim(rec, bad_spoken, res["card"], envelope=res["envelope"])
            if not v_dir.passed and not v_dir.check_explanation_consistency:
                tamper_caught += 1
                tamper_by_check["direction_contradiction"] += 1

        # 3. Abstained claim emitting affirmative metric phrasing
        if rec.verification_status != "verified":
            tamper_total += 1
            v_abs = verify_claim(rec, "Energy consumption averaged 18.2 kWh/100 km.", res["card"], envelope=res["envelope"])
            if not v_abs.passed and not v_abs.check_explanation_consistency:
                tamper_caught += 1
                tamper_by_check["abstained_leak"] += 1

    return {
        "clean_queries": len(clean_queries),
        "clean_support_rate": round(clean_pass / len(clean_queries), 4),
        "clean_passed": clean_pass,
        "tamper_cases": tamper_total,
        "tamper_caught": tamper_caught,
        "tamper_detection_rate": round(tamper_caught / max(1, tamper_total), 4),
        "caught_by_type": tamper_by_check,
    }


def run_ablation(db_path: str = store.DEFAULT_DB, out_path: str | None = None) -> dict:
    cases = build_benchmark_cases(db_path)
    g = build_default_graph()

    method_results: dict[str, dict] = {}
    for method in BASELINE_METHODS:
        tp = fp = tn = fn = 0
        off_target_fp = 0
        off_target_n = 0
        clean_fp = 0
        clean_n = 0
        fault_hits: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        probs: list[float] = []
        labels: list[int] = []
        lat_ms: list[float] = []

        for c in cases:
            t0 = time.perf_counter()
            dec = evaluate_method(
                method,
                c["tool"],
                [c["target_signal"]],
                c["series"],
                c["start_ts"],
                c["end_ts"],
                graph=g,
            )
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            y = 1 if c["should_flag"] else 0
            pred = 1 if dec.flagged_corrupt else 0
            probs.append(round(1.0 - dec.reliability_score, 4))
            labels.append(y)

            if y == 1 and pred == 1:
                tp += 1
            elif y == 0 and pred == 1:
                fp += 1
            elif y == 0 and pred == 0:
                tn += 1
            else:
                fn += 1

            if c["kind"] == "on_target_fault":
                fault_hits[c["fault_type"]][1] += 1
                if pred == 1:
                    fault_hits[c["fault_type"]][0] += 1
            elif c["kind"] == "off_target_fault":
                off_target_n += 1
                if pred == 1:
                    off_target_fp += 1
            elif c["kind"] == "clean":
                clean_n += 1
                if pred == 1:
                    clean_fp += 1

        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        acc = (tp + tn) / max(1, len(cases))
        brier, ece = _brier_and_ece(probs, labels)
        method_results[method] = {
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "accuracy": round(acc, 4),
            "clean_false_abstention_rate": round(clean_fp / max(1, clean_n), 4),
            "off_target_false_abstention_rate": round(off_target_fp / max(1, off_target_n), 4),
            "brier": brier,
            "ece": ece,
            "latency_ms_p50": round(statistics.median(lat_ms), 3),
            "latency_ms_p95": round(_p95(lat_ms), 3),
            "per_fault_recall": {
                ft: f"{fault_hits[ft][0]}/{fault_hits[ft][1]}" for ft in FAULT_TYPES
            },
        }

    cel_summary = evaluate_cel_ablation(db_path)

    counts = {
        "total": len(cases),
        "clean": sum(1 for c in cases if c["kind"] == "clean"),
        "on_target_fault": sum(1 for c in cases if c["kind"] == "on_target_fault"),
        "off_target_fault": sum(1 for c in cases if c["kind"] == "off_target_fault"),
    }
    report = {
        "fault_gen_version": FAULT_GEN_VERSION,
        "case_counts": counts,
        "methods": method_results,
        "cel_ablation": cel_summary,
    }

    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)

        md_path = os.path.join(os.path.dirname(out_path), "SUMMARY.md")
        lines = [
            f"# Q-SIG & CEL Ablation Study (`{FAULT_GEN_VERSION}`)",
            "",
            f"- **Cases:** {counts['total']} total ({counts['clean']} clean, {counts['on_target_fault']} on-target faults across 9 fault types, {counts['off_target_fault']} off-target query-irrelevant faults)",
            "",
            "## Signal Integrity Comparison (Experiments E2 & E3)",
            "",
            "| Method | Precision | Recall | F1 | Clean FAR | Off-Target FAR | Brier | ECE | p50 ms | p95 ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m in BASELINE_METHODS:
            r = method_results[m]
            lines.append(
                f"| `{m}` | {r['precision']:.3f} | {r['recall']:.3f} | **{r['f1']:.3f}** | "
                f"{r['clean_false_abstention_rate']:.3f} | {r['off_target_false_abstention_rate']:.3f} | "
                f"{r['brier']:.4f} | {r['ece']:.4f} | {r['latency_ms_p50']:.2f} | {r['latency_ms_p95']:.2f} |"
            )
        lines.extend([
            "",
            "## Q-SIG Per-Fault Recall (All 9 WP2.3 Faults)",
            "",
            "| Fault | `simple_range_rules` | `statistical_anomaly` | `non_query_conditioned` | `qsig_full` |",
            "|---|---|---|---|---|",
        ])
        for ft in FAULT_TYPES:
            lines.append(
                f"| `{ft}` | {method_results['simple_range_rules']['per_fault_recall'][ft]} | "
                f"{method_results['statistical_anomaly']['per_fault_recall'][ft]} | "
                f"{method_results['non_query_conditioned']['per_fault_recall'][ft]} | "
                f"**{method_results['qsig_full']['per_fault_recall'][ft]}** |"
            )
        lines.extend([
            "",
            "## CEL Claim Verification (Experiment E4)",
            "",
            f"- **Clean Support Rate:** {cel_summary['clean_passed']}/{cel_summary['clean_queries']} ({cel_summary['clean_support_rate']*100:.1f}%)",
            f"- **Adversarial Tamper Detection Rate:** {cel_summary['tamper_caught']}/{cel_summary['tamper_cases']} ({cel_summary['tamper_detection_rate']*100:.1f}%) — `{cel_summary['caught_by_type']}`",
            "",
        ])
        with open(md_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))

    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default=store.DEFAULT_DB)
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "ablation_v1.json"))
    args = ap.parse_args(argv)
    rep = run_ablation(args.db, args.out)
    print(json.dumps({
        "case_counts": rep["case_counts"],
        "methods": {
            m: {k: v for k, v in r.items() if k != "per_fault_recall"}
            for m, r in rep["methods"].items()
        },
        "qsig_per_fault": rep["methods"]["qsig_full"]["per_fault_recall"],
        "cel_ablation": rep["cel_ablation"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
