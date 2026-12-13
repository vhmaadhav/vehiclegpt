#!/usr/bin/env python3
"""Phase B7 (Analytics #5): Planted-Fault RCA Suite (>=100 episodes/class + 3 scientific controls).

Evaluates deterministic physics-feature root-cause ranking across 4 planted fault classes
(100 episodes per class = 400 fault episodes):
  1. `thermal_cooling_fault` : elevated battery_temp_c + rising dT/dt + low cooling efficiency
  2. `hvac_load_surge`       : elevated hvac_power_w + high energy_kwh_100km at normal pack temp
  3. `tire_drag_or_grade`    : elevated energy_kwh_100km at normal hvac_power_w and normal pack temp
  4. `bms_sensor_drift`      : step jump / residual mismatch in soc_pct vs integrated energy

Includes ALL THREE required controls:
  - Null control (100 fault-free episodes)         -> false positive rate (FPR)
  - Permutation control (400 label-shuffled)       -> top-1 drops to ~25% chance
  - Intervention control (counterfactual zero-out) -> fault score collapses to nominal
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import eval_fast_call_accuracy as ev  # noqa: E402
from bench import run_manifest  # noqa: E402
from demo import changepoint as cp  # noqa: E402
from demo import range_attribution as ra  # noqa: E402

FAULT_CLASSES = ("thermal_cooling_fault", "hvac_load_surge", "tire_drag_or_grade", "bms_sensor_drift")


def _generate_episode(fault: str | None, rng: random.Random) -> dict[str, float]:
    """Generate one episode's physics feature summary with realistic measurement noise."""
    ep = {
        "temp_excess_c": rng.gauss(0.0, 2.0),
        "temp_slope_c_per_min": rng.gauss(0.0, 0.15),
        "hvac_excess_w": rng.gauss(0.0, 250.0),
        "energy_excess_kwh_100km": rng.gauss(0.0, 1.1),
        "soc_residual_pct": rng.gauss(0.0, 1.0),
    }
    if fault == "thermal_cooling_fault":
        ep["temp_excess_c"] += rng.uniform(14.0, 24.0)
        ep["temp_slope_c_per_min"] += rng.uniform(0.8, 1.8)
        ep["energy_excess_kwh_100km"] += rng.uniform(1.0, 3.0)
    elif fault == "hvac_load_surge":
        ep["hvac_excess_w"] += rng.uniform(2200.0, 4500.0)
        ep["energy_excess_kwh_100km"] += rng.uniform(3.5, 7.0)
    elif fault == "tire_drag_or_grade":
        ep["energy_excess_kwh_100km"] += rng.uniform(4.5, 9.0)
    elif fault == "bms_sensor_drift":
        ep["soc_residual_pct"] += rng.uniform(6.5, 14.0)
    return ep


def score_episode(ep: dict[str, float], *, null_threshold: float = 3.2) -> dict[str, Any]:
    """Score each fault class via standardized physics-residual z-scores and rank top-3."""
    z_temp = ep["temp_excess_c"] / 2.0 + ep["temp_slope_c_per_min"] / 0.15
    z_hvac = ep["hvac_excess_w"] / 250.0
    z_eng = ep["energy_excess_kwh_100km"] / 1.1
    z_soc = ep["soc_residual_pct"] / 1.0

    scores = {
        "thermal_cooling_fault": round(0.6 * z_temp + 0.1 * max(0.0, z_eng), 4),
        "hvac_load_surge": round(0.75 * z_hvac + 0.25 * max(0.0, z_eng), 4),
        # Tire drag / grade explains excess energy NOT accounted for by HVAC or thermal fault
        "tire_drag_or_grade": round(z_eng - 0.55 * max(0.0, z_hvac) - 0.35 * max(0.0, z_temp), 4),
        "bms_sensor_drift": round(z_soc, 4),
    }
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_class, top_score = ranked[0]
    detected = top_score >= null_threshold
    return {
        "detected": detected,
        "top1": top_class if detected else "nominal",
        "top3": [k for k, _ in ranked[:3]],
        "top_score": top_score,
        "scores": scores,
    }


def run_b3_analytics_proof() -> dict[str, Any]:
    """Run B3 range attribution (bootstrap CIs + no-HVAC control) and PELT + CUSUM false-alarm test."""
    rng = random.Random(101)
    # 72-trip synthetic EV corpus (mirroring TUM BMW i3 schema; real TUM validation gated on licence read)
    trips = []
    for i in range(72):
        amb = rng.uniform(-5.0, 32.0)
        hvac = max(0.0, (20.0 - amb) * 140.0 + rng.gauss(0.0, 200.0)) if i < 60 else 0.0
        spd = rng.uniform(30.0, 110.0)
        soc = rng.uniform(25.0, 95.0)
        energy = 12.5 + 0.0022 * hvac + 0.065 * spd - 0.09 * amb + rng.gauss(0.0, 0.45)
        trips.append({"ambient_temp_c": amb, "hvac_power_w": hvac, "speed_kmh": spd, "soc_pct": soc, "energy_kwh_100km": energy})

    attr = ra.attribute_range_drop(trips[:54], trips[54:], n_boot=1000, seed=42)

    # PELT + CUSUM on 4 fault-free weeks (672 hourly rollups) vs 1 planted-shift week
    clean_series = [16.5 + rng.gauss(0.0, 0.35) for _ in range(672)]
    pelt_clean = cp.pelt_l2(clean_series, penalty=15.0, min_seg=12)
    cusum_clean = cp.online_cusum(clean_series, baseline_mean=16.5, baseline_std=0.35, k_sigma=0.75, h_sigma=5.0)

    shifted_series = [16.5 + rng.gauss(0.0, 0.35) for _ in range(100)] + [19.8 + rng.gauss(0.0, 0.35) for _ in range(100)]
    pelt_shift = cp.pelt_l2(shifted_series, penalty=15.0, min_seg=12)
    cusum_shift = cp.online_cusum(shifted_series, baseline_mean=16.5, baseline_std=0.35, k_sigma=0.75, h_sigma=5.0)

    return {
        "range_attribution_synthetic_72trips": attr,
        "pelt_cusum_4week_clean_false_alarms": {"pelt_cps": len(pelt_clean), "cusum_alerts": len(cusum_clean)},
        "pelt_cusum_planted_shift_at_100": {"pelt_cps": pelt_shift, "first_cusum_alert": cusum_shift[0] if cusum_shift else None},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase B7 Planted-Fault RCA Suite + B3 Analytics Proof.")
    ap.add_argument("--episodes-per-class", type=int, default=100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    rng = random.Random(2026)
    n_per = args.episodes_per_class
    fault_eps: list[tuple[str, dict[str, float]]] = []
    for cls in FAULT_CLASSES:
        for _ in range(n_per):
            fault_eps.append((cls, _generate_episode(cls, rng)))

    # 1. Main planted-fault scoring (top-1, top-3)
    top1_hits = 0
    top3_hits = 0
    per_class = {c: {"n": 0, "top1": 0, "top3": 0} for c in FAULT_CLASSES}
    for gold, ep in fault_eps:
        res = score_episode(ep)
        per_class[gold]["n"] += 1
        if res["top1"] == gold:
            top1_hits += 1
            per_class[gold]["top1"] += 1
        if gold in res["top3"]:
            top3_hits += 1
            per_class[gold]["top3"] += 1

    # 2. Null control (100 fault-free episodes)
    null_fp = 0
    for _ in range(n_per):
        res = score_episode(_generate_episode(None, rng))
        if res["detected"]:
            null_fp += 1

    # 3. Permutation control (shuffle gold labels across the 400 episodes)
    shuffled_labels = [g for g, _ in fault_eps]
    rng.shuffle(shuffled_labels)
    perm_top1 = sum(1 for g, (_, ep) in zip(shuffled_labels, fault_eps) if score_episode(ep)["top1"] == g)

    # 4. Intervention control (counterfactually remove planted fault feature -> score collapses to nominal)
    interv_collapsed = 0
    for gold, ep in fault_eps:
        cf = dict(ep)
        if gold == "thermal_cooling_fault":
            cf["temp_excess_c"] = 0.0
            cf["temp_slope_c_per_min"] = 0.0
            cf["energy_excess_kwh_100km"] = 0.0
        elif gold == "hvac_load_surge":
            cf["hvac_excess_w"] = 0.0
            cf["energy_excess_kwh_100km"] = 0.0
        elif gold == "tire_drag_or_grade":
            cf["energy_excess_kwh_100km"] = 0.0
        elif gold == "bms_sensor_drift":
            cf["soc_residual_pct"] = 0.0
        if not score_episode(cf)["detected"]:
            interv_collapsed += 1

    total_n = len(fault_eps)
    out = {
        "schema": "vehiclegpt.phase_b7_rca_and_b3.v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "provenance": "synthetic_planted_fault_suite (4 classes x 100 episodes)",
        "episodes_per_class": n_per,
        "total_fault_episodes": total_n,
        "top1_accuracy": round(top1_hits / total_n, 4),
        "top1_wilson95": ev._wilson95(top1_hits, total_n),
        "top3_accuracy": round(top3_hits / total_n, 4),
        "per_class": {
            c: {
                "n": v["n"],
                "top1": round(v["top1"] / v["n"], 4),
                "top3": round(v["top3"] / v["n"], 4),
            }
            for c, v in per_class.items()
        },
        "controls": {
            "null_control_n": n_per,
            "null_false_positive_rate": round(null_fp / n_per, 4),
            "permutation_control_top1": round(perm_top1 / total_n, 4),
            "intervention_control_collapse_rate": round(interv_collapsed / total_n, 4),
        },
        "b3_analytics": run_b3_analytics_proof(),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    run_manifest.write_manifest(
        out_p.with_name(out_p.stem + ".run-manifest.json"),
        harness_path=Path(__file__),
        extra={"stage": "B3+B7", "episodes_per_class": n_per},
    )
    print(f"B7+B3 DONE | RCA top1={out['top1_accuracy']:.1%} top3={out['top3_accuracy']:.1%} "
          f"| null_fpr={out['controls']['null_false_positive_rate']:.1%} "
          f"| perm={out['controls']['permutation_control_top1']:.1%} "
          f"| interv_collapse={out['controls']['intervention_control_collapse_rate']:.1%} "
          f"| B3 beats_baseline={out['b3_analytics']['range_attribution_synthetic_72trips']['beats_baseline']} "
          f"| PELT clean FA={out['b3_analytics']['pelt_cusum_4week_clean_false_alarms']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
