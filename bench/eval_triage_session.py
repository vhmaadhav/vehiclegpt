#!/usr/bin/env python3
"""Technician triage dialogue eval (deterministic, no LLM, laptop-safe).

Planted-fault episodes: each episode plants one root cause, generates a freeze frame whose F5
rules fire for it (plus optional confounders that rank above it), and simulates a technician who
answers each check from the planted ground truth: "fail" on the planted cause's check, "pass" on
every other check. A noisy variant flips 10 percent of answers. A planted cause whose rule does not
fire (subthreshold) is a missed-candidate case: the loop cannot find it.

Metrics per variant: top-1 conclusion accuracy (Wilson 95% CI), share with the correct cause in the
top 2 of the final ranking (Wilson CI), mean outcome turns to conclusion, and the share that
conclude wrongly with a supported cause (confident wrong). The rules-only top-1 is the zero-turn
baseline. Oracle simulation: these numbers test the dialogue logic and ranking updates, not real
technician behaviour.

Usage: python3 bench/eval_triage_session.py [--episodes-per-class 80] [--out results/triage/triage_eval.json]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import run_manifest  # noqa: E402
from demo import triage_session as ts  # noqa: E402

VEHICLE_ID = "eval-veh"
MAX_TURNS = 10
FLIP_P_NOISY = 0.10
SEED_CLEAN = 20261204
SEED_NOISY = 20261205
Z95 = 1.959964

CLASSES = (
    "cooling_loop", "cell_imbalance", "hv_isolation", "supply_12v", "low_soc",
    "can_physical", "ntc_sensor", "cooling_subthreshold", "other_unmapped",
)


def _normal_frame(rng: random.Random) -> dict[str, Any]:
    return {
        "battery_temp_c": round(rng.uniform(28.0, 38.0), 1),
        "soc_pct": round(rng.uniform(40.0, 80.0), 1),
        "speed_kmh": 0.0,
        "ambient_c": round(rng.uniform(18.0, 34.0), 1),
        "cell_voltage_spread_mv": round(rng.uniform(8.0, 30.0), 1),
        "coolant_pump_rpm": round(rng.uniform(900.0, 1300.0)),
        "hv_isolation_kohm": round(rng.uniform(2000.0, 5000.0)),
        "supply_12v_v": round(rng.uniform(13.4, 14.2), 2),
        "pack_voltage_v": round(rng.uniform(360.0, 400.0), 1),
    }


def make_episode(cls: str, rng: random.Random) -> tuple[str, dict[str, Any], str]:
    """Return (dtc, freeze_frame, planted_key) for one planted-fault episode."""
    ff = _normal_frame(rng)
    dtc = "P0A80"
    if cls == "cooling_loop":
        ff["battery_temp_c"] = round(rng.uniform(52.0, 62.0), 1)
        ff["coolant_pump_rpm"] = round(rng.uniform(200.0, 450.0))
        ff["ambient_c"] = round(rng.uniform(25.0, 35.0), 1)
        if rng.random() < 0.5:  # confounder ranks above the planted cause
            ff["hv_isolation_kohm"] = round(rng.uniform(150.0, 450.0), 1)
        planted = "cooling_loop"
    elif cls == "cell_imbalance":
        ff["cell_voltage_spread_mv"] = round(rng.uniform(85.0, 140.0), 1)
        if rng.random() < 0.4:  # low-SoC confounder ranks below
            ff["soc_pct"] = round(rng.uniform(3.0, 9.0), 1)
        planted = "cell_imbalance"
    elif cls == "hv_isolation":
        dtc = "P0AA6"
        ff["hv_isolation_kohm"] = round(rng.uniform(60.0, 480.0), 1)
        if rng.random() < 0.3:
            ff["supply_12v_v"] = round(rng.uniform(10.5, 11.5), 2)
        planted = "hv_isolation"
    elif cls == "supply_12v":
        ff["supply_12v_v"] = round(rng.uniform(9.6, 11.5), 2)
        if rng.random() < 0.5:  # cell-spread confounder ranks above
            ff["cell_voltage_spread_mv"] = round(rng.uniform(85.0, 100.0), 1)
        planted = "supply_12v"
    elif cls == "low_soc":
        ff["soc_pct"] = round(rng.uniform(1.0, 9.5), 1)
        planted = "low_soc"
    elif cls == "can_physical":
        dtc = "U0100"
        ff["speed_kmh"] = 0.0
        planted = "can_physical"
    elif cls == "ntc_sensor":
        dtc = "P0113"
        ff["battery_temp_c"] = round(rng.uniform(50.0, 60.0), 1)  # pump normal: cooling rule ranks above
        planted = "ntc_sensor"
    elif cls == "cooling_subthreshold":
        # Planted cooling fault, but the sensor reads below the 50 C rule threshold: not a candidate.
        ff["battery_temp_c"] = round(rng.uniform(42.0, 49.5), 1)
        ff["coolant_pump_rpm"] = round(rng.uniform(200.0, 450.0))
        planted = "cooling_loop"
    elif cls == "other_unmapped":
        dtc = "P0AA9"  # not in the F5 fault trees: fallback candidate only
        planted = ts._key_for(f"Unmapped DTC {dtc}")
    else:
        raise ValueError(cls)
    return dtc, ff, planted


def wilson(k: int, n: int) -> list[float | None]:
    if n == 0:
        return [None, None]
    p = k / n
    z2 = Z95 * Z95
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = Z95 * math.sqrt(p * (1.0 - p) / n + z2 / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def run_episode(cls: str, idx: int, rng: random.Random, noisy: bool) -> dict[str, Any]:
    dtc, ff, planted = make_episode(cls, rng)
    sess = ts.build_session(dtc, ff, vehicle_id=VEHICLE_ID, sid=f"ep-{cls}-{idx}", now=0.0)
    baseline_top1 = sess.candidates[0].key == planted
    cel_ok = 0
    replies = 0
    while not sess.concluded and sess.turn < MAX_TURNS:
        cur = ts._next_candidate(sess)
        if cur is None:
            break
        truth = "fail" if cur.key == planted else "pass"
        answer = truth
        if noisy and rng.random() < FLIP_P_NOISY:
            answer = "pass" if truth == "fail" else "fail"
        reply = ts.apply_outcome(sess, answer, now=0.0)
        replies += 1
        cel_ok += 1 if (reply.get("cel_verification") or {}).get("passed") else 0
    ranked = ts._ranked(sess)
    final_top = next((c.key for c in ranked if c.status != "ruled_out"), None)
    supported = [c.key for c in sess.candidates if c.status == "supported"]
    if supported:
        final_top = supported[0]
    top2 = [c.key for c in ranked[:2]]
    return {
        "class": cls,
        "planted": planted,
        "dtc": dtc,
        "candidates": [c.key for c in sess.candidates],
        "baseline_top1": baseline_top1,
        "final_top": final_top,
        "top1_correct": final_top == planted,
        "top2_correct": planted in top2,
        "turns": sess.turn,
        "concluded_supported": bool(supported),
        "confident_wrong": bool(supported) and final_top != planted,
        "cel_passed_replies": cel_ok,
        "replies": replies,
    }


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    top1 = sum(r["top1_correct"] for r in rows)
    top2 = sum(r["top2_correct"] for r in rows)
    wrong_conf = sum(r["confident_wrong"] for r in rows)
    base = sum(r["baseline_top1"] for r in rows)
    turns = [r["turns"] for r in rows]
    cel_pass = sum(r["cel_passed_replies"] for r in rows)
    replies = sum(r["replies"] for r in rows)
    per_class = {}
    for cls in CLASSES:
        sub = [r for r in rows if r["class"] == cls]
        if not sub:
            continue
        per_class[cls] = {
            "n": len(sub),
            "top1_correct": sum(r["top1_correct"] for r in sub),
            "top2_correct": sum(r["top2_correct"] for r in sub),
            "confident_wrong": sum(r["confident_wrong"] for r in sub),
            "mean_turns": round(sum(r["turns"] for r in sub) / len(sub), 3),
        }
    return {
        "episodes": n,
        "top1_accuracy": round(top1 / n, 4),
        "top1_wilson95": wilson(top1, n),
        "top2_share": round(top2 / n, 4),
        "top2_wilson95": wilson(top2, n),
        "mean_turns_to_conclusion": round(sum(turns) / n, 3),
        "confident_wrong_share": round(wrong_conf / n, 4),
        "confident_wrong_wilson95": wilson(wrong_conf, n),
        "rules_only_top1_baseline": round(base / n, 4),
        "cel_pass_share_of_replies": round(cel_pass / replies, 4) if replies else None,
        "per_class": per_class,
    }


def run_variant(per_class: int, *, noisy: bool) -> dict[str, Any]:
    rng = random.Random(SEED_NOISY if noisy else SEED_CLEAN)
    rows = []
    for cls in CLASSES:
        for idx in range(per_class):
            rows.append(run_episode(cls, idx, rng, noisy))
    return {"flip_probability": FLIP_P_NOISY if noisy else 0.0, "seed": SEED_NOISY if noisy else SEED_CLEAN,
            "summary": summarise(rows)}


def _sha(path: Path) -> str | None:
    return run_manifest.sha256_file(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Triage dialogue eval (planted-fault oracle, no LLM).")
    ap.add_argument("--episodes-per-class", type=int, default=80)
    ap.add_argument("--out", default=str(ROOT / "results" / "triage" / "triage_eval.json"))
    args = ap.parse_args(argv)

    clean = run_variant(args.episodes_per_class, noisy=False)
    noisy = run_variant(args.episodes_per_class, noisy=True)
    result = {
        "schema": "vehiclegpt.triage_session_eval.v1",
        "method": "planted-fault oracle; deterministic dialogue; no LLM; F5 rules via service_features",
        "classes": list(CLASSES),
        "episodes_per_class": args.episodes_per_class,
        "clean": clean,
        "noisy": noisy,
        "limitations": [
            "Truthful oracle: measures dialogue logic and ranking updates, not real technician behaviour.",
            "cooling_subthreshold is a missed candidate by design; the loop cannot recover it.",
            "Freeze frames are synthetic; F5 thresholds are the shipped ones.",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    inputs = {
        "bench/eval_triage_session.py": _sha(Path(__file__).resolve()),
        "demo/triage_session.py": _sha(ROOT / "demo" / "triage_session.py"),
        "demo/service_features.py": _sha(ROOT / "demo" / "service_features.py"),
        "demo/catalogue.py": _sha(ROOT / "demo" / "catalogue.py"),
        "cel/verifier.py": _sha(ROOT / "cel" / "verifier.py"),
    }
    manifest_path = out.with_suffix("").with_name(out.stem + ".run-manifest.json")
    run_manifest.write_manifest(manifest_path, harness_path=Path(__file__).resolve(),
                                extra={"input_sha256": inputs, "eval": "triage_session",
                                       "episodes_per_class": args.episodes_per_class})
    print(json.dumps({"clean": clean["summary"]["top1_accuracy"], "noisy": noisy["summary"]["top1_accuracy"],
                      "out": str(out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
