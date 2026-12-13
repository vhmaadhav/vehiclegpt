"""Compare the old gold and the new product output with the independent truth (truth.json).

Standalone: reads JSON only. Tolerances are the display precision of the product (1 dp for km and
kWh/100 km, 4 dp for coefficients, 0.25 sigma for the CUSUM peak, see the notes in A2_STRESS_DIFF.md).

Usage: python3 bench/stress_verify/compare.py [--truth truth.json] [--product product.json] [--out verdicts.json]
"""
from __future__ import annotations

import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
GOLD = os.path.join(ROOT, "data", "stress_100.jsonl")

TOL_KM = 0.11        # 1 dp displayed value plus one rounding step
TOL_MEAN = 0.051
TOL_R2 = 0.051
TOL_COEF = 0.0005    # stored trip means are 3 dp; raw-sample refit differs by ~2e-4 at most
TOL_PEAK = 0.25      # CUSUM peak is a sum of standardized residuals; see notes


def load_gold():
    out = {}
    with open(GOLD, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = r
    return out


def cmp_num(a, b, tol):
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


def explain_fields(value, is_range):
    """Key quantities of an explain_change value, in the same units the truth uses."""
    f = {}
    f["trip_count_total"] = value.get("trip_count_total")
    f["trip_count_a"] = value.get("trip_count_a")
    f["trip_count_b"] = value.get("trip_count_b")
    f["mean_range_a"] = value.get("mean_range_a")
    f["mean_range_b"] = value.get("mean_range_b")
    f["mean_energy_a"] = value.get("mean_energy_a")
    f["mean_energy_b"] = value.get("mean_energy_b")
    f["r_squared_pct"] = value.get("r_squared_pct")
    f["coefficients"] = value.get("coefficients")
    # "delta" is the factor's change in the target's own units; range-only schema keeps only delta_range_km
    # range target: km of range (delta_range_km, which older output also used); energy target: kWh/100 km
    if is_range:
        f["factors"] = {x["id"]: x.get("delta_range_km", x.get("delta")) for x in value.get("factors", [])}
        f["factor_range_only"] = []
    else:
        f["factors"] = {x["id"]: x.get("delta", None) for x in value.get("factors", [])}
        f["factor_range_only"] = [x["id"] for x in value.get("factors", []) if "delta" not in x]
    f["factor_unit"] = {x["id"]: x.get("unit") for x in value.get("factors", [])}
    f["unexplained"] = value.get("unexplained", value.get("unexplained_km"))
    f["target_unit"] = value.get("unit")
    f["delta"] = value.get("delta")
    return f


def compare_explain(truth, value, is_range):
    got = explain_fields(value, is_range)
    diffs = []
    for k in ("trip_count_total", "trip_count_a", "trip_count_b"):
        if got[k] != truth[k]:
            diffs.append((k, got[k], truth[k]))
    for k in ("mean_range_a", "mean_range_b", "mean_energy_a", "mean_energy_b"):
        if not cmp_num(got[k], truth[k], TOL_MEAN):
            diffs.append((k, got[k], round(truth[k], 3)))
    if is_range:
        if not cmp_num(value.get("delta_range_km"), truth["delta_range_km"], TOL_KM):
            diffs.append(("delta_range_km", value.get("delta_range_km"), round(truth["delta_range_km"], 3)))
    else:
        if not cmp_num(value.get("delta_energy"), truth["delta_energy"], TOL_MEAN):
            diffs.append(("delta_energy", value.get("delta_energy"), round(truth["delta_energy"], 3)))
    if not cmp_num(got["r_squared_pct"], truth["r_squared_pct"], TOL_R2):
        diffs.append(("r_squared_pct", got["r_squared_pct"], round(truth["r_squared_pct"], 3)))
    for k, v in truth["coefficients"].items():
        g = (got["coefficients"] or {}).get(k)
        if g is None or abs(g - v) > TOL_COEF:
            diffs.append((f"coef.{k}", g, round(v, 5)))
    for fid, v in truth["factors"].items():
        if fid not in got["factors"]:
            diffs.append((f"factor.{fid}", None, round(v, 3)))
            continue
        if fid in got["factor_range_only"]:
            diffs.append((f"factor.{fid}", "range-units only (no energy delta)", round(v, 3)))
            continue
        if not cmp_num(got["factors"][fid], v, TOL_KM):
            diffs.append((f"factor.{fid}", got["factors"][fid], round(v, 3)))
    if got["target_unit"] is not None:
        want = "km" if is_range else "kWh/100 km"
        if got["target_unit"] != want:
            diffs.append(("target_unit", got["target_unit"], want))
    # the parts must add up to the whole in the target's own units
    if got["factors"] and all(v is not None for v in got["factors"].values()):
        whole = value.get("delta_range_km") if is_range else value.get("delta_energy")
        parts = sum(got["factors"].values()) + (got["unexplained"] or 0.0)
        if not cmp_num(parts, whole, 0.15):
            diffs.append(("parts_sum_to_total", round(parts, 2), whole))
    if got["unexplained"] is None or not cmp_num(got["unexplained"], truth["unexplained_rounded_terms"], TOL_KM):
        diffs.append(("unexplained", got["unexplained"], truth["unexplained_rounded_terms"]))
    return diffs


def items_key(it):
    kind = it.get("detector_kind", it.get("kind"))
    return (kind, it["metric"], it["start_time"], it["end_time"], it["detected_time"])


def compare_anomalies(truth, value):
    diffs = []
    if value.get("hysteresis_count") != truth["hysteresis_count"]:
        diffs.append(("hysteresis_count", value.get("hysteresis_count"), truth["hysteresis_count"]))
    if value.get("cusum_count") != truth["cusum_count"]:
        diffs.append(("cusum_count", value.get("cusum_count"), truth["cusum_count"]))
    got = sorted((dict(it) for it in value.get("items", [])), key=lambda x: x["start_time"])
    want = sorted(truth["items"], key=lambda x: x["start_time"])
    if [items_key(x) for x in got] != [items_key(x) for x in want]:
        diffs.append(("items", [items_key(x) for x in got], [items_key(x) for x in want]))
        return diffs
    for g, w in zip(got, want):
        tol = TOL_PEAK if w["kind"] == "residual_cusum_drift" else 0.051
        if not cmp_num(g["peak_value"], w["peak_value"], tol):
            diffs.append(("peak_value", g["peak_value"], w["peak_value"]))
        if not cmp_num(g["threshold"], w["threshold"], 0.051):
            diffs.append(("threshold", g["threshold"], w["threshold"]))
    return diffs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", default=os.path.join(HERE, "truth.json"))
    ap.add_argument("--product", default=os.path.join(HERE, "product.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "verdicts.json"))
    args = ap.parse_args(argv)
    with open(args.truth, encoding="utf-8") as fh:
        truth = json.load(fh)
    with open(args.product, encoding="utf-8") as fh:
        product = json.load(fh)
    gold = load_gold()
    verdicts = {}
    for rid in sorted(truth):
        t = truth[rid]
        g_val = gold[rid]["gold_value"]
        p = product[rid]
        p_val = p["value"] or {}
        if t["kind"] == "explain_change":
            is_range = t["target"] == "range_km"
            old = compare_explain(t, g_val, is_range)
            new = compare_explain(t, p_val, is_range)
        else:
            old = compare_anomalies(t, g_val)
            new = compare_anomalies(t, p_val)
        verdicts[rid] = {
            "kind": t["kind"],
            "old_gold_wrong": bool(old),
            "old_diffs": old,
            "new_output_wrong": bool(new),
            "new_diffs": new,
            "args_match_gold": p["args"] == p["expected_args"],
            "status": p["status"],
        }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(verdicts, fh, indent=2, default=str)
    for rid, v in verdicts.items():
        print(rid, "old_wrong=", v["old_gold_wrong"], "new_wrong=", v["new_output_wrong"],
              "args_ok=", v["args_match_gold"])
        for d in v["old_diffs"][:6]:
            print("    old:", d)
        for d in v["new_diffs"][:6]:
            print("    new:", d)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
