"""Sensitivity of v2.2 verdicts to the tolerance choice. Descriptive; never a headline.

Headline (v2.2): expected.tol from key v1.1 (= v1 value), tolerance = max(tol, half displayed unit).
Compared with:
  * withdrawn_2sigma: tol replaced by 2 x generator driving sigma (speed 18, energy 1.2, temp 0.4, soc 0,
    range 0). Rejected in spec A1 because it is not measurement uncertainty;
  * half_unit_only: tol = 0 on value items (displayed-digit rule only).

Usage: python3 bench/heldout_r2/sensitivity_v22.py
"""
import copy
import json
import os

import score_v2 as s2

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = os.path.join(HERE, "data", "private", "answer_key_v1_1.jsonl")
RESULTS = os.path.join(HERE, "records", "A1_v1", "r2_heldout.jsonl")
OUT = os.path.join(HERE, "results", "a1_v2_provisional", "sensitivity.json")
VALUE_KINDS = ("daily_value", "daily_series", "largest_drop", "pre_event", "modes")
TWO_SIGMA = {"speed_kmh": 18.0, "energy_kwh_100km": 1.2, "battery_temp_c": 0.4,
             "soc_pct": 0.0, "range_km": 0.0}


def variant(keys, fn):
    out = copy.deepcopy(keys)
    for k in out:
        if k["kind"] in VALUE_KINDS and "tol" in k["expected"]:
            k["expected"]["tol"] = fn(k)
    return out


def compare(base, alt, name):
    flips = [{"id": i, "category": base[i]["category"], "kind": base[i]["kind"],
              "headline": base[i]["verdict"], name: alt[i]["verdict"], "alt_reason": alt[i]["reason"]}
             for i in base if alt[i]["verdict"] != base[i]["verdict"]]
    summ = {"alt_PASS": sum(r["verdict"] == "PASS" for r in alt.values()),
            "alt_PASS_or_PARTIAL": sum(r["verdict"] != "FAIL" for r in alt.values()),
            "verdict_changes": len(flips),
            "changes_to_pass": sum(f[name] == "PASS" and f["headline"] != "PASS" for f in flips),
            "changes_from_pass": sum(f["headline"] == "PASS" and f[name] != "PASS" for f in flips)}
    return summ, flips


def main():
    keys = [json.loads(line) for line in open(KEY, encoding="utf-8") if line.strip()]
    results = [json.loads(line) for line in open(RESULTS, encoding="utf-8") if line.strip()]
    base = {r["id"]: r for r in s2.score_items(keys, results)}
    two = {r["id"]: r for r in s2.score_items(
        variant(keys, lambda k: TWO_SIGMA[k["evidence"]["signal"]]), results)}
    half = {r["id"]: r for r in s2.score_items(variant(keys, lambda k: 0.0), results)}
    s_two, f_two = compare(base, two, "withdrawn_2sigma")
    s_half, f_half = compare(base, half, "half_unit_only")
    head = {"PASS": sum(r["verdict"] == "PASS" for r in base.values()),
            "PASS_or_PARTIAL": sum(r["verdict"] != "FAIL" for r in base.values())}
    out = {"description": "Sensitivity only. Headline = v2.2 with key v1.1 tolerances.",
           "headline": head, "withdrawn_2sigma": s_two, "half_unit_only": s_half,
           "changes_withdrawn_2sigma": f_two, "changes_half_unit_only": f_half}
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print(json.dumps({"headline": head, "withdrawn_2sigma": s_two, "half_unit_only": s_half}))


if __name__ == "__main__":
    main()
