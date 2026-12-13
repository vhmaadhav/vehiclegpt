"""Generate every scenario timeline and its ground-truth oracle in one pass.

    python3 -m scenarios.make_oracles [--only NAME ...] [--out-dir scenarios/out]

For each scenario in scenarios/yaml/ this runs the engine once (timeline + truth), writes
<out-dir>/<name>.jsonl and <out-dir>/<name>.truth.json, then derives the oracle answers in
scenarios/oracles/<name>.json. Oracle answers come from the engine's internal state. The
range-drop decomposition is a Shapley value over three factors (ambient, cabin HVAC, highway
share), computed by counterfactual runs of the same engine with the same seeds and noise off.
"""
from __future__ import annotations

import argparse
import copy
import glob
import itertools
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scenarios import engine as E  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
YAML_DIR = os.path.join(HERE, "yaml")
ORACLE_DIR = os.path.join(HERE, "oracles")


def _day_of(ts: float) -> int:
    return int((ts - E.BASE_TS) // E.DAY_S)


def _iso(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def _mid(span) -> float:
    if isinstance(span, (int, float)):
        return float(span)
    return (float(span[0]) + float(span[1])) / 2.0


def week_stats(trips: list, d0: int, d1: int) -> dict:
    sel = [t for t in trips if d0 <= _day_of(t["start_ts"]) <= d1]
    secs = sum(t["duration_s"] for t in sel)
    km = sum(t["distance_km"] for t in sel)
    energy = sum(t["energy_kwh"] for t in sel)
    rng = sum(t["mean_range_km"] * t["duration_s"] for t in sel if t["mean_range_km"] is not None)
    amb = sum(t["ambient_c"] * t["duration_s"] for t in sel)
    hvac = sum(t["hvac_kw"] * t["duration_s"] for t in sel)
    hw_km = sum(t["distance_km"] * t["highway_share"] for t in sel)
    return {
        "days": [d0, d1], "trips": len(sel),
        "mean_range_km": round(rng / secs, 3),
        "kwh_per_100km": round(energy / km * 100.0, 3),
        "distance_km": round(km, 3),
        "mean_ambient_c": round(amb / secs, 3),
        "mean_hvac_kw": round(hvac / secs, 3),
        "highway_km_share": round(hw_km / km, 4),
    }


def oracle_range_drop(scn: dict, truth: dict) -> dict:
    """Range drop week 1 -> week 2 and its Shapley decomposition over three factors."""
    w1 = week_stats(truth["trips"], 0, 6)
    w2 = week_stats(truth["trips"], 7, 13)
    drop = w1["mean_range_km"] - w2["mean_range_km"]
    p0, p1 = scn["phases"][0], scn["phases"][1]
    factors = ["ambient", "hvac", "highway"]

    def f_range(on: frozenset) -> float:
        s2 = copy.deepcopy(scn)
        ph = s2["phases"][1]
        if "ambient" not in on:
            ph["ambient_c"] = [_mid(p0["ambient_c"])] * 2
        if "hvac" not in on:
            ph["hvac_kw"] = [_mid(p0["hvac_kw"])] * 2
        if "highway" not in on:
            ph["trips"] = [("midday_urban" if t == "midday_highway" else t) for t in ph["trips"]]
        out = E.simulate(s2, emit=False, noise=False)["truth"]
        return week_stats(out["trips"], 7, 13)["mean_range_km"]

    cache: dict = {}

    def cf(on):
        key = frozenset(on)
        if key not in cache:
            cache[key] = f_range(key)
        return cache[key]

    n = len(factors)
    phi = {}
    for f in factors:
        others = [g for g in factors if g != f]
        acc = 0.0
        for k in range(len(others) + 1):
            for sub in itertools.combinations(others, k):
                w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
                acc += w * (cf(set(sub) | {f}) - cf(set(sub)))
        phi[f] = acc
    base_range = cf(set())
    full_range = cf(set(factors))
    cf_drop = base_range - full_range
    contrib = {f: -phi[f] for f in factors}
    names = {"ambient": "ambient_temperature", "hvac": "cabin_hvac_load", "highway": "highway_share"}
    energy = energy_decomposition(truth, drop)
    return {
        "week1": w1, "week2": w2,
        "range_drop_km": round(drop, 3),
        "range_drop_pct": round(drop / w1["mean_range_km"] * 100.0, 2),
        # Headline: the generator's own battery-energy components, the same definition the tool uses
        # (scenarios/energy_audit.py; demo/analytics.py energy_components_for_period).
        "decomposition_definition": ENERGY_DEFINITION,
        "energy_decomposition": energy,
        # Legacy: Shapley over three counterfactual engine reruns. Kept for transparency only; the
        # counterfactuals go through the range estimator (an EMA ratio), so they mix estimator and
        # physics effects and do not use the same components as the tool. See the definition above.
        "legacy_shapley_counterfactual": {
            "decomposition_km": {names[f]: round(contrib[f], 3) for f in factors},
            "decomposition_pct_of_week1_range": {names[f]: round(contrib[f] / w1["mean_range_km"] * 100.0, 2)
                                                 for f in factors},
            "counterfactual_total_km": round(cf_drop, 3),
            "residual_km": round(drop - cf_drop, 3),
            "counterfactual_cache_entries": len(cache),
        },
    }


ENERGY_DEFINITION = (
    "Battery energy per week split into five generator components, each integrated over every driving "
    "second from the engine's own power terms (truth-only accounting, scenarios/engine.py "
    "_drive_breakdown): motion (rolling and aerodynamic power over drivetrain efficiency), inertia "
    "(acceleration net of regeneration), cold battery (internal-resistance loss on driving power), "
    "auxiliary (base load and coolant pump), HVAC (cabin power). Per-100 km values use the truth "
    "distance. Each component's share of the change in consumption is its change divided by the change "
    "in total consumption; the range change is split with the same shares. The tool computes the same "
    "quantities from the stored emitted signals.")


def energy_decomposition(truth: dict, range_drop: float) -> dict:
    """Week 1 -> week 2 component changes from the generator's internal accounting."""
    bd = truth["energy_breakdown_kwh"]
    days = truth["days"]
    keys = ["rolling", "aero", "inertia", "cold_battery", "auxiliary", "pump", "hvac"]

    def week(days_idx):
        kwh = {k: 0.0 for k in keys}
        km = 0.0
        for d in days_idx:
            for k in keys:
                kwh[k] += bd[str(d)].get(k, 0.0)
            km += days[str(d)]["distance_km"]
        return kwh, km

    k1, km1 = week(range(0, 7))
    k2, km2 = week(range(7, 14))

    def comp(k):
        return {
            "motion": k["rolling"] + k["aero"],
            "inertia": k["inertia"],
            "cold_battery": k["cold_battery"],
            "auxiliary": k["auxiliary"] + k["pump"],
            "hvac": k["hvac"],
        }

    c1, c2 = comp(k1), comp(k2)
    per100_1 = {c: 100.0 * v / km1 for c, v in c1.items()}
    per100_2 = {c: 100.0 * v / km2 for c, v in c2.items()}
    total1 = sum(per100_1.values())
    total2 = sum(per100_2.values())
    d_total = total2 - total1
    out = {"week1": {"kwh": {c: round(v, 4) for c, v in c1.items()}, "distance_km": round(km1, 3),
                     "kwh_per_100km": {c: round(v, 4) for c, v in per100_1.items()},
                     "total_kwh_per_100km": round(total1, 4)},
           "week2": {"kwh": {c: round(v, 4) for c, v in c2.items()}, "distance_km": round(km2, 3),
                     "kwh_per_100km": {c: round(v, 4) for c, v in per100_2.items()},
                     "total_kwh_per_100km": round(total2, 4)},
           "delta_kwh_per_100km": {c: round(per100_2[c] - per100_1[c], 4) for c in per100_1},
           "delta_total_kwh_per_100km": round(d_total, 4)}
    shares = {c: (per100_2[c] - per100_1[c]) / d_total for c in per100_1}
    out["share_of_change"] = {c: round(v, 4) for c, v in shares.items()}
    # range change in the same sign convention as the tool: negative = range lost
    out["range_km_by_component"] = {c: round(-range_drop * shares[c], 3) for c in shares}
    out["share_of_change_pct"] = {c: round(100.0 * v, 2) for c, v in shares.items()}
    return out


def oracle_efficiency(truth: dict, scn: dict) -> dict:
    days = [truth["days"][str(d)] for d in range(scn["days"])]
    worst = None
    best_range = None
    for prev, cur in zip(days, days[1:]):
        inc = cur["kwh_per_100km"] - prev["kwh_per_100km"]
        if worst is None or inc > worst["increase_kwh_per_100km"]:
            worst = {"date": cur["date"], "day": cur["day"], "previous_date": prev["date"],
                     "previous_kwh_per_100km": prev["kwh_per_100km"],
                     "kwh_per_100km": cur["kwh_per_100km"],
                     "increase_kwh_per_100km": round(inc, 3)}
        rd = prev["mean_range_km"] - cur["mean_range_km"]
        if best_range is None or rd > best_range["drop_km"]:
            best_range = {"date": cur["date"], "day": cur["day"], "previous_mean_range_km": prev["mean_range_km"],
                          "mean_range_km": cur["mean_range_km"], "drop_km": round(rd, 3)}
    leak = [f for f in scn.get("faults", []) if f["type"] == "tyre_leak"]
    dtc = [d for d in truth["dtcs"] if d["dtc"] == "C0750"]
    return {
        "largest_efficiency_drop": worst,
        "largest_daily_range_drop": best_range,
        "daily_kwh_per_100km": {d["date"]: d["kwh_per_100km"] for d in days},
        "cause": {
            "tyre_leak_start": _iso(E.BASE_TS + int(leak[0]["day"]) * E.DAY_S + E._hm(leak[0]["time"])) if leak else None,
            "tyre_pressure_low_dtc": {"dtc": "C0750", "ts": _iso(dtc[0]["ts"])} if dtc else None,
            "headwind_ms_that_day": round(scn["phases"][[i for i, p in enumerate(scn["phases"]) if p["days"][0] <= worst["day"] <= p["days"][1]][0]].get("headwind_ms", [0, 0])[0], 2),
            "highway_cruise_kmh_that_day": "115-120 (fast_highway template)",
        },
    }


def oracle_adas(truth: dict) -> dict:
    yest = 2
    dis = truth["disengagements"]

    def on_day(d: int) -> list:
        return [{"ts": _iso(x["ts"]), "reason": x["reason"], "feature": x["feature"],
                 "speed_kmh": x["speed_kmh"]} for x in dis if _day_of(x["ts"]) == d]

    yesterday = on_day(yest)
    reasons: dict = {}
    for x in yesterday:
        reasons[x["reason"]] = reasons.get(x["reason"], 0) + 1
    return {
        "reference_ts": "2026-10-04T09:00:00Z",
        "yesterday_date": "2026-10-03",
        "yesterday_count": len(yesterday),
        "yesterday_by_reason": reasons,
        "yesterday_events": yesterday,
        "distractor_day_2026_10_02": on_day(1),
        "all_disengagements_count": len(dis),
    }


def oracle_overheat(truth: dict, scn: dict) -> dict:
    chain = truth["chain"]
    climb_start = truth["trips"][0]["start_ts"] + 5 * 60
    ordered = [
        {"step": "climb_start", "ts": _iso(climb_start)},
        {"step": "coolant_pump_service_down", "ts": _iso(chain["pump_service_down"])},
        {"step": "pack_temp_45c", "ts": _iso(chain["pack_45c"])},
        {"step": "bms_dtc_P0A80_set", "ts": _iso(chain["bms_dtc_p0a80"])},
        {"step": "battery_overheat_warn_55c", "ts": _iso(chain["overheat_warn_55c"])},
    ]
    ts_list = [chain["pump_service_down"], chain["pack_45c"], chain["bms_dtc_p0a80"],
               chain["overheat_warn_55c"]]
    return {
        "date": "2026-10-01",
        "ordered_chain": ordered,
        "chain_is_monotonic": all(a <= b for a, b in zip([climb_start] + ts_list, ts_list)),
        "warn_ts": _iso(chain["overheat_warn_55c"]),
        "pre_event_window_s": 180,
        "dtcs": [{"dtc": d["dtc"], "ts": _iso(d["ts"])} for d in truth["dtcs"]],
        "pack_temp_at_warn_c": 55.0,
    }


def oracle_city_highway(truth: dict) -> dict:
    out = {}
    for cls in ("city", "highway"):
        sel = [t for t in truth["trips"] if t["class"] == cls]
        km = sum(t["distance_km"] for t in sel)
        e = sum(t["energy_kwh"] for t in sel)
        out[cls] = {"trips": len(sel), "distance_km": round(km, 3),
                    "kwh_per_100km": round(e / km * 100.0, 3),
                    "mean_speed_kmh": round(sum(t["mean_speed_kmh"] * t["distance_km"] for t in sel) / km, 3)}
    out["trip_count_total"] = len(truth["trips"])
    out["labels"] = {t["trip_id"]: t["class"] for t in truth["trips"]}
    return out


def oracle_dtc_storm(truth: dict, recs: list) -> dict:
    slog = sum(1 for r in recs if r["protocol"] == "qnx")
    return {
        "date": "2026-10-01",
        "dtc_set": [{"dtc": d["dtc"], "ts": _iso(d["ts"]), "kind": d["kind"]} for d in truth["dtcs"]],
        "active_dtcs_at_end": truth["final"]["dtcs_active"],
        "qnx_slog2_error_lines": slog,
        "someip": [{"ts": _iso(s["ts"]), "service": s["service"], "state": s["state"]} for s in truth["someip"]],
        "coolant_pump_down_ts": _iso(truth["chain"]["pump_service_down"]) if "pump_service_down" in truth["chain"] else None,
    }


def oracle_eight_weeks(truth: dict, scn: dict) -> dict:
    blocks = []
    for lo, hi in ((0, 13), (14, 27), (28, 41), (42, 55)):
        blocks.append(week_stats(truth["trips"], lo, hi))
    km = sum(t["distance_km"] for t in truth["trips"])
    return {
        "days": 56,
        "trip_count": len(truth["trips"]),
        "total_distance_km": round(km, 3),
        "blocks_14_days": blocks,
    }


def build_one(path: str, out_dir: str) -> dict:
    scn = E.load_scenario(path)
    name = scn["name"]
    t0 = time.perf_counter()
    res = E.simulate(scn, account=True)
    gen_s = time.perf_counter() - t0
    recs, truth = res["records"], res["truth"]
    tl = os.path.join(out_dir, f"{name}.jsonl")
    E.write_jsonl(recs, tl)
    with open(os.path.join(out_dir, f"{name}.truth.json"), "w", encoding="utf-8") as fh:
        json.dump(truth, fh, indent=1, sort_keys=True, default=str)

    if name == "range_drop_2wk":
        answers = oracle_range_drop(scn, truth)
    elif name == "efficiency_drop":
        answers = oracle_efficiency(truth, scn)
    elif name == "adas_disengagements_yesterday":
        answers = oracle_adas(truth)
    elif name == "battery_overheat":
        answers = oracle_overheat(truth, scn)
    elif name == "city_vs_highway":
        answers = oracle_city_highway(truth)
    elif name == "dtc_storm_someip_outage":
        answers = oracle_dtc_storm(truth, recs)
    elif name == "eight_weeks":
        answers = oracle_eight_weeks(truth, scn)
    else:
        raise ValueError(f"no oracle defined for {name}")

    oracle = {
        "scenario": name,
        "description": scn.get("description", ""),
        "generator": {"engine_version": E.ENGINE_VERSION, "seed": scn["seed"], "days": scn["days"],
                      "start": "2026-10-01T00:00:00Z", "records": len(recs),
                      "generation_seconds": round(gen_s, 3), "timeline": os.path.relpath(tl, HERE),
                      "emit": scn.get("emit", {})},
        "answers": answers,
        "notes": ("Computed from the engine's internal state (noise-free truth), not by re-analysing "
                  "the timeline. The timeline itself carries sensor noise."),
    }
    if scn.get("reference_ts"):
        oracle["reference_ts"] = scn["reference_ts"]
    oracle_path = os.path.join(ORACLE_DIR, f"{name}.json")
    with open(oracle_path, "w", encoding="utf-8") as fh:
        json.dump(oracle, fh, indent=1, sort_keys=True, default=str)
    return {"name": name, "records": len(recs), "gen_seconds": round(gen_s, 3),
            "timeline": tl, "oracle": oracle_path}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "out"))
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(ORACLE_DIR, exist_ok=True)
    rows = []
    for path in sorted(glob.glob(os.path.join(YAML_DIR, "*.yaml"))):
        name = os.path.splitext(os.path.basename(path))[0]
        scn_name = E.load_scenario(path)["name"]
        if args.only and scn_name not in args.only and name not in args.only:
            continue
        row = build_one(path, args.out_dir)
        rows.append(row)
        print(json.dumps(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
