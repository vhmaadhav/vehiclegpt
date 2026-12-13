"""Generate the Brief 5 demo timeline, its ingest form and its noise-free oracle.

    python3 -m demo.brief5.build            # writes scenarios/out/brief5_demo.* and demo/brief5/oracle.json

The scenario is scenarios/yaml/brief5_demo.yaml. The oracle answers come from the engine's
internal state (truth, account=True), never from re-analysing the emitted timeline. The timeline
is converted to the ingest replay format by scenarios/to_ingest.py (the converter's report must
show zero unmapped keys; checked here).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scenarios import engine as E  # noqa: E402
from scenarios import to_ingest as TI  # noqa: E402

NAME = "brief5_demo"
HERE = os.path.dirname(os.path.abspath(__file__))
YAML = os.path.join(ROOT, "scenarios", "yaml", f"{NAME}.yaml")
OUT_DIR = os.path.join(ROOT, "scenarios", "out")
ORACLE_PATH = os.path.join(HERE, "oracle.json")

# Reference clock (see catalogue.DEFAULT_REFERENCE_TS["brief5"]).
TODAY_DAY = 20          # 2026-10-21
YESTERDAY_DAY = 19      # 2026-10-20
BASELINE = (6, 12)      # 2026-10-07 .. 2026-10-13 (first half of the last two weeks)
RECENT = (13, 20)      # 2026-10-14 .. 2026-10-21 (second half)
EFFICIENCY_DAY = 9      # 2026-10-10 (headwind day)


def _iso(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def _day(ts: float) -> int:
    return int((ts - E.BASE_TS) // E.DAY_S)


def _window_trips(trips: list, d0: int, d1: int) -> list:
    return [t for t in trips if d0 <= _day(t["start_ts"]) <= d1]


def _window(trips: list, d0: int, d1: int) -> dict:
    sel = _window_trips(trips, d0, d1)
    km = sum(t["distance_km"] for t in sel)
    energy = sum(t["energy_kwh"] for t in sel)
    secs = sum(t["duration_s"] for t in sel)
    rng = sum(t["mean_range_km"] * t["duration_s"] for t in sel if t["mean_range_km"] is not None)
    return {
        "trips": len(sel),
        "distance_km": round(km, 3),
        "kwh_per_100km": round(energy / km * 100.0, 3),
        "mean_range_km": round(rng / secs, 2),
    }


def _component_kwh(breakdown: dict, days: range) -> dict:
    """Battery energy by generator component over a set of days, grouped into five factors."""
    tot = {"motion": 0.0, "inertia": 0.0, "cold_battery": 0.0, "auxiliary": 0.0, "hvac": 0.0}
    for d in days:
        dd = breakdown.get(str(d), {})
        tot["motion"] += dd.get("rolling", 0.0) + dd.get("aero", 0.0) + dd.get("grade", 0.0) \
            + dd.get("drivetrain_loss", 0.0)
        tot["inertia"] += dd.get("inertia", 0.0)
        tot["cold_battery"] += dd.get("cold_battery", 0.0)
        tot["auxiliary"] += dd.get("auxiliary", 0.0) + dd.get("pump", 0.0)
        tot["hvac"] += dd.get("hvac", 0.0)
    return {k: round(v, 4) for k, v in tot.items()}


def emitted_energy_stats(scn: dict, truth: dict) -> dict:
    """Noise-free emitted consumption signal (Vehicle.Demo.Energy.ConsumptionPer100km, vhal).

    The store's tools average this signal (one value per sample), so the oracle uses the same
    quantity: the engine run with noise off, not the trip totals. Returns the daily means and the
    means over the samples inside each trip class's windows."""
    nn = E.simulate(scn, noise=False)["records"]
    e_path = E.SIG["energy"][0]
    samples = [(r["ts"], float(r["payload"]["value"])) for r in nn
               if r["protocol"] == "vhal" and r["payload"].get("vss") == e_path]
    day_vals: dict = {}
    cls_vals = {"city": [], "highway": [], "mixed": []}
    for t in truth["trips"]:           # driving samples only, as the store's per-minute samples are
        lo, hi = t["start_ts"], t["end_ts"]
        inside = [(ts, v) for ts, v in samples if lo <= ts <= hi]
        cls_vals[t["class"]].extend(v for _, v in inside)
        for ts, v in inside:
            day_vals.setdefault(_day(ts), []).append(v)
    daily = {d: sum(v) / len(v) for d, v in day_vals.items()}
    pack_path = E.SIG["pack_temp"][0]
    pack = [(ts, float(r_v)) for ts, r_v in
            ((r["ts"], r["payload"]["value"]) for r in nn if r["protocol"] == "vhal" and r["payload"].get("vss") == pack_path)]
    return {"pack_samples": pack, "daily": daily,
            "class_mean": {k: (round(sum(v) / len(v), 3) if v else None) for k, v in cls_vals.items()},
            "class_samples": {k: len(v) for k, v in cls_vals.items()}}


def build_oracle(scn: dict, truth: dict, recs: list) -> dict:
    trips = truth["trips"]
    em = emitted_energy_stats(scn, truth)
    days = truth["days"]
    breakdown = truth.get("energy_breakdown_kwh", {})
    day_km = {int(d): v["distance_km"] for d, v in days.items()}

    # Q1: range drop over the last two weeks, and the energy-closure split (truth-only).
    base = _window(trips, *BASELINE)
    rec = _window(trips, *RECENT)
    base_kwh = _component_kwh(breakdown, range(BASELINE[0], BASELINE[1] + 1))
    rec_kwh = _component_kwh(breakdown, range(RECENT[0], RECENT[1] + 1))
    base_km = sum(day_km[d] for d in range(BASELINE[0], BASELINE[1] + 1))
    rec_km = sum(day_km[d] for d in range(RECENT[0], RECENT[1] + 1))
    comp_delta = {k: round(rec_kwh[k] / rec_km * 100.0 - base_kwh[k] / base_km * 100.0, 3)
                  for k in base_kwh}
    ambient_base = sum(trips_i["ambient_c"] * trips_i["duration_s"] for trips_i in _window_trips(trips, *BASELINE))
    ambient_recent = sum(t["ambient_c"] * t["duration_s"] for t in _window_trips(trips, *RECENT))
    secs_b = sum(t["duration_s"] for t in _window_trips(trips, *BASELINE))
    secs_r = sum(t["duration_s"] for t in _window_trips(trips, *RECENT))
    hw_b = sum(t["distance_km"] * t["highway_share"] for t in _window_trips(trips, *BASELINE)) / base["distance_km"]
    hw_r = sum(t["distance_km"] * t["highway_share"] for t in _window_trips(trips, *RECENT)) / rec["distance_km"]
    q1 = {
        "baseline_days": [_iso(E.BASE_TS + BASELINE[0] * E.DAY_S)[:10], _iso(E.BASE_TS + BASELINE[1] * E.DAY_S)[:10]],
        "recent_days": [_iso(E.BASE_TS + RECENT[0] * E.DAY_S)[:10], _iso(E.BASE_TS + RECENT[1] * E.DAY_S)[:10]],
        "baseline": base,
        "recent": rec,
        "range_drop_km": round(base["mean_range_km"] - rec["mean_range_km"], 2),
        "range_drop_pct": round((base["mean_range_km"] - rec["mean_range_km"]) / base["mean_range_km"] * 100.0, 2),
        "mean_ambient_c": {"baseline": round(ambient_base / secs_b, 2), "recent": round(ambient_recent / secs_r, 2)},
        "highway_km_share": {"baseline": round(hw_b, 3), "recent": round(hw_r, 3)},
        "kwh_per_100km_change_by_factor": comp_delta,
        "largest_factor": max(comp_delta, key=lambda k: comp_delta[k]),
        "note": ("motion includes the highway share and the 6 % climb of the recent window; the cold "
                 "effect shows in cold_battery, hvac and the ambient means"),
    }

    # Q2: largest one-day efficiency drop = largest one-day rise in the emitted consumption signal.
    daily = em["daily"]
    days_sorted = sorted(daily)
    steps = [(daily[d] - daily[d - 1], d) for d in days_sorted if d - 1 in daily]
    # daily means are over driving samples; a day with no driving has no mean and no step
    steps.sort(key=lambda x: -x[0])
    (dmax, dday), (rdelta, rday) = steps[0], steps[1]
    falls = min(steps, key=lambda x: x[0])
    q2 = {
        "date": _iso(E.BASE_TS + dday * E.DAY_S)[:10],
        "signal_before": round(daily[dday - 1], 3),
        "signal_after": round(daily[dday], 3),
        "delta_kwh_per_100km": round(dmax, 3),
        "runner_up_date": _iso(E.BASE_TS + rday * E.DAY_S)[:10],
        "runner_up_delta_kwh_per_100km": round(rdelta, 3),
        "largest_fall_date": _iso(E.BASE_TS + falls[1] * E.DAY_S)[:10],
        "largest_fall_kwh_per_100km": round(falls[0], 3),
        "trip_weighted_kwh_per_100km": {
            "before": days[str(dday - 1)]["kwh_per_100km"], "after": days[str(dday)]["kwh_per_100km"]},
    }

    # Q3: ADAS disengagements yesterday.
    yday = [d for d in truth["disengagements"] if _day(d["ts"]) == YESTERDAY_DAY]
    q3 = {
        "date": days[str(YESTERDAY_DAY)]["date"],
        "count": len(yday),
        "by_reason": {r: sum(1 for d in yday if d["reason"] == r)
                      for r in sorted({d["reason"] for d in yday})},
        "events": [{"ts": _iso(d["ts"]), "feature": d["feature"], "reason": d["reason"],
                    "speed_kmh": d["speed_kmh"]} for d in yday],
        "other_days_count": sum(1 for d in truth["disengagements"] if _day(d["ts"]) != YESTERDAY_DAY),
    }

    # Q4: what happened before the overheat warning.
    warn = truth["chain"]["overheat_warn_55c"]
    climb = [t for t in trips if _day(t["start_ts"]) == TODAY_DAY and t["template"] == "climb_run"][0]
    qnx_before = [r["ts"] for r in recs if r["protocol"] == "qnx" and r["ts"] < warn]
    chain = [
        {"ts": _iso(climb["start_ts"]), "what": "climb trip starts (6 % grade, 118-120 km/h)"},
        {"ts": _iso(truth["chain"]["pump_service_down"]),
         "what": "coolant pump SOME/IP service BatteryManagement stops offering (StopOffer)"},
        {"ts": _iso(truth["chain"]["pack_45c"]), "what": "pack temperature passes 45 C"},
        {"ts": _iso(truth["chain"]["bms_dtc_p0a80"]), "what": "DTC P0A80 set (pack at 52 C held 30 s)"},
        {"ts": _iso(warn), "what": "BATTERY_OVERHEAT_WARN (pack at 55 C)"},
    ]
    pack_t = em["pack_samples"]
    def pack_at(ts):
        vals = [v for t_, v in pack_t if t_ <= ts]
        return round(vals[-1], 2) if vals else None
    q4 = {
        "pack_temp_180s_before_warning_c": pack_at(warn - 180),
        "pack_temp_at_warning_c": pack_at(warn),
        "warning_ts": _iso(warn),
        "pump_service_down_ts": _iso(truth["chain"]["pump_service_down"]),
        "chain": chain,
        "qnx_errors_before_warning": len(qnx_before),
    }

    # Q5: city and highway energy over the whole timeline.
    def mode_stats(cls: str) -> dict:
        sel = [t for t in trips if t["class"] == cls]
        km = sum(t["distance_km"] for t in sel)
        return {"trips": len(sel), "distance_km": round(km, 3),
                "kwh_per_100km": round(sum(t["energy_kwh"] for t in sel) / km * 100.0, 3)}

    q5 = {"window_days": [0, int(scn["days"]) - 1],
          "city": {"kwh_per_100km_emitted_mean": em["class_mean"]["city"], **mode_stats("city")},
          "highway": {"kwh_per_100km_emitted_mean": em["class_mean"]["highway"], **mode_stats("highway")},
          "mixed_trips": mode_stats("mixed")["trips"]}

    # Q6: fault codes active at the reference time (none is cleared in this timeline).
    q6 = {"date": days[str(TODAY_DAY)]["date"], "active": sorted(
        [{"dtc": d["dtc"], "ts": _iso(d["ts"]), "kind": d["kind"]} for d in truth["dtcs"]],
        key=lambda x: x["ts"])}

    # Q7: SOME/IP service outages today.
    today = [s for s in truth["someip"] if _day(s["ts"]) == TODAY_DAY]
    q7 = {"date": days[str(TODAY_DAY)]["date"],
          "down_count": sum(1 for s in today if s["state"] == "down"),
          "events": [{"ts": _iso(s["ts"]), "service": s["service"], "state": s["state"]} for s in today],
          "services_with_outage": sorted({s["service"] for s in today if s["state"] == "down"})}

    # Q8: system log errors before the overheat warning.
    qnx_all = [r for r in recs if r["protocol"] == "qnx"]
    bursts = {}
    for r in qnx_before:
        key = _iso(r)[:16]
        bursts[key] = bursts.get(key, 0) + 1
    q8 = {"count_before_warning": len(qnx_before), "count_total_today": len([r for r in qnx_all if _day(r["ts"]) == TODAY_DAY]),
          "bursts_before_warning": [{"minute": k, "count": v} for k, v in sorted(bursts.items())],
          "first_ts": _iso(qnx_before[0]) if qnx_before else None, "last_ts": _iso(qnx_before[-1]) if qnx_before else None}

    oracle = {
        "scenario": NAME,
        "reference_ts": scn["reference_ts"],
        "today": days[str(TODAY_DAY)]["date"],
        "yesterday": days[str(YESTERDAY_DAY)]["date"],
        "generator": {"engine_version": E.ENGINE_VERSION, "seed": scn["seed"], "days": scn["days"],
                      "records": len(recs)},
        "answers": {"q1_range": q1, "q2_efficiency": q2, "q3_adas_yesterday": q3, "q4_pre_overheat": q4,
                    "q5_city_vs_highway": q5, "q6_dtcs": q6, "q7_someip_today": q7, "q8_qnx_before_warning": q8},
        "notes": ("Computed from the engine's internal state (noise-free truth). The Q1 factor split uses the "
                  "truth-only energy breakdown (account=True), not the emitted signals."),
    }
    return oracle


def build(out_dir: str = OUT_DIR, oracle_path: str = ORACLE_PATH) -> dict:
    scn = E.load_scenario(YAML)
    t0 = time.perf_counter()
    res = E.simulate(scn, account=True)
    gen_s = time.perf_counter() - t0
    recs, truth = res["records"], res["truth"]
    os.makedirs(out_dir, exist_ok=True)
    tl = os.path.join(out_dir, f"{NAME}.jsonl")
    E.write_jsonl(recs, tl)
    with open(os.path.join(out_dir, f"{NAME}.truth.json"), "w", encoding="utf-8") as fh:
        json.dump(truth, fh, indent=1, sort_keys=True, default=str)
    ingest, report = TI.convert(recs)
    if report.get("unmapped_keys") or any(report.get("unmapped", {}).values() if isinstance(report.get("unmapped"), dict) else []):
        raise RuntimeError(f"converter left neutral keys unmapped: {report}")
    ing = os.path.join(out_dir, f"{NAME}.ingest.jsonl")
    with open(ing, "w", encoding="utf-8") as fh:
        for rec in ingest:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
    oracle = build_oracle(scn, truth, recs)
    oracle["generator"]["generation_seconds"] = round(gen_s, 3)
    with open(oracle_path, "w", encoding="utf-8") as fh:
        json.dump(oracle, fh, indent=1, sort_keys=True)
    return {"timeline": tl, "ingest": ing, "records": len(recs), "ingest_records": len(ingest),
            "converter_report_keys": sorted(report.keys()), "oracle": oracle_path}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--oracle", default=ORACLE_PATH)
    args = ap.parse_args(argv)
    print(json.dumps(build(args.out_dir, args.oracle), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
