"""Run the existing demo analytics on each loaded scenario store and check them against the oracles.

    python3 -m scenarios.oracle_check        # writes results/scenarios/oracle_check.md and .json

Each check names the tool, the oracle value, the observed value and a fixed tolerance. Tools are
read-only and unchanged: demo/tools.py is called through its public run() dispatcher. A check that
the tool cannot answer at all (no tool covers that signal or event) is reported as NOT COVERED,
not as a failure.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from demo import catalogue as cat  # noqa: E402
from demo import store as S  # noqa: E402
from demo import tools as T  # noqa: E402
from scenarios import load_direct as L  # noqa: E402
from scenarios import replay_store as RS  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ORACLE_DIR = os.path.join(HERE, "oracles")
RESULTS_DIR = os.path.join(ROOT, "results", "scenarios")
SCENARIOS = ["range_drop_2wk", "efficiency_drop", "adas_disengagements_yesterday", "battery_overheat",
             "city_vs_highway", "dtc_storm_someip_outage", "eight_weeks"]


def _oracle(name: str) -> dict:
    with open(os.path.join(ORACLE_DIR, f"{name}.json"), encoding="utf-8") as fh:
        return json.load(fh)


def _run(reader, name: str, tool: str, args: dict) -> dict:
    return T.run(reader, tool, args, L.vehicle_key(name))


def _check(rows: list, scenario: str, item: str, tool: str, expected, observed, rule: str,
           ok, note: str = "") -> None:
    if ok is None:
        status = "NOT COVERED"
    else:
        status = "PASS" if ok else "FAIL"
    rows.append({"scenario": scenario, "check": item, "tool": tool, "expected": expected,
                 "observed": observed, "rule": rule, "status": status, "note": note})


def _within(a, b, rel: float) -> bool:
    return abs(a - b) <= rel * max(abs(a), 1e-9)


def check_range_drop(rows: list, reader) -> None:
    name = "range_drop_2wk"
    o = _oracle(name)["answers"]
    ed = o["energy_decomposition"]
    env = _run(reader, name, "explain_change",
               {"signal": "range_km", "start_day": "2026-10-01", "end_day": "2026-10-14"})
    v = env["value"]
    drop_exp = o["range_drop_km"]
    _check(rows, name, "total range drop (km)", "explain_change", drop_exp,
           round(-v["delta_range_km"], 1), "within 2 %", _within(drop_exp, -v["delta_range_km"], 0.02))
    shares = {f["id"]: f["delta"] / v["delta"] * 100.0 for f in v["factors"] if v["delta"]}
    truth = {"speed_profile": ed["share_of_change_pct"]["motion"],
             "driving_style": ed["share_of_change_pct"]["inertia"],
             "hvac_kw": ed["share_of_change_pct"]["hvac"],
             "cold_deg": ed["share_of_change_pct"]["cold_battery"],
             "auxiliary_and_other": ed["share_of_change_pct"]["auxiliary"]}
    dominant = max(v["factors"], key=lambda f: abs(f["delta_range_km"]))["id"]
    top_truth = max(truth, key=lambda k: abs(truth[k]))
    _check(rows, name, "largest factor", "explain_change", top_truth, dominant,
           "same component as the generator's largest change", dominant == top_truth)
    for fid, label in (("hvac_kw", "HVAC share of change (%)"), ("cold_deg", "cold-battery share of change (%)"),
                       ("speed_profile", "speed-profile (motion) share of change (%)"),
                       ("driving_style", "acceleration share of change (%)"),
                       ("auxiliary_and_other", "auxiliary share of change (%)")):
        obs = shares.get(fid)
        exp = truth[fid]
        _check(rows, name, label, "explain_change", round(exp, 1),
               None if obs is None else round(obs, 1), "within 10 points",
               obs is not None and abs(obs - exp) <= 10,
               "same component definition as the generator's accounting (oracle energy_decomposition)")
    unexp = v.get("unexplained_energy_pct")
    _check(rows, name, "energy closure: unexplained share of measured change (%)", "explain_change",
           0.0, unexp, "at most 5 %", unexp is not None and abs(unexp) <= 5.0,
           "modelled components against SOC-measured energy, both weeks")
    soc_in_causes = any(f["id"] == "soc_shift" for f in v["factors"])
    _check(rows, name, "spurious factor: SoC difference in the cause set", "explain_change", False,
           soc_in_causes, "not a cause", not soc_in_causes,
           "SoC is a consequence of consumption (no charge within the week)")
    env = _run(reader, name, "signal_daily_mean",
               {"signal": "range_km", "start_day": "2026-10-01", "end_day": "2026-10-14"})
    series = env["value"] or []
    w1 = [val for _, val in series[:7]]
    w2 = [val for _, val in series[7:14]]
    m1, m2 = sum(w1) / len(w1), sum(w2) / len(w2)
    _check(rows, name, "week-1 mean range (km)", "signal_daily_mean", o["week1"]["mean_range_km"],
           round(m1, 1), "within 5 %", _within(o["week1"]["mean_range_km"], m1, 0.05))
    _check(rows, name, "week-2 mean range (km)", "signal_daily_mean", o["week2"]["mean_range_km"],
           round(m2, 1), "within 5 %", _within(o["week2"]["mean_range_km"], m2, 0.05))


def check_efficiency(rows: list, reader) -> None:
    name = "efficiency_drop"
    o = _oracle(name)["answers"]
    env = _run(reader, name, "largest_daily_drop",
               {"signal": "range_km", "start_day": "2026-10-01", "end_day": "2026-10-10"})
    v = env["value"] or {}
    exp_day = o["largest_daily_range_drop"]["date"]
    _check(rows, name, "day of largest range drop", "largest_daily_drop(range_km)", exp_day,
           v.get("day"), "exact date", v.get("day") == exp_day,
           "the range drop is the efficiency drop on the same day (see oracle)")
    _check(rows, name, "size of largest range drop (km)", "largest_daily_drop(range_km)",
           o["largest_daily_range_drop"]["drop_km"], v.get("drop"), "within 5 %",
           _within(o["largest_daily_range_drop"]["drop_km"], v.get("drop") or 0.0, 0.05))
    env = _run(reader, name, "largest_daily_drop",
               {"signal": "energy_kwh_100km", "start_day": "2026-10-01", "end_day": "2026-10-10",
                "direction": "rise"})
    v = env["value"] or {}
    exp_day = o["largest_efficiency_drop"]["date"]
    _check(rows, name, "day of largest efficiency drop, on energy (kWh/100 km)",
           "largest_daily_drop(energy_kwh_100km, direction=rise)", exp_day, v.get("day"), "exact date",
           v.get("day") == exp_day,
           "energy is worse when higher: direction rise; the day reached is reported")


def check_adas(rows: list, reader) -> None:
    name = "adas_disengagements_yesterday"
    o = _oracle(name)["answers"]
    env = _run(reader, name, "find_events",
               {"event_type": "ADAS_DISENGAGE", "start_day": o["yesterday_date"], "end_day": o["yesterday_date"]})
    times = env["value"] or []
    exp = [e["ts"][:16].replace("T", " ") for e in o["yesterday_events"]]
    _check(rows, name, "disengagements yesterday (count)", "find_events", o["yesterday_count"], len(times),
           "exact", len(times) == o["yesterday_count"])
    _check(rows, name, "disengagement times (minute)", "find_events", exp, times,
           "exact to the minute", times == exp,
           "the tool does not return reasons; reasons are checked from the oracle only")


def check_overheat(rows: list, reader) -> None:
    name = "battery_overheat"
    o = _oracle(name)["answers"]
    warn = next(s["ts"] for s in o["ordered_chain"] if s["step"] == "battery_overheat_warn_55c")
    exp_min = warn[:16].replace("T", " ")
    env = _run(reader, name, "pre_event_replay",
               {"event_type": "BATTERY_OVERHEAT_WARN", "day": o["date"], "window_s": 180})
    v = env["value"] or {}
    _check(rows, name, "overheat warning time (minute)", "pre_event_replay", exp_min, v.get("event_time"),
           "exact to the minute", v.get("event_time") == exp_min)
    _check(rows, name, "pre-event window frames at 1 Hz", "pre_event_replay", 181, v.get("frame_count"),
           "exact", v.get("frame_count") == 181)
    _check(rows, name, "pack temperature at warning (C)", "pre_event_replay", 55.0, v.get("peak_temp_c"),
           "peak at or above 55, within 0.5 C", v.get("peak_temp_c") is not None and 55.0 <= v["peak_temp_c"] <= 55.5)
    env = _run(reader, name, "list_anomalies", {"start_day": o["date"], "end_day": o["date"]})
    items = (env["value"] or {}).get("items", [])
    start = next((i["start_time"] for i in items if i["metric"] == "battery_temp_c"), None)
    dtc_min = next(s["ts"] for s in o["ordered_chain"] if s["step"] == "bms_dtc_P0A80_set")[:16].replace("T", " ")
    _check(rows, name, "temperature anomaly start (minute, vs 52 C DTC)", "list_anomalies", dtc_min, start,
           "within 1 minute", start is not None and abs(
               (dt.datetime.strptime(start, "%Y-%m-%d %H:%M") - dt.datetime.strptime(dtc_min, "%Y-%m-%d %H:%M"))
               .total_seconds()) <= 60)
    chain_env = _run(reader, name, "pre_event_replay",
                     {"event_type": "BATTERY_OVERHEAT_WARN", "day": o["date"], "window_s": 180,
                      "chain_window_s": 3600})
    chain = chain_env.get("chain") or []
    pump_exp = o["ordered_chain"][1]["ts"][:16].replace("T", " ")
    pump_obs = next((c["time"] for c in chain if c["kind"] == "someip" and "BatteryManagement" in c["text"]), None)
    _check(rows, name, "coolant pump service down before the warning", "pre_event_replay (chain)", pump_exp,
           pump_obs, "exact to the minute", pump_obs == pump_exp,
           "SOME/IP StopOffer of BatteryManagement, from the service records in the chain")
    dtc_exp = o["dtcs"][0]["ts"][:16].replace("T", " ")
    dtcs_env = _run(reader, name, "list_dtcs", {"start_day": o["date"], "end_day": o["date"]})
    dtc_obs = next((d["first_seen"] for d in (dtcs_env["value"] or {}).get("dtcs", [])
                    if d["code"] == "P0A80"), None)
    _check(rows, name, "BMS DTC P0A80 set", "list_dtcs", dtc_exp, dtc_obs, "exact to the minute",
           dtc_obs == dtc_exp)


def check_dtc_storm(rows: list, reader) -> None:
    name = "dtc_storm_someip_outage"
    o = _oracle(name)["answers"]
    day = o["date"]
    env = _run(reader, name, "list_dtcs", {"start_day": day, "end_day": day})
    got = sorted(d["code"] for d in (env["value"] or {}).get("dtcs", []))
    exp = sorted(d["dtc"] for d in o["dtc_set"])
    _check(rows, name, "U-code DTCs set", "list_dtcs", exp, got, "same set of codes", got == exp)
    active = sorted(d["code"] for d in (env["value"] or {}).get("dtcs", []) if d["active"])
    _check(rows, name, "active DTCs at end", "list_dtcs", o["active_dtcs_at_end"], active,
           "same set of codes", active == sorted(o["active_dtcs_at_end"]))
    env = _run(reader, name, "system_log_errors", {"start_day": day, "end_day": day})
    errs = (env["value"] or {}).get("errors")
    _check(rows, name, "QNX slog2 error burst (lines)", "system_log_errors", o["qnx_slog2_error_lines"], errs,
           "exact", errs == o["qnx_slog2_error_lines"])
    env = _run(reader, name, "service_availability", {"start_day": day, "end_day": day})
    outs = {x["service"]: x for x in (env["value"] or {}).get("outages", [])}
    for svc_exp in o["someip"]:
        if svc_exp["state"] != "down":
            continue
        want = svc_exp["ts"][:16].replace("T", " ")
        got_start = (outs.get(svc_exp["service"]) or {}).get("start")
        _check(rows, name, f"SOME/IP {svc_exp['service']} down (start)", "service_availability",
               want, got_start, "exact to the minute", got_start == want)
    bms_up = next(x["ts"][:16].replace("T", " ") for x in o["someip"]
                  if x["service"] == "BatteryManagement" and x["state"] == "up")
    got_end = (outs.get("BatteryManagement") or {}).get("end")
    _check(rows, name, "SOME/IP BatteryManagement outage end", "service_availability", bms_up, got_end,
           "exact to the minute", got_end == bms_up)


def check_city_highway(rows: list, reader) -> None:
    name = "city_vs_highway"
    o = _oracle(name)["answers"]
    env = _run(reader, name, "compare_modes",
               {"signal": "energy_kwh_100km", "start_day": "2026-10-01", "end_day": "2026-10-10"})
    v = env["value"] or {}
    _check(rows, name, "city kWh/100 km", "compare_modes", o["city"]["kwh_per_100km"], v.get("city"),
           "within 5 %", _within(o["city"]["kwh_per_100km"], v.get("city") or 0.0, 0.05),
           "tool averages per-minute values; oracle is distance-weighted")
    _check(rows, name, "highway kWh/100 km", "compare_modes", o["highway"]["kwh_per_100km"], v.get("highway"),
           "within 5 %", _within(o["highway"]["kwh_per_100km"], v.get("highway") or 0.0, 0.05),
           "tool averages per-minute values; oracle is distance-weighted")
    env = _run(reader, name, "trip_summary", {"start_day": "2026-10-01", "end_day": "2026-10-10"})
    v = env["value"] or {}
    _check(rows, name, "city-like trips (count)", "trip_summary", o["city"]["trips"],
           (v.get("urban_like") or {}).get("count"), "exact", (v.get("urban_like") or {}).get("count") == o["city"]["trips"])
    _check(rows, name, "highway-like trips (count)", "trip_summary", o["highway"]["trips"],
           (v.get("highway_like") or {}).get("count"), "exact",
           (v.get("highway_like") or {}).get("count") == o["highway"]["trips"])


def check_eight_weeks(rows: list, reader) -> None:
    name = "eight_weeks"
    o = _oracle(name)["answers"]
    env = _run(reader, name, "trip_summary", {"start_day": "2026-10-01", "end_day": "2026-11-25"})
    v = env["value"] or {}
    _check(rows, name, "trips over 56 days", "trip_summary", o["trip_count"], env.get("count"), "exact",
           env.get("count") == o["trip_count"])
    hw_expected = 28  # blocks 2 and 3 (days 14-41) carry one highway run per day
    _check(rows, name, "highway-like trips", "trip_summary", hw_expected,
           (v.get("highway_like") or {}).get("count"), "exact",
           (v.get("highway_like") or {}).get("count") == hw_expected,
           "one highway run per day in days 14-41 (28 trips)")
    env = _run(reader, name, "signal_daily_mean",
               {"signal": "range_km", "start_day": "2026-10-01", "end_day": "2026-11-25"})
    days = len(env.get("value") or [])
    _check(rows, name, "days with data in the store", "signal_daily_mean", 56, days, "exact", days == 56)


def run_all(write: bool = True, mode: str = "direct") -> dict:
    """mode "direct": stores built by load_direct. mode "replay": stores built by replaying the
    ingest timelines through the protocol adapters (scenarios/replay_store.py)."""
    rows: list = []
    load_info = {}
    for name in SCENARIOS:
        info = L.load(name) if mode == "direct" else RS.build(name)
        load_info[name] = info
        reader = S.Reader(info["db"], max_rows=10_000_000, max_ms=120_000)
        try:
            {"range_drop_2wk": check_range_drop, "efficiency_drop": check_efficiency,
             "adas_disengagements_yesterday": check_adas, "battery_overheat": check_overheat,
             "city_vs_highway": check_city_highway, "dtc_storm_someip_outage": check_dtc_storm,
             "eight_weeks": check_eight_weeks}[name](rows, reader)
        finally:
            reader.close()
    summary = {}
    for r in rows:
        s = summary.setdefault(r["scenario"], {"PASS": 0, "FAIL": 0, "NOT COVERED": 0})
        s[r["status"]] += 1
    out = {"rows": rows, "summary": summary, "loads": load_info, "mode": mode}
    if write:
        stem = "oracle_check" if mode == "direct" else "oracle_check_replay"
        os.makedirs(RESULTS_DIR, exist_ok=True)
        with open(os.path.join(RESULTS_DIR, f"{stem}.json"), "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1, default=str)
        with open(os.path.join(RESULTS_DIR, f"{stem}.md"), "w", encoding="utf-8") as fh:
            fh.write(render_md(out))
    return out


def render_md(out: dict) -> str:
    source = ("loaded directly into a demo-store SQLite file (`scenarios/load_direct.py`)"
              if out.get("mode", "direct") == "direct"
              else "replayed through the protocol adapters at maximum rate (`ingest/replay.py`), then reduced "
                   "to the demo-store tables (`scenarios/replay_store.py`)")
    lines = [f"# Scenario oracle check ({out.get('mode', 'direct')} store)", "",
             "Existing demo analytics (`demo/tools.py`) run on each scenario " + source + ". "
             "Oracles come from the engine's internal state (`scenarios/oracles/*.json`). "
             "Tolerances are fixed in `scenarios/oracle_check.py`.",
             "", "## Summary per scenario", "", "| Scenario | PASS | FAIL | NOT COVERED |", "|---|---:|---:|---:|"]
    for name in SCENARIOS:
        s = out["summary"].get(name, {"PASS": 0, "FAIL": 0, "NOT COVERED": 0})
        lines.append(f"| {name} | {s['PASS']} | {s['FAIL']} | {s['NOT COVERED']} |")
    lines += ["", "## Checks", "", "| Scenario | Check | Tool | Expected (oracle) | Observed | Rule | Result | Note |",
              "|---|---|---|---|---|---|---|---|"]
    for r in out["rows"]:
        lines.append("| {scenario} | {check} | {tool} | {expected} | {observed} | {rule} | {status} | {note} |".format(
            **{k: _cell(v) for k, v in r.items()}))
    return "\n".join(lines) + "\n"


def _cell(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False)[:160].replace("|", "/")
    return str(v).replace("|", "/")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("direct", "replay"), default="direct")
    args = ap.parse_args(argv)
    out = run_all(write=True, mode=args.mode)
    print(json.dumps(out["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
