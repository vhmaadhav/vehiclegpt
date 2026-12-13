"""Oracle verdicts for the eight Brief 5 questions.

Each check reads the /api/ask response (its envelope `value`, `args`, `status`, `path`) and the
noise-free oracle written by demo/brief5/build.py. Numbers use the relative tolerances below; dates
and event lists must match exactly (minute resolution for event times, which the store keeps).

Verdicts: PASS (every check holds), PARTIAL (numbers hold, a claim or a list is incomplete), FAIL
(a number, date or list is wrong), NO ANSWER (the tool refused or errored).
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ORACLE_PATH = os.path.join(HERE, "oracle.json")

TOL = {"range_mean": 0.02, "range_drop": 0.03, "energy_mean": 0.03, "temp_c": 0.5}

QUESTIONS = (
    ("q1", "Why has my driving range reduced over the last two weeks?"),
    ("q2", "When did energy efficiency show the largest drop?"),
    ("q3", "Show all ADAS disengagement events from yesterday."),
    ("q4", "What happened before the battery overheating warning?"),
    ("q5", "Compare energy consumption between city and highway driving."),
    ("q6", "Which fault codes are active and what do they mean?"),
    ("q7", "Were there any SOME/IP service outages today?"),
    ("q8", "Any system log errors before the overheat warning?"),
)


def load_oracle(path: str = ORACLE_PATH) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _rel_ok(got, want, tol: float) -> bool:
    if got is None or want is None:
        return False
    return abs(got - want) <= tol * max(abs(want), 1e-9)


def _verdict(checks: list) -> str:
    """checks: list of (name, ok: bool, critical: bool)."""
    if all(ok for _, ok, _ in checks):
        return "PASS"
    if any(not ok and crit for _, ok, crit in checks):
        return "FAIL"
    return "PARTIAL"


def _env(resp: dict) -> dict:
    return resp.get("envelope") or {}


def judge(key: str, resp: dict, oracle: dict) -> dict:
    """Return {verdict, checks: [{name, ok, critical, detail}], notes: [...]} for one question."""
    a = oracle["answers"]
    env = _env(resp)
    val = env.get("value")
    status = resp.get("status") or env.get("status")
    out = {"checks": [], "notes": []}

    def chk(name, ok, detail="", critical=True):
        out["checks"].append({"name": name, "ok": bool(ok), "critical": critical, "detail": detail})

    if status != "ok" or val is None:
        out["verdict"] = "NO ANSWER"
        out["notes"].append(f"status {status}: {resp.get('spoken', '')[:160]}")
        return out

    expected_shape = {"q1": dict, "q2": dict, "q3": list, "q4": dict, "q5": dict, "q6": dict, "q7": dict,
                      "q8": dict}[key]
    if not isinstance(val, expected_shape):
        chk("answer shape", False, f"{type(val).__name__} from family {resp.get('family')}")
        out["verdict"] = "FAIL"
        out["notes"].append("the answer came from a different tool than this question needs")
        return out

    if key == "q1":
        q = a["q1_range"]
        chk("mean range before (km)", _rel_ok(val.get("mean_target_a"), q["baseline"]["mean_range_km"], TOL["range_mean"]),
            f"{val.get('mean_target_a')} vs oracle {q['baseline']['mean_range_km']}")
        chk("mean range after (km)", _rel_ok(val.get("mean_target_b"), q["recent"]["mean_range_km"], TOL["range_mean"]),
            f"{val.get('mean_target_b')} vs oracle {q['recent']['mean_range_km']}")
        chk("range drop (km)", _rel_ok(-val.get("delta", 0.0), q["range_drop_km"], TOL["range_drop"]),
            f"{-val.get('delta', 0.0)} vs oracle {q['range_drop_km']}")
        ids = {f["id"]: f for f in (val.get("factors") or [])}
        chk("cold and cabin HVAC named", ("hvac_kw" in ids and "cold_deg" in ids),
            "factors: " + ", ".join(sorted(ids)))
        chk("highway (speed profile) is the largest factor",
            bool(ids) and max(ids.values(), key=lambda f: f["share_pct"])["id"] == "speed_profile",
            "oracle motion (highway, climb) is the largest kWh/100 km change", critical=False)
        out["notes"].append(f"unexplained {val.get('unexplained')} km ({val.get('unexplained_energy_pct')} % of energy)")

    elif key == "q2":
        q = a["q2_efficiency"]
        chk("date of largest efficiency drop", val.get("day") == q["date"],
            f"tool {val.get('day')} vs oracle {q['date']} (largest rise in consumption)")
        chk("size of the drop (kWh/100 km)", _rel_ok(val.get("drop"), q["delta_kwh_per_100km"], TOL["energy_mean"] + 0.02),
            f"{val.get('drop')} vs oracle {q['delta_kwh_per_100km']}")
        out["notes"].append(
            f"oracle: {q['date']} +{q['delta_kwh_per_100km']} kWh/100 km (runner-up {q['runner_up_date']} "
            f"+{q['runner_up_delta_kwh_per_100km']}); the largest fall in consumption is {q['largest_fall_date']}")

    elif key == "q3":
        q = a["q3_adas_yesterday"]
        got = sorted(val)
        want = sorted(e["ts"][:16].replace("T", " ") for e in q["events"])
        chk("event list (count and times)", got == want, f"tool {got} vs oracle {want}")
        out["notes"].append(f"reasons not in this answer's list (oracle by reason {q['by_reason']}); "
                            f"events on other days excluded: {q['other_days_count']}")

    elif key == "q4":
        q = a["q4_pre_overheat"]
        chk("warning time (minute)", str(val.get("event_time")) == q["warning_ts"][:16].replace("T", " "),
            f"{val.get('event_time')} vs {q['warning_ts']}")
        chk("pack temperature 180 s before warning",
            abs(val.get("start_temp_c", 0) - q["pack_temp_180s_before_warning_c"]) <= TOL["temp_c"],
            f"{val.get('start_temp_c')} vs {q['pack_temp_180s_before_warning_c']}")
        chk("peak temperature (threshold 55 C)",
            abs(val.get("peak_temp_c", 0) - q["pack_temp_at_warning_c"]) <= TOL["temp_c"],
            f"{val.get('peak_temp_c')} vs {q['pack_temp_at_warning_c']}")
        chain_txt = json.dumps(env.get("chain") or [], ensure_ascii=False)
        need = ["BatteryManagement", "QNX", "P0A80"]
        found = [n for n in need if n in chain_txt or (n == "QNX" and ("slog" in chain_txt or "QNX" in chain_txt))]
        chk("pre-event chain: pump outage, QNX burst, DTC P0A80", len(found) == len(need),
            f"found {found} of {need}", critical=False)
        out["notes"].append("the 180 s buffer holds the warning's lead-in; the chain covers the hour before it")

    elif key == "q5":
        q = a["q5_city_vs_highway"]
        c_want = q["city"]["kwh_per_100km_emitted_mean"]
        h_want = q["highway"]["kwh_per_100km_emitted_mean"]
        chk("city kWh/100 km", _rel_ok(val.get("city"), c_want, TOL["energy_mean"]), f"{val.get('city')} vs {c_want}")
        chk("highway kWh/100 km", _rel_ok(val.get("highway"), h_want, TOL["energy_mean"]),
            f"{val.get('highway')} vs {h_want}")

    elif key == "q6":
        q = a["q6_dtcs"]
        got = sorted(d["code"] for d in val.get("dtcs", []) if d.get("active"))
        want = sorted(d["dtc"] for d in q["active"])
        chk("active codes", got == want, f"tool {got} vs oracle {want}")
        out["notes"].append("the spoken line names three codes and counts the rest; the card lists every code")

    elif key == "q7":
        q = a["q7_someip_today"]
        outs = val.get("outages", [])
        chk("outage count", len(outs) == q["down_count"], f"{len(outs)} vs {q['down_count']}")
        want_starts = sorted((e["service"], e["ts"][:16].replace("T", " ")) for e in q["events"] if e["state"] == "down")
        got_starts = sorted((o["service"], o["start"]) for o in outs)
        chk("outage services and start minutes", got_starts == want_starts, f"{got_starts} vs {want_starts}")

    elif key == "q8":
        q = a["q8_qnx_before_warning"]
        chk("QNX error lines before the warning", val.get("errors") == q["count_before_warning"],
            f"{val.get('errors')} vs {q['count_before_warning']}")
        out["notes"].append("the tool counts the whole day window; no error follows the warning, so the count matches")

    checks = out["checks"]
    out["verdict"] = _verdict([(c["name"], c["ok"], c["critical"]) for c in checks]) if checks else "NO ANSWER"
    return out
