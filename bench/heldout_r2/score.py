"""Automatic scoring for the held-out R2 set.

Input: the answer key (data/private/answer_key.jsonl) and the results written by run_on_pi.py
(one JSON object per line). Output: accuracy with a Wilson 95 % CI overall and per category,
latency p50/p95/p99 per latency_class, and the route mix.

Judging rules are documented in rubric.json (automatic_scoring). Judge is deterministic.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter, defaultdict

OK_STATUSES = ("ok", "partial_coverage")
Z95 = 1.959963984540054


def wilson_ci(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def percentile(values: list[float], q: float) -> float | None:
    """Linear interpolation between order statistics (same as numpy's default)."""
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return float(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo))


def _numbers(obj) -> list[float]:
    out: list[float] = []
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, dict):
        for v in obj.values():
            out += _numbers(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out += _numbers(v)
    return out


def _within(x: float, target: float, tol: float) -> bool:
    return abs(x - target) <= tol + 1e-9


def judge(key: dict, res: dict) -> dict:
    """Return {"correct": bool, "reason": str} for one item."""
    kind = key["kind"]
    exp = key["expected"]
    if res.get("error"):
        return {"correct": False, "reason": "error: " + str(res["error"])[:120]}
    if kind == "can_class":
        got = res.get("can_class")
        ok = got == exp["class"]
        return {"correct": ok, "reason": f"class {got} vs {exp['class']}"}
    status = res.get("status")
    if key.get("abstain_expected"):
        ok = status not in OK_STATUSES
        return {"correct": ok, "reason": f"status {status} (abstain expected)"}
    if status not in OK_STATUSES:
        return {"correct": False, "reason": f"not answered: status {status}"}
    env = res.get("envelope") or {}
    val = env.get("value")
    count = env.get("count")
    if kind == "daily_value":
        for row in (val or []):
            if row[0] == exp["day"] and _within(float(row[1]), exp["value"], exp["tol"]):
                return {"correct": True, "reason": "day value within tolerance"}
        return {"correct": False, "reason": "day value missing or outside tolerance"}
    if kind == "daily_series":
        got = {row[0]: float(row[1]) for row in (val or [])}
        for day, v in exp["series"]:
            if day not in got or not _within(got[day], v, exp["tol"]):
                return {"correct": False, "reason": f"day {day} missing or outside tolerance"}
        return {"correct": True, "reason": f"all {len(exp['series'])} days within tolerance"}
    if kind == "event_count":
        ok = count == exp["count"]
        return {"correct": ok, "reason": f"count {count} vs {exp['count']}"}
    if kind == "largest_drop":
        ok = isinstance(val, dict) and val.get("day") == exp["day"] and \
            _within(float(val.get("drop", 1e9)), exp["drop"], exp["tol"])
        return {"correct": bool(ok), "reason": "largest drop day and size"}
    if kind == "episode_days":
        blob = json.dumps(val, sort_keys=True)
        missing = [d for d in exp["days"] if d not in blob]
        return {"correct": not missing, "reason": f"missing episode days {missing}" if missing else "all episode days listed"}
    if kind == "pre_event":
        ok = any(_within(x, exp["value"], exp["tol"]) for x in _numbers(val))
        return {"correct": ok, "reason": "pre-event mean within tolerance" if ok else "no value within tolerance"}
    if kind == "explain":
        sig = exp.get("signal", "range_km")
        pre = "mean_range" if sig == "range_km" else "mean_energy"
        dl = "delta_range_km" if sig == "range_km" else "delta_energy"
        if not isinstance(val, dict) or pre + "_a" not in val or pre + "_b" not in val:
            return {"correct": False, "reason": "decomposition missing"}
        ma, mb = float(val[pre + "_a"]), float(val[pre + "_b"])
        delta = float(val.get(dl, mb - ma))
        sign = "flat" if abs(delta) < 0.5 else ("fell" if delta < 0 else "rose")
        if sign != exp["sign"]:
            return {"correct": False, "reason": f"sign {sign} vs {exp['sign']}"}
        for got, want in ((ma, exp["mean_a"]), (mb, exp["mean_b"])):
            floor = 1.0
            if abs(got - want) > max(floor, exp["tol_rel"] * abs(want)):
                return {"correct": False, "reason": "period mean outside tolerance"}
        return {"correct": True, "reason": "sign and period means match"}
    if kind == "modes":
        nums = _numbers(val)
        ok = any(_within(x, exp["city"], exp["tol"]) for x in nums) and \
            any(_within(x, exp["highway"], exp["tol"]) for x in nums)
        return {"correct": ok, "reason": "both mode means present" if ok else "mode means missing"}
    return {"correct": False, "reason": f"unknown kind {kind}"}


def score(keys: list[dict], results: list[dict]) -> dict:
    by_id = {r["id"]: r for r in results}
    rows = []
    missing = []
    for key in keys:
        res = by_id.get(key["id"])
        if res is None:
            missing.append(key["id"])
            res = {"id": key["id"], "error": "no result"}
        j = judge(key, res)
        rows.append({"id": key["id"], "category": key["category"], "latency_class": key["latency_class"],
                     "route": res.get("route", "none"), "latency_ms": res.get("latency_ms"),
                     "correct": j["correct"], "reason": j["reason"]})
    n = len(rows)
    k = sum(r["correct"] for r in rows)
    lo, hi = wilson_ci(k, n)
    cats: dict[str, dict] = {}
    for c in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == c]
        kc = sum(r["correct"] for r in sub)
        cl, ch = wilson_ci(kc, len(sub))
        cats[c] = {"n": len(sub), "correct": kc, "accuracy": round(kc / len(sub), 4),
                   "wilson95": [round(cl, 4), round(ch, 4)]}
    lat: dict[str, dict] = {}
    for lc in sorted({r["latency_class"] for r in rows}):
        vals = [float(r["latency_ms"]) for r in rows if r["latency_class"] == lc and r["latency_ms"] is not None]
        lat[lc] = {"n": len(vals), "p50_ms": percentile(vals, 50), "p95_ms": percentile(vals, 95),
                   "p99_ms": percentile(vals, 99)}
    route = Counter(r["route"] for r in rows)
    route_by_cat: dict[str, dict] = defaultdict(dict)
    for c in cats:
        route_by_cat[c] = dict(Counter(r["route"] for r in rows if r["category"] == c))
    return {"n": n, "correct": k, "accuracy": round(k / n, 4) if n else 0.0,
            "wilson95": [round(lo, 4), round(hi, 4)], "missing_results": missing,
            "per_category": cats, "latency_by_class": lat, "route_mix": dict(route),
            "route_mix_by_category": route_by_cat, "rows": rows}


def main(argv=None) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default=os.environ.get("VEHICLEGPT_PRIVATE_ANSWER_KEY", os.path.join(here, "data", "private", "answer_key.jsonl")))
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    keys = [json.loads(line) for line in open(args.key, encoding="utf-8") if line.strip()]
    results = [json.loads(line) for line in open(args.results, encoding="utf-8") if line.strip()]
    # Reporting split (added after the freeze; the judge and the frozen files are unchanged).
    # HEADLINE = the 190 non-CAN items. CAN items replay built-in sessions, so they are reported
    # separately and labelled in-sample.
    can_ids = {k["id"] for k in keys if k["category"] == "cyber_physical_can"}
    non_can = [k for k in keys if k["id"] not in can_ids]
    can_keys = [k for k in keys if k["id"] in can_ids]

    def _strip(s: dict) -> dict:
        return {k: v for k, v in s.items() if k != "rows"}

    overall = score(keys, results)
    report = {
        "headline_non_can_190": _strip(score(non_can, results)),
        "can_in_sample_labelled": _strip(score(can_keys, results)),
        "overall_all_200": _strip(overall),
    }
    print(json.dumps(report, indent=1))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({**report, "rows": overall["rows"]}, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
