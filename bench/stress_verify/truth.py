"""Independent ground truth for the 13 A2 stress-100 rows (see docs/teliport/round2/A2_STRESS_DIFF.md).

Standalone on purpose: it reads the SQLite store and the Mach-E CSVs with sqlite3/csv and computes
every number itself (segmentation, trip means, period split, OLS, CUSUM, hysteresis). It imports
nothing from demo/ or from the analytics module, so a bug there cannot leak into the truth.

Two inputs are not in the per-sample telemetry and are read from the trips table as recorded:
ambient_temp_c and hvac_kw (the generator writes them per trip only). Everything else (trip means,
trip boundaries, speed std, day index, detector inputs) is recomputed from the samples.

Usage: python3 bench/stress_verify/truth.py [--db demo/data/vehicle_demo.sqlite] [--out truth.json]
"""
from __future__ import annotations

import argparse
import calendar
import csv
import datetime as dt
import json
import math
import os
import sqlite3

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
GOLD = os.path.join(ROOT, "data", "stress_100.jsonl")
MACH_DIR = os.path.join(ROOT, "data", "mach_e")

BASE_TS = calendar.timegm((2026, 10, 1, 0, 0, 0))
DAY_S = 86400
GAP_S = 300                 # a new trip starts after a gap longer than 5 minutes
DRIFT_START_WITH_COLD_HVAC = 10
DRIFT_START_OTHERWISE = 7
CUSUM_BASELINE_DAYS = 7
CUSUM_SLACK = 0.5
CUSUM_THRESH = 5.0
HYST_HIGH, HYST_CLEAR, HYST_MIN_RUN = 52.0, 48.0, 2

# The 13 rows, with the source each vehicle reads from.
ROWS = {
    "stress-049": ("ev_diag", "range_km"), "stress-051": ("ev_diag", "range_km"),
    "stress-052": ("ev_diag", "energy_kwh_100km"), "stress-053": ("ev_diag", "range_km"),
    "stress-054": ("ev_diag", "range_km"), "stress-055": ("synthetic", "range_km"),
    "stress-056": ("synthetic", "energy_kwh_100km"),
    "stress-062": ("ev_diag", None), "stress-063": ("ev_diag", None), "stress-064": ("ev_diag", None),
    "stress-065": ("synthetic", None), "stress-066": ("ev_diag", None), "stress-098": ("mach_e", None),
}
VEHICLE_SOURCES = {"ev_diag": ["synthetic-diag-v1"], "synthetic": ["synthetic-v1"],
                   "mach_e": ["mache-A", "mache-B"]}


# ---------- small numeric helpers (own implementations) -------------------------------------

def mean(xs):
    return sum(xs) / len(xs)


def pstd(xs):
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def solve(A, b):
    """Gaussian elimination with partial pivoting."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12:
            raise ValueError("singular")
        M[c], M[p] = M[p], M[c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            for k in range(c, n + 1):
                M[r][k] -= f * M[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (M[r][n] - sum(M[r][k] * x[k] for k in range(r + 1, n))) / M[r][r]
    return x


def ols(X, y, ridge=0.0, penalize_intercept=False):
    m = len(X[0])
    A = [[0.0] * m for _ in range(m)]
    b = [0.0] * m
    for row, t in zip(X, y):
        for j in range(m):
            b[j] += row[j] * t
            for k in range(m):
                A[j][k] += row[j] * row[k]
    for j in range(m):
        if ridge > 0 and (penalize_intercept or j > 0):
            A[j][j] += ridge
    return solve(A, b)


def dot(row, beta):
    return sum(r * c for r, c in zip(row, beta))


# ---------- raw telemetry ----------------------------------------------------------------------

def load_store_samples(con, src):
    return con.execute(
        "SELECT ts, speed_kmh, soc_pct, battery_temp_c, energy_kwh_100km, range_km, compressor_power_w "
        "FROM samples WHERE source_id = ? ORDER BY ts", (src,)).fetchall()


def load_mach_samples(letter):
    """Mach-E raw 1 Hz CSV: battery temperature by seconds from the segment start (blank cells skipped)."""
    out = []
    with open(os.path.join(MACH_DIR, f"{letter}_1s.csv"), newline="") as fh:
        for row in csv.DictReader(fh):
            cell = row["Battery_Traction_4_FD1.BattTrac_Te_Actl"].strip()
            if cell == "":
                continue
            out.append({"t_s": float(row["t_s"]), "temp": float(cell)})
    return out


def segment(rows, gap=GAP_S):
    """Split time-ordered sample rows into trips at gaps longer than ``gap`` seconds."""
    trips, cur = [], []
    for r in rows:
        if cur and r[0] - cur[-1][0] > gap:
            trips.append(cur)
            cur = []
        cur.append(r)
    if cur:
        trips.append(cur)
    return trips


def trip_from_samples(seg):
    """Per-trip statistics from the raw samples of one trip."""
    ts = [r[0] for r in seg]
    speeds = [r[1] for r in seg if r[1] is not None]
    socs = [r[2] for r in seg if r[2] is not None]
    energy = [r[4] for r in seg if r[4] is not None]
    rng = [r[5] for r in seg if r[5] is not None]
    t = {
        "start_ts": ts[0], "end_ts": ts[-1], "day": (ts[0] - BASE_TS) // DAY_S,
        "sample_count": len(seg),
        "mean_speed_kmh": mean(speeds) if speeds else None,
        "speed_std_kmh": pstd(speeds) if speeds else None,
        "mean_soc_pct": mean(socs) if socs else None,
        "mean_energy_kwh_100km": mean(energy) if energy else None,
        "mean_range_km": mean(rng) if rng else None,
        "compressor_w_mean": mean([r[6] for r in seg if r[6] is not None]) if any(r[6] is not None for r in seg) else None,
    }
    return t


def load_trips(con, sources):
    """Trip metadata as recorded: ambient and HVAC are not in the samples, so they come from here."""
    q = ("SELECT source_id, start_ts, end_ts, day, ambient_temp_c, hvac_kw, mean_speed_kmh, speed_std_kmh, "
         "mean_energy_kwh_100km, mean_range_km, mean_soc_pct FROM trips WHERE source_id IN (%s) ORDER BY start_ts"
         % ",".join("?" * len(sources)))
    return [dict(zip(("source_id", "start_ts", "end_ts", "day", "ambient_temp_c", "hvac_kw",
                      "mean_speed_kmh", "speed_std_kmh", "mean_energy_kwh_100km", "mean_range_km",
                      "mean_soc_pct"), r)) for r in con.execute(q, sources).fetchall()]


def vehicle_trips(con, vehicle):
    """Recompute every trip of a vehicle from its raw samples, joined to the recorded metadata."""
    out = []
    for src in VEHICLE_SOURCES[vehicle]:
        if vehicle == "mach_e":
            continue  # Mach-E has no per-trip energy; handled by the anomaly check only
        rows = load_store_samples(con, src)
        meta = {m["start_ts"]: m for m in load_trips(con, [src])}
        for seg in segment(rows):
            t = trip_from_samples(seg)
            m = meta.get(t["start_ts"])
            t["source_id"] = src
            t["ambient_temp_c"] = m["ambient_temp_c"] if m else None
            t["hvac_kw"] = m["hvac_kw"] if m else None
            t["recorded_end_ts"] = m["end_ts"] if m else None
            t["recorded_day"] = m["day"] if m else None
            t["recorded_energy"] = m["mean_energy_kwh_100km"] if m else None
            t["recorded_range"] = m["mean_range_km"] if m else None
            out.append(t)
    return out


def table_trips(con, vehicle):
    """The same trips as the store's trips table (3 dp rounded). Cross-check only, never the verified value."""
    out = []
    for src in VEHICLE_SOURCES[vehicle]:
        if vehicle == "mach_e":
            continue
        for m in load_trips(con, [src]):
            out.append({"source_id": src, "start_ts": m["start_ts"], "end_ts": m["end_ts"], "day": m["day"],
                        "ambient_temp_c": m["ambient_temp_c"], "hvac_kw": m["hvac_kw"],
                        "mean_speed_kmh": m["mean_speed_kmh"], "speed_std_kmh": m["speed_std_kmh"],
                        "mean_energy_kwh_100km": m["mean_energy_kwh_100km"],
                        "mean_range_km": m["mean_range_km"], "mean_soc_pct": m["mean_soc_pct"]})
    return out


def sources_window(con, vehicle, a_ts, b_ts):
    srcs = VEHICLE_SOURCES[vehicle]
    spans = []
    for s in srcs:
        lo, hi = con.execute("SELECT logged_from, logged_to FROM sources WHERE id=?", (s,)).fetchone()
        spans.append((lo, hi))
    lo = max(a_ts, min(s[0] for s in spans))
    hi = min(b_ts, max(s[1] for s in spans))
    return lo, hi


# ---------- explain_change: period split, OLS attribution -----------------------------------

def day_ts(iso):
    d = dt.date.fromisoformat(iso)
    return BASE_TS + (d - dt.date(2026, 10, 1)).days * DAY_S


def explain(trips, a_iso, b_iso, target, cov):
    """Period A vs B attribution on the trips inside those periods only."""
    a_day, b_day = dt.date.fromisoformat(a_iso), dt.date.fromisoformat(b_iso)
    span = (b_day - a_day).days + 1
    req_lo, req_hi = day_ts(a_iso), day_ts(b_iso) + DAY_S
    lo, hi = cov
    if span >= 4:
        mid = day_ts((a_day + dt.timedelta(days=span // 2)).isoformat())
        pa, pb = (lo, mid), (mid, hi)
    else:
        pa, pb = (lo, lo), (lo, hi)  # short windows are not used by the stress rows
    usable = [t for t in trips if t["mean_energy_kwh_100km"] is not None and t["mean_range_km"] is not None]
    has_cold = all(t["ambient_temp_c"] is not None for t in usable)
    has_hvac = all(t["hvac_kw"] is not None for t in usable)
    has_soc = all(t["mean_soc_pct"] is not None for t in usable)
    drift0 = DRIFT_START_WITH_COLD_HVAC if (has_cold and has_hvac) else DRIFT_START_OTHERWISE

    names = []
    if has_cold:
        names.append("cold_deg")
    if has_hvac:
        names.append("hvac_kw")
    names += ["speed_excess", "speed_std_kmh", "drift_days"]

    def feats(t):
        v = []
        if has_cold:
            v.append(max(0.0, 20.0 - t["ambient_temp_c"]))
        if has_hvac:
            v.append(t["hvac_kw"])
        v.append(t["mean_speed_kmh"] - 50.0)
        v.append(t["speed_std_kmh"])
        v.append(max(0, t["day"] - drift0))
        return v

    A = [t for t in usable if pa[0] <= t["start_ts"] < pa[1]]
    B = [t for t in usable if pb[0] <= t["start_ts"] < pb[1]]
    used = A + B
    X = [[1.0] + feats(t) for t in used]
    y = [t["mean_energy_kwh_100km"] for t in used]
    beta = ols(X, y)
    yhat = [dot(r, beta) for r in X]
    ym = mean(y)
    ss_res = sum((p - q) ** 2 for p, q in zip(y, yhat))
    ss_tot = sum((p - ym) ** 2 for p in y)
    r2 = 1 - ss_res / ss_tot

    mA_r, mB_r = mean([t["mean_range_km"] for t in A]), mean([t["mean_range_km"] for t in B])
    mA_e, mB_e = mean([t["mean_energy_kwh_100km"] for t in A]), mean([t["mean_energy_kwh_100km"] for t in B])
    r_mid, e_mid = 0.5 * (mA_r + mB_r), 0.5 * (mA_e + mB_e)
    is_range = target == "range_km"
    scale = -(r_mid / e_mid) if is_range else 1.0
    total = (mB_r - mA_r) if is_range else (mB_e - mA_e)

    soc_km = 0.0
    if is_range and has_soc:
        sA = mean([t["mean_soc_pct"] for t in A])
        sB = mean([t["mean_soc_pct"] for t in B])
        soc_km = r_mid * ((sB - sA) / max(1e-6, 0.5 * (sA + sB)))

    factors = {}
    for j, name in enumerate(names):
        xa = mean([feats(t)[j] for t in A])
        xb = mean([feats(t)[j] for t in B])
        d_e = beta[j + 1] * (xb - xa)
        factors[name] = d_e * scale
    if is_range and has_soc and abs(soc_km) >= 0.2:
        factors["soc_shift"] = soc_km
    fsum = sum(round(v, 1) for v in factors.values())
    unexplained_exact = total - sum(factors.values())
    return {
        "trip_count_total": len(used), "trip_count_a": len(A), "trip_count_b": len(B),
        "period_a": [pa[0], pa[1]], "period_b": [pb[0], pb[1]],
        "mean_range_a": mA_r, "mean_range_b": mB_r,
        "mean_energy_a": mA_e, "mean_energy_b": mB_e,
        "delta_range_km": mB_r - mA_r, "delta_energy": mB_e - mA_e,
        "total": total, "r_squared_pct": 100 * r2,
        "coefficients": dict(zip(["intercept"] + names, beta)),
        "factors": factors, "unexplained_exact": unexplained_exact,
        "unexplained_rounded_terms": round(round(total, 1) - fsum, 1),
        "drift_start_day": drift0, "has_cold": has_cold, "has_hvac": has_hvac, "has_soc": has_soc,
    }


# ---------- list_anomalies: hysteresis and CUSUM detectors ---------------------------------

def hysteresis(series):
    """series: list of (ts, temp). Enter after 2 consecutive samples > 52; leave when < 48."""
    out, consec, pending, active = [], 0, None, None
    for ts, v in series:
        if active is None:
            if v > HYST_HIGH:
                if consec == 0:
                    pending = ts
                consec += 1
                if consec >= HYST_MIN_RUN:
                    active = {"start": pending, "end": ts, "detected": ts, "peak": v}
            else:
                consec, pending = 0, None
        else:
            if v < HYST_CLEAR:
                out.append(dict(active, kind="hysteresis_threshold", metric="battery_temp_c"))
                active, consec, pending = None, 0, None
            else:
                active["end"] = ts
                active["peak"] = max(active["peak"], v)
    if active is not None:
        out.append(dict(active, kind="hysteresis_threshold", metric="battery_temp_c"))
    return out


def cusum(trips):
    valid = [t for t in trips if t["mean_energy_kwh_100km"] is not None]
    if len(valid) < 8:
        return []
    base = [t for t in valid if t["day"] < CUSUM_BASELINE_DAYS]
    if len(base) < 5:
        base = valid[: max(5, len(valid) // 3)]
    use_amb = all(t["ambient_temp_c"] is not None for t in valid)
    use_hvac = all(t["hvac_kw"] is not None for t in valid)

    def fv(t):
        v = [1.0, t["mean_speed_kmh"] - 50.0, t["speed_std_kmh"]]
        if use_amb:
            v.append(max(0.0, 20.0 - t["ambient_temp_c"]))
        if use_hvac:
            v.append(t["hvac_kw"])
        return v

    Xb = [fv(t) for t in base]
    beta = ols(Xb, [t["mean_energy_kwh_100km"] for t in base], ridge=1e-2)
    base_res = [t["mean_energy_kwh_100km"] - dot(x, beta) for t, x in zip(base, Xb)]
    mu0, sigma0 = mean(base_res), max(pstd(base_res), 0.25)
    res = [t["mean_energy_kwh_100km"] - dot(fv(t), beta) for t in valid]

    s, run_start, in_drift, detected, peak, last_end = 0.0, None, False, None, 0.0, int(valid[0]["end_ts"])
    events = []
    for t, r in zip(valid, res):
        z = (r - mu0) / sigma0
        prev = s
        s = max(0.0, s + (z - CUSUM_SLACK))
        if prev == 0.0 and s > 0.0:
            run_start = int(t["start_ts"])
        if s == 0.0:
            if in_drift:
                events.append({"kind": "residual_cusum_drift", "metric": "energy_kwh_100km",
                               "start": run_start or int(t["start_ts"]), "end": int(t["end_ts"]),
                               "detected": detected or int(t["end_ts"]), "peak": round(peak, 2)})
                in_drift, peak, detected = False, 0.0, None
            run_start = None
            continue
        if s >= CUSUM_THRESH:
            if not in_drift:
                in_drift, detected = True, int(t["end_ts"])
            peak = max(peak, s)
            last_end = int(t["end_ts"])
    if in_drift:
        events.append({"kind": "residual_cusum_drift", "metric": "energy_kwh_100km",
                       "start": run_start or int(valid[0]["start_ts"]), "end": last_end,
                       "detected": detected or last_end, "peak": round(peak, 2)})
    return events


def fmt_min(ts):
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%d %H:%M")


def anomaly_items(con, vehicle, a_iso, b_iso, trips_override=None):
    """Verified list_anomalies items for the window; sources only contribute inside coverage."""
    a_ts, b_ts = day_ts(a_iso), day_ts(b_iso) + DAY_S
    lo, hi = sources_window(con, vehicle, a_ts, b_ts)
    items = []
    if vehicle == "mach_e":
        for letter, src in (("A", "mache-A"), ("B", "mache-B")):
            samp = load_mach_samples(letter)
            # CSV timestamps are seconds from the segment start; rebase onto the source's logged_from
            base = con.execute("SELECT logged_from FROM sources WHERE id=?", (src,)).fetchone()[0]
            series = [(base + int(x["t_s"]), x["temp"]) for x in samp]
            for h in hysteresis(series):
                items.append({"kind": h["kind"], "metric": h["metric"], "start": h["start"], "end": h["end"],
                              "detected": h["detected"], "peak": round(h["peak"], 1), "threshold": HYST_HIGH})
    else:
        src = VEHICLE_SOURCES[vehicle][0]
        rows = load_store_samples(con, src)
        series = [(r[0], r[3]) for r in rows if r[3] is not None]
        for h in hysteresis(series):
            items.append({"kind": h["kind"], "metric": h["metric"], "start": h["start"], "end": h["end"],
                          "detected": h["detected"], "peak": round(h["peak"], 1), "threshold": HYST_HIGH})
        trips = trips_override if trips_override is not None else vehicle_trips(con, vehicle)
        for c in cusum(trips):
            items.append({"kind": c["kind"], "metric": c["metric"], "start": c["start"], "end": c["end"],
                          "detected": c["detected"], "peak": round(c["peak"], 1), "threshold": CUSUM_THRESH})
    kept = [it for it in items if it["end"] >= lo and it["start"] < hi]
    kept.sort(key=lambda it: it["start"])
    hyst = [it for it in kept if it["kind"] == "hysteresis_threshold"]
    cus = [it for it in kept if it["kind"] == "residual_cusum_drift"]
    return {"hysteresis_count": len(hyst), "cusum_count": len(cus),
            "items": [{"kind": it["kind"], "metric": it["metric"], "start_time": fmt_min(it["start"]),
                       "end_time": fmt_min(it["end"]), "detected_time": fmt_min(it["detected"]),
                       "peak_value": it["peak"], "threshold": it["threshold"]} for it in kept]}


# ---------- driver -----------------------------------------------------------------------------

def load_gold():
    with open(GOLD, encoding="utf-8") as fh:
        rows = [json.loads(x) for x in fh if x.strip()]
    return {r["id"]: r for r in rows if r["id"] in ROWS}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.path.join(ROOT, "demo", "data", "vehicle_demo.sqlite"))
    ap.add_argument("--out", default=os.path.join(HERE, "truth.json"))
    args = ap.parse_args(argv)
    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    gold = load_gold()
    truth = {}
    trip_cache = {}
    for rid, (vehicle, signal) in sorted(ROWS.items()):
        g = gold[rid]["expected_args"]
        if signal is None:
            if vehicle not in trip_cache:
                trip_cache[vehicle] = (vehicle_trips(con, vehicle), table_trips(con, vehicle))
            raw_trips, tab_trips = trip_cache[vehicle]
            truth[rid] = {"kind": "list_anomalies",
                          **anomaly_items(con, vehicle, g["start_day"], g["end_day"], raw_trips),
                          "table_crosscheck": anomaly_items(con, vehicle, g["start_day"], g["end_day"], tab_trips)}
            continue
        if vehicle not in trip_cache:
            trip_cache[vehicle] = (vehicle_trips(con, vehicle), table_trips(con, vehicle))
        raw_trips, tab_trips = trip_cache[vehicle]
        a_ts, b_ts = day_ts(g["start_day"]), day_ts(g["end_day"]) + DAY_S
        cov = sources_window(con, vehicle, a_ts, b_ts)
        res = explain(raw_trips, g["start_day"], g["end_day"], signal, cov)
        res["table_crosscheck"] = explain(tab_trips, g["start_day"], g["end_day"], signal, cov)
        disagree = [t["start_ts"] for t in raw_trips
                    if t["recorded_energy"] is not None and abs(t["recorded_energy"] - t["mean_energy_kwh_100km"]) > 0.0015]
        res["kind"] = "explain_change"
        res["target"] = signal
        res["recorded_vs_raw_energy_mismatch_trips"] = len(disagree)
        truth[rid] = res
    # Mach-E battery-temperature hysteresis uses the decoded CSV, so the vehicle trips are not needed.
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(truth, fh, indent=2, default=float)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("trip_count_total", "trip_count_a", "trip_count_b", "items", "hysteresis_count", "cusum_count", "recorded_vs_raw_energy_mismatch_trips")} for k, v in truth.items()}, indent=1, default=float))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
