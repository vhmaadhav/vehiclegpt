"""Vehicle telemetry analytics: speed-only trip segmentation, hysteresis + CUSUM anomaly
detection, and OLS causal range attribution.

Pure Python stdlib (zero external dependencies) so it runs natively on the Raspberry Pi 5.
All outputs are deterministic and strictly grounded in store data.
"""
from __future__ import annotations

import math
from typing import Any

DETECTOR_VERSION = "v1.0-hyst-cusum"


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals)


def _std(vals: list[float]) -> float:
    m = _mean(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / len(vals))


def _percentile(vals: list[float], p: float) -> float:
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _solve_linear(A: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting for a small square system Ax = b."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        if abs(diag) < 1e-12:
            raise ValueError("singular linear system")
        inv = 1.0 / diag
        for j in range(col, n + 1):
            M[col][j] *= inv
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                f = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= f * M[col][j]
    return [M[i][n] for i in range(n)]


def _ridge_fit(
    X: list[list[float]],
    y: list[float],
    *,
    ridge: float = 0.0,
    penalize_intercept: bool = False,
) -> list[float]:
    """Solve (X^T X + ridge * I) beta = X^T y."""
    m = len(X[0])
    XtX = [[0.0] * m for _ in range(m)]
    Xty = [0.0] * m
    for row, target in zip(X, y):
        for j in range(m):
            rj = row[j]
            Xty[j] += rj * target
            for k in range(j, m):
                XtX[j][k] += rj * row[k]
    for j in range(m):
        for k in range(j):
            XtX[j][k] = XtX[k][j]
        if ridge > 0.0 and (penalize_intercept or j > 0):
            XtX[j][j] += ridge
    return _solve_linear(XtX, Xty)


def _matvec(X: list[list[float]], beta: list[float]) -> list[float]:
    return [sum(r * b for r, b in zip(row, beta)) for row in X]


def _xtx_inverse(X: list[list[float]], ridge: float = 1e-9) -> list[list[float]]:
    """Compute (X^T X + ridge * I)^{-1} via Gauss-Jordan elimination."""
    m = len(X[0])
    aug = [[0.0] * (2 * m) for _ in range(m)]
    for row in X:
        for j in range(m):
            rj = row[j]
            for k in range(j, m):
                aug[j][k] += rj * row[k]
    for j in range(m):
        for k in range(j):
            aug[j][k] = aug[k][j]
        if j > 0:
            aug[j][j] += ridge
        aug[j][m + j] = 1.0
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        if abs(diag) < 1e-12:
            raise ValueError("singular X^T X")
        inv = 1.0 / diag
        for j in range(col, 2 * m):
            aug[col][j] *= inv
        for r in range(m):
            if r != col and aug[r][col] != 0.0:
                f = aug[r][col]
                for j in range(col, 2 * m):
                    aug[r][j] -= f * aug[col][j]
    return [row[m:] for row in aug]


def _max_abs_corr(X_raw: list[list[float]]) -> float:
    n = len(X_raw)
    if n < 3 or not X_raw[0]:
        return 0.0
    m = len(X_raw[0])
    cols = [[r[j] for r in X_raw] for j in range(m)]
    means = [_mean(c) for c in cols]
    stds = [_std(c) for c in cols]
    max_r = 0.0
    for i in range(m):
        if stds[i] < 1e-12:
            continue
        for j in range(i + 1, m):
            if stds[j] < 1e-12:
                continue
            cov = sum((a - means[i]) * (b - means[j]) for a, b in zip(cols[i], cols[j])) / n
            r = abs(cov / (stds[i] * stds[j]))
            if r > max_r:
                max_r = r
    return max_r


def classify_speed_trip(speeds: list[float]) -> str:
    """Honest speed-only trip classification. Never names road class."""
    clean = [float(s) for s in speeds if s is not None]
    if len(clean) < 3:
        return "unknown"
    mean_v = _mean(clean)
    p75_v = _percentile(clean, 75.0)
    p90_v = _percentile(clean, 90.0)
    if mean_v >= 65.0 and p75_v >= 75.0:
        return "highway-like"
    if mean_v < 45.0 and p90_v < 70.0:
        return "urban-like"
    return "unknown"


def segment_trips(rows: list[tuple], source_id: str, base_ts: int, gap_s: int = 300) -> list[dict]:
    """Segment chronological samples into trips by timestamp gap > ``gap_s``.

    Each row is ``(ts, speed_kmh, soc_pct, battery_temp_c, energy_kwh_100km, range_km)``.
    """
    if not rows:
        return []
    groups: list[list[tuple]] = [[rows[0]]]
    for row in rows[1:]:
        if row[0] - groups[-1][-1][0] > gap_s:
            groups.append([row])
        else:
            groups[-1].append(row)

    trips = []
    for idx, grp in enumerate(groups, 1):
        speeds = [float(r[1]) for r in grp if r[1] is not None]
        socs = [float(r[2]) for r in grp if r[2] is not None]
        temps = [float(r[3]) for r in grp if r[3] is not None]
        energies = [float(r[4]) for r in grp if r[4] is not None]
        ranges = [float(r[5]) for r in grp if r[5] is not None]
        start_ts = int(grp[0][0])
        end_ts = int(grp[-1][0])
        day = int((start_ts - base_ts) // 86400)
        mean_spd = _mean(speeds) if speeds else 0.0
        std_spd = _std(speeds) if speeds else 0.0
        trips.append({
            "source_id": source_id,
            "trip_id": f"{source_id}-T{idx:03d}",
            "day": day,
            "start_ts": start_ts,
            "end_ts": end_ts,
            "duration_s": max(0, end_ts - start_ts),
            "sample_count": len(grp),
            "speed_class": classify_speed_trip(speeds),
            "mean_speed_kmh": round(mean_spd, 3),
            "speed_std_kmh": round(std_spd, 3),
            "ambient_temp_c": None,
            "hvac_kw": None,
            "mean_soc_pct": round(_mean(socs), 3) if socs else None,
            "mean_energy_kwh_100km": round(_mean(energies), 3) if energies else None,
            "mean_range_km": round(_mean(ranges), 3) if ranges else None,
            "max_temp_c": round(max(temps), 3) if temps else None,
        })
    return trips


def detect_hysteresis_anomalies(
    series: list[tuple[int, float | None]],
    *,
    source_id: str,
    high_thresh: float = 52.0,
    clear_thresh: float = 48.0,
    min_consecutive: int = 2,
    metric: str = "battery_temp_c",
) -> list[dict]:
    """Threshold detector with hysteresis and debounce for sudden faults.

    Enters an active fault only after ``min_consecutive`` points strictly above ``high_thresh``;
    remains active (preventing chatter) until the value drops strictly below ``clear_thresh``.
    """
    anomalies = []
    consec = 0
    pending_start = None
    active = None

    for ts, val in series:
        if val is None:
            consec = 0
            pending_start = None
            continue
        v = float(val)
        if active is None:
            if v > high_thresh:
                if consec == 0:
                    pending_start = int(ts)
                consec += 1
                if consec >= min_consecutive:
                    active = {
                        "source_id": source_id,
                        "detector_version": DETECTOR_VERSION,
                        "detector_kind": "hysteresis_threshold",
                        "metric": metric,
                        "start_ts": pending_start,
                        "end_ts": int(ts),
                        "detected_ts": int(ts),
                        "peak_value": round(v, 3),
                        "threshold": high_thresh,
                        "count": consec,
                    }
            else:
                consec = 0
                pending_start = None
        else:
            if v < clear_thresh:
                anomalies.append(_finalize_hyst(active, clear_thresh))
                active = None
                consec = 0
                pending_start = None
            else:
                active["end_ts"] = int(ts)
                active["count"] += 1
                if v > active["peak_value"]:
                    active["peak_value"] = round(v, 3)

    if active is not None:
        anomalies.append(_finalize_hyst(active, clear_thresh))
    return anomalies


def _finalize_hyst(active: dict, clear_thresh: float) -> dict:
    return {
        "source_id": active["source_id"],
        "detector_version": active["detector_version"],
        "detector_kind": active["detector_kind"],
        "metric": active["metric"],
        "start_ts": active["start_ts"],
        "end_ts": active["end_ts"],
        "detected_ts": active["detected_ts"],
        "peak_value": active["peak_value"],
        "threshold": active["threshold"],
        "detail": f"exceeded {active['threshold']:.1f} (clear < {clear_thresh:.1f}), {active['count']} samples",
    }


def detect_cusum_drift(
    trip_rows: list[dict],
    *,
    source_id: str,
    baseline_days: int = 7,
    slack_k: float = 0.5,
    threshold_h: float = 5.0,
) -> list[dict]:
    """One-sided upper residual CUSUM for gradual energy-efficiency drift.

    Fits a baseline linear model of energy consumption on early clean trips
    (``day < baseline_days``), computes standardized residuals across all trips,
    and flags sustained upward drift when ``S_t >= threshold_h``.
    """
    valid = [t for t in trip_rows if t.get("mean_energy_kwh_100km") is not None]
    if len(valid) < 8:
        return []
    base = [t for t in valid if int(t["day"]) < baseline_days]
    if len(base) < 5:
        base = valid[: max(5, len(valid) // 3)]

    use_amb = all(t.get("ambient_temp_c") is not None for t in valid)
    use_hvac = all(t.get("hvac_kw") is not None for t in valid)

    def feat_vec(t: dict) -> list[float]:
        v = [1.0, float(t["mean_speed_kmh"]) - 50.0, float(t.get("speed_std_kmh") or 0.0)]
        if use_amb:
            v.append(max(0.0, 20.0 - float(t["ambient_temp_c"])))
        if use_hvac:
            v.append(float(t["hvac_kw"]))
        return v

    Xb = [feat_vec(t) for t in base]
    yb = [float(t["mean_energy_kwh_100km"]) for t in base]
    beta = _ridge_fit(Xb, yb, ridge=1e-2, penalize_intercept=False)

    yb_hat = _matvec(Xb, beta)
    base_res = [a - b for a, b in zip(yb, yb_hat)]
    mu0 = _mean(base_res)
    sigma0 = max(_std(base_res), 0.25)

    Xa = [feat_vec(t) for t in valid]
    ya = [float(t["mean_energy_kwh_100km"]) for t in valid]
    ya_hat = _matvec(Xa, beta)
    res_all = [a - b for a, b in zip(ya, ya_hat)]

    cusum = 0.0
    run_start_ts = None
    in_drift = False
    detected_ts = None
    peak_score = 0.0
    last_end = int(valid[0]["end_ts"])
    events = []

    for t, r in zip(valid, res_all):
        z = (float(r) - mu0) / sigma0
        prev = cusum
        cusum = max(0.0, cusum + (z - slack_k))
        if prev == 0.0 and cusum > 0.0:
            run_start_ts = int(t["start_ts"])
        if cusum == 0.0:
            if in_drift:
                events.append({
                    "source_id": source_id,
                    "detector_version": DETECTOR_VERSION,
                    "detector_kind": "residual_cusum_drift",
                    "metric": "energy_kwh_100km",
                    "start_ts": run_start_ts or int(t["start_ts"]),
                    "end_ts": int(t["end_ts"]),
                    "detected_ts": detected_ts or int(t["end_ts"]),
                    "peak_value": round(peak_score, 2),
                    "threshold": threshold_h,
                    "detail": f"CUSUM energy residual drift peaked at {peak_score:.2f} sigma",
                })
                in_drift = False
                peak_score = 0.0
                detected_ts = None
            run_start_ts = None
            continue
        if cusum >= threshold_h:
            if not in_drift:
                in_drift = True
                detected_ts = int(t["end_ts"])
            peak_score = max(peak_score, cusum)
            last_end = int(t["end_ts"])

    if in_drift:
        events.append({
            "source_id": source_id,
            "detector_version": DETECTOR_VERSION,
            "detector_kind": "residual_cusum_drift",
            "metric": "energy_kwh_100km",
            "start_ts": run_start_ts or int(valid[0]["start_ts"]),
            "end_ts": last_end,
            "detected_ts": detected_ts or last_end,
            "peak_value": round(peak_score, 2),
            "threshold": threshold_h,
            "detail": f"CUSUM energy residual drift peaked at {peak_score:.2f} sigma",
        })
    return events


def compute_cusum_series(
    trip_rows: list[dict],
    *,
    baseline_days: int = 7,
    slack_k: float = 0.5,
    threshold_h: float = 5.0,
) -> list[dict]:
    """Compute per-trip CUSUM residual trajectory S_t (in sigma units) for visualization."""
    valid = [t for t in trip_rows if t.get("mean_energy_kwh_100km") is not None]
    if len(valid) < 8:
        return []
    base = [t for t in valid if int(t["day"]) < baseline_days]
    if len(base) < 5:
        base = valid[: max(5, len(valid) // 3)]
    use_amb = all(t.get("ambient_temp_c") is not None for t in valid)
    use_hvac = all(t.get("hvac_kw") is not None for t in valid)

    def feat_vec(t: dict) -> list[float]:
        v = [1.0, float(t["mean_speed_kmh"]) - 50.0, float(t.get("speed_std_kmh") or 0.0)]
        if use_amb:
            v.append(max(0.0, 20.0 - float(t["ambient_temp_c"])))
        if use_hvac:
            v.append(float(t["hvac_kw"]))
        return v

    Xb = [feat_vec(t) for t in base]
    yb = [float(t["mean_energy_kwh_100km"]) for t in base]
    beta = _ridge_fit(Xb, yb, ridge=1e-2, penalize_intercept=False)
    base_res = [a - b for a, b in zip(yb, _matvec(Xb, beta))]
    mu0 = _mean(base_res)
    sigma0 = max(_std(base_res), 0.25)

    Xa = [feat_vec(t) for t in valid]
    ya = [float(t["mean_energy_kwh_100km"]) for t in valid]
    res_all = [a - b for a, b in zip(ya, _matvec(Xa, beta))]

    cusum = 0.0
    series = []
    for t, r in zip(valid, res_all):
        z = (float(r) - mu0) / sigma0
        cusum = max(0.0, cusum + (z - slack_k))
        series.append({
            "day": int(t["day"]),
            "ts": int(t["start_ts"]),
            "cusum_sigma": round(cusum, 2),
            "threshold": threshold_h,
        })
    return series


def decompose_range_change(
    trips_all: list[dict],
    period_a_range: tuple[int, int],
    period_b_range: tuple[int, int],
    *,
    drift_start_day: int | None = None,
    target: str = "range_km",
) -> dict[str, Any]:
    """OLS attribution of the change between period A (before) and period B (after).

    Fits an interpretable linear energy model on the trips in the two periods:
      ``energy ~ 1 + [cold_deg] + [hvac_kw] + speed_excess + speed_std_kmh + drift_days``
    The fit statistics (R², residual error) are computed on those trips only. The change is
    split into each driver's contribution in the target's units (``range_km``: km of range;
    ``energy_kwh_100km``: kWh/100 km), an explicit state-of-charge term (range only) and an
    ``unexplained`` residual, so the contributions always add up to the total delta.
    """
    if target not in ("range_km", "energy_kwh_100km"):
        raise ValueError(f"unsupported attribution target {target!r}")
    usable = [
        t for t in trips_all
        if t.get("mean_energy_kwh_100km") is not None and t.get("mean_range_km") is not None
    ]
    trips_a = [t for t in usable if period_a_range[0] <= int(t["start_ts"]) < period_a_range[1]]
    trips_b = [t for t in usable if period_b_range[0] <= int(t["start_ts"]) < period_b_range[1]]
    if not trips_a or not trips_b:
        raise ValueError("need trips in both comparison periods")
    used = trips_a + trips_b

    has_cold = all(t.get("ambient_temp_c") is not None for t in usable)
    has_hvac = all(t.get("hvac_kw") is not None for t in usable)
    has_soc = all(t.get("mean_soc_pct") is not None for t in usable)
    if drift_start_day is None:
        drift_start_day = 10 if (has_cold and has_hvac) else 7

    col_specs: list[tuple[str, str, str]] = []
    if has_cold:
        col_specs.append(("cold_deg", "Ambient temperature (cold)", "°C"))
    if has_hvac:
        col_specs.append(("hvac_kw", "Cabin HVAC load", "kW"))
    col_specs.append(("speed_excess", "Driving speed", "km/h"))
    col_specs.append(("speed_std_kmh", "Speed variability", "km/h"))
    col_specs.append(("drift_days", "Battery efficiency drift", "days"))

    def extract_cols(t: dict) -> list[float]:
        row = []
        if has_cold:
            row.append(max(0.0, 20.0 - float(t["ambient_temp_c"])))
        if has_hvac:
            row.append(float(t["hvac_kw"]))
        row.append(float(t["mean_speed_kmh"]) - 50.0)
        row.append(float(t.get("speed_std_kmh") or 0.0))
        row.append(float(max(0, int(t["day"]) - drift_start_day)))
        return row

    X_raw = [extract_cols(t) for t in used]
    X = [[1.0] + r for r in X_raw]
    y = [float(t["mean_energy_kwh_100km"]) for t in used]

    try:
        beta = _ridge_fit(X, y, ridge=1e-9, penalize_intercept=False)
    except ValueError:
        beta = _ridge_fit(X, y, ridge=1e-3, penalize_intercept=False)

    y_hat = _matvec(X, beta)
    y_mean = _mean(y)
    ss_res = sum((a - b) ** 2 for a, b in zip(y, y_hat))
    ss_tot = sum((a - y_mean) ** 2 for a in y)
    r_squared = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    dof = max(1, len(used) - len(beta))
    s2 = ss_res / dof
    try:
        inv_xtx = _xtx_inverse(X, ridge=1e-9)
    except ValueError:
        inv_xtx = _xtx_inverse(X, ridge=1e-3)
    se_betas = [math.sqrt(max(0.0, s2 * inv_xtx[j][j])) for j in range(len(beta))]
    max_corr = round(_max_abs_corr(X_raw), 3)
    collinearity_note = ("well-conditioned" if max_corr < 0.85 else "moderate collinearity")

    Xa = [extract_cols(t) for t in trips_a]
    Xb = [extract_cols(t) for t in trips_b]
    n_cols = len(col_specs)
    mean_xa = [_mean([r[j] for r in Xa]) for j in range(n_cols)]
    mean_xb = [_mean([r[j] for r in Xb]) for j in range(n_cols)]

    mean_e_a = _mean([float(t["mean_energy_kwh_100km"]) for t in trips_a])
    mean_e_b = _mean([float(t["mean_energy_kwh_100km"]) for t in trips_b])
    mean_r_a = _mean([float(t["mean_range_km"]) for t in trips_a])
    mean_r_b = _mean([float(t["mean_range_km"]) for t in trips_b])

    delta_energy = mean_e_b - mean_e_a
    delta_range = mean_r_b - mean_r_a

    r_mid = 0.5 * (mean_r_a + mean_r_b)
    e_mid = 0.5 * (mean_e_a + mean_e_b)
    is_range = target == "range_km"
    soc_a = soc_b = 0.0
    soc_km = 0.0
    if is_range and has_soc:
        soc_a = _mean([float(t["mean_soc_pct"]) for t in trips_a])
        soc_b = _mean([float(t["mean_soc_pct"]) for t in trips_b])
        soc_mid = max(1e-6, 0.5 * (soc_a + soc_b))
        soc_km = r_mid * ((soc_b - soc_a) / soc_mid)
    soc_applies = is_range and has_soc and abs(soc_km) >= 0.2

    # Scale from energy units to the target's units: range falls as energy rises.
    scale = -(r_mid / max(e_mid, 1e-6)) if is_range else 1.0
    total = delta_range if is_range else delta_energy
    unit_label = "km" if is_range else "kWh/100 km"

    coefficients = {"intercept": round(float(beta[0]), 4)}
    factors = []
    for j, (fid, label, unit) in enumerate(col_specs):
        coef = float(beta[j + 1])
        coefficients[fid] = round(coef, 4)
        d_x = float(mean_xb[j] - mean_xa[j])
        d_e = coef * d_x
        d_t = d_e * scale
        ci95 = round(1.96 * se_betas[j + 1] * abs(d_x * scale), 1)
        if fid == "cold_deg":
            disp_a = _mean([float(t["ambient_temp_c"]) for t in trips_a])
            disp_b = _mean([float(t["ambient_temp_c"]) for t in trips_b])
        elif fid == "speed_excess":
            disp_a = _mean([float(t["mean_speed_kmh"]) for t in trips_a])
            disp_b = _mean([float(t["mean_speed_kmh"]) for t in trips_b])
        else:
            disp_a = float(mean_xa[j])
            disp_b = float(mean_xb[j])
        factor = {
            "id": fid,
            "label": label,
            "unit": unit,
            "beta": round(coef, 4),
            "mean_a": round(disp_a, 2),
            "mean_b": round(disp_b, 2),
            "delta_energy": round(d_e, 2),
            "delta": round(d_t, 1),
            "ci95_km": ci95,
        }
        if is_range:
            factor["delta_range_km"] = round(d_t, 1)
        factors.append(factor)

    if soc_applies:
        factor = {
            "id": "soc_shift",
            "label": "State-of-charge difference",
            "unit": "%",
            "beta": 0.0,
            "mean_a": round(soc_a, 1),
            "mean_b": round(soc_b, 1),
            "delta_energy": 0.0,
            "delta": round(soc_km, 1),
            "delta_range_km": round(soc_km, 1),
            "ci95_km": 0.0,
        }
        factors.append(factor)

    # The residual is computed from the rounded terms, so the printed numbers add up exactly.
    # A breakdown is "full" only when the residual is inside the tolerance: 5% of the total or
    # one displayed unit (0.1), whichever is larger.
    factor_sum = round(sum(f["delta"] for f in factors), 1)
    total_r = round(total, 1)
    unexplained = round(total_r - factor_sum, 1)
    tol = max(0.05 * abs(total_r), 0.1)
    breakdown = "full" if abs(unexplained) <= tol + 1e-9 else "partial"

    denom = abs(total_r) if abs(total_r) > 1e-6 else sum(abs(f["delta"]) for f in factors) or 1.0
    for f in factors:
        f["share_pct"] = round(abs(f["delta"]) / denom * 100.0, 1)

    factors.sort(key=lambda f: abs(f["delta"]), reverse=True)
    counterfactuals = []
    if is_range:
        counterfactuals = [
            {
                "factor_id": f["id"],
                "label": f["label"],
                "baseline_val": f["mean_a"],
                "current_val": f["mean_b"],
                "unit": f["unit"],
                "recoverable_km": round(abs(f["delta"]), 1),
            }
            for f in factors
            if f["delta"] < -1.0 and f["id"] != "soc_shift"
        ][:3]

    return {
        "target": target,
        "target_label": "estimated range" if is_range else "energy consumption",
        "unit": unit_label,
        "delta": total_r,
        "delta_range_km": round(delta_range, 1),
        "unexplained": unexplained,
        "unexplained_km": unexplained,
        "breakdown": breakdown,
        "factor_sum": factor_sum,
        "trip_count_total": len(used),
        "trip_count_a": len(trips_a),
        "trip_count_b": len(trips_b),
        "period_a": {"trips": len(trips_a), "mean_target": round(mean_r_a if is_range else mean_e_a, 1),
                     "mean_range_km": round(mean_r_a, 1), "mean_energy_kwh_100km": round(mean_e_a, 1)},
        "period_b": {"trips": len(trips_b), "mean_target": round(mean_r_b if is_range else mean_e_b, 1),
                     "mean_range_km": round(mean_r_b, 1), "mean_energy_kwh_100km": round(mean_e_b, 1)},
        "mean_target_a": round(mean_r_a if is_range else mean_e_a, 1),
        "mean_target_b": round(mean_r_b if is_range else mean_e_b, 1),
        "mean_range_a": round(mean_r_a, 1),
        "mean_range_b": round(mean_r_b, 1),
        "mean_energy_a": round(mean_e_a, 1),
        "mean_energy_b": round(mean_e_b, 1),
        "delta_energy": round(delta_energy, 1),
        "r_squared": round(r_squared, 3),
        "r_squared_pct": round(r_squared * 100.0, 1),
        "max_covariate_corr": max_corr,
        "collinearity_note": collinearity_note,
        "coefficients": coefficients,
        "factors": factors,
        "counterfactuals": counterfactuals,
    }



VEHICLE_SPEC = {"mass_kg": 2100.0, "cd": 0.37, "area_m2": 2.6, "crr": 0.0095, "eta_drive": 0.88,
                "regen_eff": 0.6, "regen_max_kw": 50.0, "capacity_kwh": 75.0, "aux_base_kw": 0.35,
                "pump_kw": 0.25, "nominal_bar": 2.5}
AIR_CONST = 287.05
STD_PRESSURE = 101325.0
REF_TEMP_C = 20.0
HIGHWAY_KMH_PHYS = 80.0
MAX_GAP_S = 60
MAX_DT_S = 10


def _air_density(t_c: float) -> float:
    return STD_PRESSURE / (AIR_CONST * (t_c + 273.15))


def _hold(times: list, values: list, ts: float, default=None):
    """Zero-order hold: the last value at or before ts."""
    import bisect
    i = bisect.bisect_right(times, ts) - 1
    return values[i] if i >= 0 else default


def sample_power(series: dict, t: float, v_kmh: float, spec: dict = VEHICLE_SPEC) -> dict:
    """Component power (W) at one driving sample, from the zero-order holds of the series.

    Shared by energy_components_for_period and the precomputed cache (demo/physics_cache.py), so
    both integrate the same terms."""
    v = v_kmh / 3.6
    m, g, eta = spec["mass_kg"], 9.81, spec["eta_drive"]
    a = _hold(*series["accel_ms2"], t, 0.0)
    t_amb = _hold(*series["ambient_c"], t, 20.0)
    t_pack = _hold(*series["pack_temp_c"], t, 20.0)
    tyre_kpa = _hold(*series["tyre_kpa"], t, spec["nominal_bar"] * 100.0)
    hvac_w = _hold(*series["hvac_kw"], t, 0.0) * 1000.0
    pump = _hold(*series["pump_on"], t, 1.0) >= 0.5
    deficit = max(0.0, (spec["nominal_bar"] - tyre_kpa / 100.0) / spec["nominal_bar"])
    crr = spec["crr"] * (1.0 + 0.006 * max(0.0, 15.0 - t_amb)) * (1.0 + 1.2 * deficit)
    rho = _air_density(t_amb)
    p_inert = m * a * 1.04 * v
    p_roll = (m * g * crr * v) if v > 0.1 else 0.0
    p_aero = (0.5 * rho * spec["cd"] * spec["area_m2"] * v ** 3) if v > 0 else 0.0
    p_wheel = p_inert + p_roll + p_aero
    if p_wheel >= 0:
        frac = 1.0 / eta
        p_drive = p_wheel / eta
    else:
        p_drive = max(p_wheel * spec["regen_eff"], -spec["regen_max_kw"] * 1000.0)
        frac = (p_drive / p_wheel) if p_wheel != 0 else 0.0
    cold_loss = min(1.25, 1.0 + 0.008 * max(0.0, REF_TEMP_C - t_pack))
    cold_extra = p_drive * (cold_loss - 1.0) if p_drive > 0 else 0.0
    aux = spec["aux_base_kw"] * 1000.0 + (spec["pump_kw"] * 1000.0 if pump else 0.0)
    return {"motion": (p_roll + p_aero) * frac, "inertia": p_inert * frac,
            "cold_battery": cold_extra, "auxiliary": aux, "hvac": hvac_w}


def sample_gap(sp_t: list, idx: list, k: int) -> float:
    """The window-local spacing rule of energy_components_for_period (see there)."""
    t = sp_t[idx[k]]
    if k + 1 < len(idx):
        gap = sp_t[idx[k + 1]] - t
    elif k > 0:
        gap = t - sp_t[idx[k - 1]]
    else:
        gap = MAX_DT_S
    if gap <= 0 or gap > MAX_GAP_S:
        return 0.0
    return min(gap, MAX_DT_S)


def energy_components_for_period(series: dict, lo: int, hi: int, spec: dict = VEHICLE_SPEC) -> dict:
    """Modelled and measured battery energy for driving samples in [lo, hi).

    series: name -> (times, values) sorted by time, with names speed_kmh, accel_ms2, hvac_kw,
    ambient_c, pack_temp_c, tyre_kpa, pump_on, soc_pct. Returns kWh per component, measured kWh,
    distance km, and the per-100 km values used by the attribution."""
    for name in ("speed_kmh", "accel_ms2", "hvac_kw", "ambient_c", "pack_temp_c", "tyre_kpa", "pump_on"):
        if not series.get(name) or not series[name][0]:
            # no series: the defaults of the hold apply (zero acceleration, no HVAC, ambient 20 C)
            series[name] = ([], [])
    sp_t, sp_v = series["speed_kmh"]
    idx = [i for i, t in enumerate(sp_t) if lo <= t < hi]
    if not idx:
        raise ValueError("no driving samples in the period")
    comps = {"motion": 0.0, "inertia": 0.0, "cold_battery": 0.0, "auxiliary": 0.0, "hvac": 0.0}
    dist_km = 0.0
    for k, i in enumerate(idx):
        # the sample spacing is taken from neighbours inside the window only; the last sample uses
        # the spacing before it, so a period boundary never borrows a sample from the next period
        dt = sample_gap(sp_t, idx, k)
        v_kmh = sp_v[i]
        p_w = sample_power(series, sp_t[i], v_kmh, spec)
        for name in comps:
            comps[name] += p_w[name] * dt / 3.6e6
        dist_km += v_kmh * dt / 3600.0
    # measured: SOC drop of each day inside the period (the day starts at the overnight charge)
    soc_t, soc_v = series.get("soc_pct") or ([], [])
    measured = 0.0
    day_first: dict = {}
    day_last: dict = {}
    for t, s_ in zip(soc_t, soc_v):
        if lo <= t < hi:
            d = int(t // 86400)
            day_first.setdefault(d, s_)
            day_last[d] = s_
    for d in day_first:
        measured += spec["capacity_kwh"] * (day_first[d] - day_last[d]) / 100.0
    modelled = sum(comps.values())
    return {"components_kwh": {k: round(v, 4) for k, v in comps.items()}, "modelled_kwh": round(modelled, 4),
            "measured_kwh": round(measured, 4), "distance_km": round(dist_km, 3),
            "closure_pct": round(100.0 * modelled / measured, 2) if measured > 1e-9 else None,
            "per100_kwh": {k: (100.0 * v / dist_km if dist_km > 0 else 0.0) for k, v in comps.items()}
            | {"measured": 100.0 * measured / dist_km if dist_km > 0 else 0.0}}


def hw_share(series_: dict, lo: int, hi: int) -> float:
    """Share of the window's speed-sum at or above the highway speed (percent)."""
    t_, v_ = series_["speed_kmh"]
    pts = [v for t, v in zip(t_, v_) if lo <= t < hi]
    tot = sum(pts)
    return round(100.0 * sum(v for v in pts if v >= HIGHWAY_KMH_PHYS) / tot, 1) if tot > 0 else 0.0


def physics_decomposition(series: dict, period_a: tuple, period_b: tuple, trips_a: list[dict],
                          trips_b: list[dict], *, target: str = "range_km", stats: dict | None = None) -> dict:
    """Attribute the change between two periods to the physics components (see the block above).

    The change of each component (kWh per 100 km) is divided by the change of the measured
    consumption, so the shares sum to 1 minus the unexplained share. The trip-mean range change
    (the reported total) is then split by those shares."""
    if target not in ("range_km", "energy_kwh_100km"):
        raise ValueError(f"unsupported attribution target {target!r}")
    if stats is not None:
        # precomputed period totals (demo/physics_cache.py): the same numbers, no sample scan
        ea, eb = stats["a"], stats["b"]
        hw_a, hw_b = stats["hw_a"], stats["hw_b"]
    else:
        ea = energy_components_for_period(series, *period_a)
        eb = energy_components_for_period(series, *period_b)
        hw_a = hw_share(series, *period_a)
        hw_b = hw_share(series, *period_b)
    names = ["hvac", "cold_battery", "motion", "inertia", "auxiliary"]
    key_of = {"hvac": "hvac", "cold_battery": "cold_battery", "motion": "motion",
              "inertia": "inertia", "auxiliary": "auxiliary"}
    d_meas = eb["per100_kwh"]["measured"] - ea["per100_kwh"]["measured"]
    d_comp = {n: eb["per100_kwh"][key_of[n]] - ea["per100_kwh"][key_of[n]] for n in names}
    d_model = sum(d_comp.values())
    unexplained_e = d_meas - d_model
    trips_usable_a = [t for t in trips_a if t.get("mean_range_km") is not None]
    trips_usable_b = [t for t in trips_b if t.get("mean_range_km") is not None]
    mean_r_a = _mean([float(t["mean_range_km"]) for t in trips_usable_a]) if trips_usable_a else 0.0
    mean_r_b = _mean([float(t["mean_range_km"]) for t in trips_usable_b]) if trips_usable_b else 0.0
    total_range = mean_r_b - mean_r_a
    total = total_range if target == "range_km" else d_meas
    denom = d_meas if abs(d_meas) > 1e-9 else 1.0
    labels = {"hvac": ("hvac_kw", "Cabin HVAC load", "kW"),
              "cold_battery": ("cold_deg", "Cold battery (internal resistance)", "kW"),
              "motion": ("speed_profile", "Speed profile (rolling and aerodynamic drag)", "kW"),
              "inertia": ("driving_style", "Acceleration energy (net of regeneration)", "kW"),
              "auxiliary": ("auxiliary_and_other", "Auxiliary load and coolant pump", "kW")}
    factors = []
    for n in names:
        fid, label, unit = labels[n]
        share = d_comp[n] / denom
        d_t = total * share
        factors.append({"id": fid, "label": label, "unit": unit, "beta": None,
                        "mean_a": round(ea["per100_kwh"][key_of[n]], 3), "mean_b": round(eb["per100_kwh"][key_of[n]], 3),
                        "delta_energy": round(d_comp[n], 3), "delta": round(d_t, 2),
                        "delta_range_km": round(d_t, 2), "ci95_km": 0.0,
                        "ci_note": "physics component: no sampling interval; see ols_crosscheck",
                        "share_pct": round(abs(share) * 100.0, 1)})
    factor_sum = round(sum(f["delta"] for f in factors), 1)
    total_r = round(total, 1)
    unexplained = round(total_r - factor_sum, 1)
    tol = max(0.05 * abs(total_r), 0.1)
    breakdown = "full" if abs(unexplained) <= tol + 1e-9 else "partial"
    factors.sort(key=lambda f: abs(f["delta"]), reverse=True)
    counter = [{"factor_id": f["id"], "label": f["label"], "baseline_val": f["mean_a"],
                "current_val": f["mean_b"], "unit": f["unit"], "recoverable_km": round(abs(f["delta"]), 1)}
               for f in factors if f["delta"] < -1.0][:3]

    tm_a = _mean([float(t["mean_energy_kwh_100km"]) for t in trips_a]) if trips_a else ea["per100_kwh"]["measured"]
    tm_b = _mean([float(t["mean_energy_kwh_100km"]) for t in trips_b]) if trips_b else eb["per100_kwh"]["measured"]
    return {
        "model": "physics_energy_model",
        "target": target,
        "target_label": "estimated range" if target == "range_km" else "energy consumption",
        "unit": "km" if target == "range_km" else "kWh/100 km",
        "delta": total_r,
        "delta_range_km": round(total_range, 1),
        "unexplained": unexplained,
        "unexplained_km": unexplained,
        "unexplained_energy_pct": round(100.0 * unexplained_e / denom, 1),
        "closure": {"period_a": {"modelled_kwh": ea["modelled_kwh"], "measured_kwh": ea["measured_kwh"],
                                 "closure_pct": ea["closure_pct"], "distance_km": ea["distance_km"]},
                    "period_b": {"modelled_kwh": eb["modelled_kwh"], "measured_kwh": eb["measured_kwh"],
                                 "closure_pct": eb["closure_pct"], "distance_km": eb["distance_km"]}},
        "consequence": None,
        "breakdown": breakdown,
        "factor_sum": factor_sum,
        "trip_count_total": len(trips_a) + len(trips_b),
        "trip_count_a": len(trips_a),
        "trip_count_b": len(trips_b),
        "period_a": {"trips": len(trips_a), "mean_target": round(mean_r_a if target == "range_km" else tm_a, 1),
                     "mean_range_km": round(mean_r_a, 1), "mean_energy_kwh_100km": round(tm_a, 1),
                     "highway_share_pct": hw_a},
        "period_b": {"trips": len(trips_b), "mean_target": round(mean_r_b if target == "range_km" else tm_b, 1),
                     "mean_range_km": round(mean_r_b, 1), "mean_energy_kwh_100km": round(tm_b, 1),
                     "highway_share_pct": hw_b},
        "mean_target_a": round(mean_r_a if target == "range_km" else tm_a, 1),
        "mean_target_b": round(mean_r_b if target == "range_km" else tm_b, 1),
        "mean_range_a": round(mean_r_a, 1),
        "mean_range_b": round(mean_r_b, 1),
        "mean_energy_a": round(tm_a, 1),
        "mean_energy_b": round(tm_b, 1),
        "distance_weighted_energy_a": round(ea["per100_kwh"]["measured"], 2),
        "distance_weighted_energy_b": round(eb["per100_kwh"]["measured"], 2),
        "delta_energy": round(round(tm_b, 1) - round(tm_a, 1), 2),
        "delta_energy_distance_weighted": round(d_meas, 2),
        "coefficients": dict(VEHICLE_SPEC),
        "factors": factors,
        "counterfactuals": counter,
        "r_squared": None,
        "r_squared_pct": None,
        "max_covariate_corr": None,
        "collinearity_note": "not used: the components are modelled per sample, not regressed",
    }
