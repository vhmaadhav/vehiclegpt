"""6D Signal Quality Vector z_i = [f, c, p, t, u, x] and Query-Conditioned Estimator r_i(q)."""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

from demo import catalogue as cat
from demo.store import Reader

from .graph import QuerySubgraph, RelationType, SignalGraph, SignalNode, build_default_graph

# Query-conditioned dimension weights w(q) = (f, c, p, t, u, x)
QUERY_WEIGHTS: dict[str, tuple[float, float, float, float, float, float]] = {
    "signal_daily_mean": (0.10, 0.22, 0.22, 0.14, 0.18, 0.14),
    "compare_modes": (0.10, 0.22, 0.22, 0.14, 0.18, 0.14),
    "largest_daily_drop": (0.14, 0.18, 0.18, 0.26, 0.12, 0.12),
    "signal_before_event": (0.18, 0.18, 0.16, 0.26, 0.12, 0.10),
    "pre_event_replay": (0.20, 0.18, 0.16, 0.26, 0.10, 0.10),
    "explain_change": (0.10, 0.16, 0.18, 0.18, 0.16, 0.22),
    "default": (0.15, 0.18, 0.18, 0.18, 0.16, 0.15),
}


@dataclass(frozen=True)
class SignalQuality:
    signal_id: str
    freshness: float
    completeness: float
    physical_plausibility: float
    temporal_consistency: float
    unit_validity: float
    cross_signal_consistency: float
    reliability_q: float
    sample_count: int
    reasons: tuple[str, ...]

    @property
    def vector(self) -> tuple[float, float, float, float, float, float]:
        return (
            self.freshness,
            self.completeness,
            self.physical_plausibility,
            self.temporal_consistency,
            self.unit_validity,
            self.cross_signal_consistency,
        )

    def to_dict(self) -> dict:
        return {
            "signal_id": self.signal_id,
            "z": {
                "f_freshness": round(self.freshness, 4),
                "c_completeness": round(self.completeness, 4),
                "p_physical": round(self.physical_plausibility, 4),
                "t_temporal": round(self.temporal_consistency, 4),
                "u_unit": round(self.unit_validity, 4),
                "x_cross_signal": round(self.cross_signal_consistency, 4),
            },
            "r_q": round(self.reliability_q, 4),
            "sample_count": self.sample_count,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class QueryIntegrityReport:
    query_tool: str
    target_signals: tuple[str, ...]
    subgraph_signals: tuple[str, ...]
    signal_qualities: dict[str, SignalQuality]
    overall_reliability: float
    decision: str  # "sufficient" | "corroborate" | "abstain"
    reasons: tuple[str, ...]
    corroboration_notes: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "query_tool": self.query_tool,
            "target_signals": list(self.target_signals),
            "subgraph_signals": list(self.subgraph_signals),
            "overall_reliability": round(self.overall_reliability, 4),
            "decision": self.decision,
            "reasons": list(self.reasons),
            "corroboration_notes": list(self.corroboration_notes),
            "signals": {k: v.to_dict() for k, v in self.signal_qualities.items()},
        }


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _mad(vals: list[float]) -> float:
    if len(vals) < 3:
        return 0.0
    med = statistics.median(vals)
    return statistics.median(abs(v - med) for v in vals)


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 5:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 1e-12 or vy <= 1e-12:
        return None
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return cov / math.sqrt(vx * vy)


def _longest_constant_run(vals: list[float], eps: float = 1e-6) -> int:
    if not vals:
        return 0
    best = cur = 1
    for i in range(1, len(vals)):
        if abs(vals[i] - vals[i - 1]) <= eps:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best


def _score_freshness(
    node: SignalNode,
    ts_list: list[int],
    vals: list[float],
    window_start: int,
    window_end: int,
    all_series: dict[str, list[tuple[int, float]]],
    reasons: list[str],
) -> float:
    if not ts_list:
        reasons.append(f"{node.signal_id}: no samples (stale/empty)")
        return 0.0
    score = 1.0
    # Compare latest timestamp against peer channels in the same window (handles sparse driving windows)
    peer_last = [s[-1][0] for sid, s in all_series.items() if sid != node.signal_id and s]
    ref_end = max(peer_last) if peer_last else window_end
    span = max(node.expected_cadence_s * 10, window_end - window_start)
    lag = ref_end - ts_list[-1]
    if lag > max(600, int(0.15 * span)):
        frac_lag = min(1.0, lag / max(1.0, float(span)))
        score *= max(0.1, 1.0 - 1.4 * frac_lag)
        reasons.append(f"{node.signal_id}: stale tail lag ({lag} s behind active telemetry)")

    # Detect stale repeating blocks (e.g. sensor repeating old block or frozen tail)
    n = len(vals)
    if n >= 8:
        tail_run = 1
        for i in range(n - 1, 0, -1):
            if abs(vals[i] - vals[i - 1]) <= 1e-6:
                tail_run += 1
            else:
                break
        if tail_run >= max(6, int(0.25 * n)):
            score *= max(0.15, 1.0 - (tail_run / n))
            reasons.append(f"{node.signal_id}: repeated stale values at tail ({tail_run}/{n} samples)")

        # Also detect duplicated timestamps or non-advancing clock
        uniq_ts = len(set(ts_list))
        if uniq_ts < n:
            dup_frac = (n - uniq_ts) / n
            score *= max(0.1, 1.0 - 1.5 * dup_frac)
            reasons.append(f"{node.signal_id}: duplicate timestamps ({n - uniq_ts})")

    return _clamp01(score)


def _score_completeness(
    node: SignalNode,
    ts_list: list[int],
    window_start: int,
    window_end: int,
    all_series: dict[str, list[tuple[int, float]]],
    reasons: list[str],
) -> float:
    """Signal-local, active-window completeness score in [0, 1].

    1. Distinguishes vehicle sleep/between-trip gaps (no peer telemetry active) from
       genuine signal dropouts (peers actively logging while this channel is silent).
    2. Computes expected cadence independently per signal (`own_dt`) so legitimately
       lower-frequency channels (e.g., 10-30 s UDS thermal polling alongside 200 ms
       vehicle speed) are never falsely flagged as missing data.
    """
    n = len(ts_list)
    if n == 0:
        reasons.append(f"{node.signal_id}: 0 samples in requested window")
        return 0.0

    # Active peer timestamps clipped to the requested query window
    clipped_peers: list[list[int]] = []
    for sid, s in all_series.items():
        if sid == node.signal_id or not s:
            continue
        pts = [int(t) for t, _ in s if window_start <= int(t) <= window_end]
        if pts:
            clipped_peers.append(pts)

    peer_union = sorted({t for p in clipped_peers for t in p}) if clipped_peers else []
    if peer_union:
        active_span = max(1, peer_union[-1] - peer_union[0])
    else:
        active_span = max(1, window_end - window_start)

    # Very sparse series (e.g., Renumics 2-point PT.BattHV.Temp over a 45-min trip),
    # while allowing genuinely short windows (e.g., 2 one-minute rollups over a 61 s trip)
    if n < 4:
        expected_n = max(1, int(round(active_span / max(1, node.expected_cadence_s))))
        if peer_union and active_span >= 300:
            expected_n = max(expected_n, min(len(peer_union), 10))
        ratio = min(1.0, n / float(max(1, expected_n)))
        if ratio < 0.78:
            reasons.append(f"{node.signal_id}: sparse coverage ({n}/{expected_n} expected samples)")
        return _clamp01(ratio)

    dts = [ts_list[i] - ts_list[i - 1] for i in range(1, n) if ts_list[i] > ts_list[i - 1]]
    own_dt = max(1.0, float(statistics.median(dts))) if dts else float(max(1, node.expected_cadence_s))
    sorted_dts = sorted(dts)
    p90_dt = float(sorted_dts[int(0.90 * (len(sorted_dts) - 1))]) if len(sorted_dts) >= 4 else own_dt

    # Estimate total active time in the window (sum of peer intervals <= 10 min, excluding overnight sleep)
    if len(peer_union) >= 2:
        peer_dts = [peer_union[i] - peer_union[i - 1] for i in range(1, len(peer_union))]
        peer_med_dt = max(1.0, float(statistics.median(peer_dts)))
        sleep_cut = max(600.0, 10.0 * max(own_dt, peer_med_dt))
        active_dur = sum(d for d in peer_dts if d <= sleep_cut)
        active_dur = max(own_dt * n, float(active_dur))
    else:
        sleep_cut = max(600.0, 10.0 * own_dt)
        active_dur = max(1.0, float(sum(d for d in dts if d <= sleep_cut)))

    # 1. Signal-local ACTIVE dropout check: a gap in ts_list only counts as a missing-data
    #    dropout when peer telemetry WAS actively logging during that gap (not vehicle sleep!).
    #    Respects signal-local variable-rate UDS polling via capped p90_dt while catching long bursts.
    gap_thresh = max(4.0 * own_dt, 2.0 * min(p90_dt, 90.0), min(210.0, 0.22 * active_dur))
    active_dropped_s = 0.0
    max_active_gap = 0.0

    # Check interior gaps plus leading/trailing active gaps
    check_intervals: list[tuple[int, int]] = [(ts_list[i - 1], ts_list[i]) for i in range(1, n)]
    if peer_union:
        if ts_list[0] > peer_union[0]:
            check_intervals.append((peer_union[0], ts_list[0]))
        if peer_union[-1] > ts_list[-1]:
            check_intervals.append((ts_list[-1], peer_union[-1]))

    import bisect

    for a, b in check_intervals:
        span_ab = b - a
        if span_ab <= gap_thresh:
            continue
        if peer_union:
            lo = bisect.bisect_right(peer_union, a)
            hi = bisect.bisect_left(peer_union, b)
            in_gap = peer_union[lo:hi]
            if len(in_gap) < 3:
                continue  # vehicle was asleep / no peer telemetry active during this gap
            gap_active = sum(
                in_gap[j] - in_gap[j - 1]
                for j in range(1, len(in_gap))
                if (in_gap[j] - in_gap[j - 1]) <= sleep_cut
            )
            if gap_active > gap_thresh:
                active_dropped_s += gap_active + 2.0 * own_dt
                if gap_active > max_active_gap:
                    max_active_gap = float(gap_active)
        else:
            # No peers available: treat sub-sleep interior gaps > gap_thresh as dropouts
            if span_ab <= sleep_cut:
                active_dropped_s += span_ab - own_dt
                if span_ab > max_active_gap:
                    max_active_gap = float(span_ab)

    interior_cov = max(0.0, 1.0 - active_dropped_s / max(1.0, active_dur))
    score = interior_cov
    if max_active_gap > 0.0:
        gap_frac = min(0.75, max_active_gap / max(1.0, active_dur))
        if gap_frac >= 0.20:
            score = min(score, max(0.1, 1.0 - 1.45 * gap_frac))

    # 2. Same-cadence exact-count comparison (preserves 100% recall on same-rate missing faults
    #    without ever penalizing legitimately slower-rate signals like 20s UDS temp vs 200ms speed)
    same_cadence_peers = []
    for p in clipped_peers:
        if len(p) >= 4:
            p_dts = [p[i] - p[i - 1] for i in range(1, len(p)) if p[i] > p[i - 1]]
            if p_dts:
                p_dt = float(statistics.median(p_dts))
                if abs(p_dt - own_dt) <= 0.25 * max(own_dt, p_dt):
                    same_cadence_peers.append(p)

    if same_cadence_peers:
        peer_max_n = max(len(p) for p in same_cadence_peers)
        same_ratio = min(1.0, n / max(1.0, float(peer_max_n)))
        # Only penalize when there is an actual active dropout (not a slightly slower UDS poll)
        if same_ratio < 0.78 and (max_active_gap > 0.0 or same_ratio < 0.65):
            score = min(score, same_ratio)

    if score < 0.78:
        if max_active_gap > 0.0:
            reasons.append(
                f"{node.signal_id}: active missing dropout (max active gap {max_active_gap:.0f} s "
                f"vs {own_dt:.0f} s cadence, completeness {score*100:.0f}%)"
            )
        else:
            reasons.append(f"{node.signal_id}: missing interval (completeness {score*100:.0f}%)")

    return _clamp01(score)


def _score_physical(
    node: SignalNode,
    vals: list[float],
    reasons: list[str],
) -> float:
    n = len(vals)
    if n == 0:
        return 0.0
    in_bounds = sum(1 for v in vals if node.min_val <= v <= node.max_val)
    bound_frac = in_bounds / n
    score = bound_frac
    if bound_frac < 0.99:
        oob = n - in_bounds
        score = min(score, max(0.0, 1.0 - 3.0 * (oob / n)))
        reasons.append(f"{node.signal_id}: {oob}/{n} samples outside physical bounds [{node.min_val}, {node.max_val}]")

    # Stuck-at-constant detector (e.g., Mach-E -750A or frozen sensor)
    if n >= 8:
        run = _longest_constant_run(vals)
        stdev = statistics.pstdev(vals) if n >= 2 else 0.0
        if stdev < node.min_active_std and run >= max(8, int(0.5 * n)):
            score = min(score, 0.15)
            reasons.append(f"{node.signal_id}: stuck-at constant value ({vals[0]:.2f}, std={stdev:.4f})")
        elif run >= max(10, int(0.35 * n)):
            score = min(score, max(0.2, 1.0 - 1.2 * (run / n)))
            reasons.append(f"{node.signal_id}: prolonged flatline run ({run}/{n} samples)")
    return _clamp01(score)


def _score_temporal(
    node: SignalNode,
    ts_list: list[int],
    vals: list[float],
    reasons: list[str],
) -> float:
    n = len(vals)
    if n < 3:
        return 1.0 if n > 0 else 0.0
    score = 1.0

    # Non-monotone timestamp order
    out_of_order = sum(1 for i in range(1, n) if ts_list[i] <= ts_list[i - 1])
    if out_of_order > 0:
        score *= max(0.1, 1.0 - 2.0 * (out_of_order / n))
        reasons.append(f"{node.signal_id}: non-monotonic timestamps ({out_of_order})")

    # Spike detection: slew-rate violation OR isolated local neighbor jump
    # (distinguishes genuine smooth physical thermal ramps from single-point sensor spikes)
    span_ref = max(1.0, node.max_val - node.min_val)
    step_diffs = [
        abs(vals[i] - vals[i - 1])
        for i in range(1, n)
        if 0 < (ts_list[i] - ts_list[i - 1]) <= 300
    ]
    local_step_scale = max(statistics.median(step_diffs) if step_diffs else 0.0, node.min_active_std * 4.0)
    spikes = 0
    for i in range(n):
        slew_bad = False
        if i > 0:
            dt_raw_min = (ts_list[i] - ts_list[i - 1]) / 60.0
            dt_eff_min = max(1.0, dt_raw_min)
            if 0.0 < dt_raw_min <= 10.0 and abs(vals[i] - vals[i - 1]) / dt_eff_min > node.max_slew_per_min:
                slew_bad = True
        local_jump = False
        if 0 < i < n - 1:
            dt_prev = ts_list[i] - ts_list[i - 1]
            dt_next = ts_list[i + 1] - ts_list[i]
            if 0 < dt_prev <= 300 and 0 < dt_next <= 300:
                interp = 0.5 * (vals[i - 1] + vals[i + 1])
                jump = abs(vals[i] - interp)
                if jump > max(0.35 * span_ref, 15.0 * local_step_scale):
                    local_jump = True
        if slew_bad or local_jump:
            spikes += 1
    if spikes > 0:
        # Even 1-3 extreme spikes can ruin max-drop / pre-event queries
        pen = min(0.85, 0.35 + 0.15 * spikes) if spikes <= 3 else min(0.95, 0.65 + 2.0 * (spikes / n))
        score = min(score, 1.0 - pen)
        reasons.append(f"{node.signal_id}: {spikes} temporal spike/slew violation(s)")

    # Gradual sensor drift detector on stationary/bounded signals (not monotone discharging SoC/range)
    if n >= 16 and node.signal_id in ("battery_temp_c", "speed_kmh", "energy_kwh_100km", "compressor_power_w"):
        q = max(4, n // 4)
        first_med = statistics.median(vals[:q])
        last_med = statistics.median(vals[-q:])
        drift_mag = abs(last_med - first_med)
        local_med = statistics.median(step_diffs) if step_diffs else 0.0
        if drift_mag > max(0.15 * span_ref, 8.0 * max(local_med, node.min_active_std * 2.0)):
            # Check monotonicity of quartile medians
            q_meds = [
                statistics.median(vals[i * q : min(n, (i + 1) * q)])
                for i in range(4)
                if vals[i * q : min(n, (i + 1) * q)]
            ]
            mono_up = all(q_meds[i] <= q_meds[i + 1] + 0.25 for i in range(len(q_meds) - 1))
            mono_dn = all(q_meds[i] >= q_meds[i + 1] - 0.25 for i in range(len(q_meds) - 1))
            if mono_up or mono_dn:
                score = min(score, 0.35)
                reasons.append(f"{node.signal_id}: sustained monotonic drift ({first_med:.1f} -> {last_med:.1f} {node.unit})")

    return _clamp01(score)


def _score_unit_validity(
    node: SignalNode,
    vals: list[float],
    reasons: list[str],
) -> float:
    n = len(vals)
    if n == 0:
        return 0.0
    score = 1.0
    med = statistics.median(vals)

    # 1. Sign inversion on strictly non-negative channels
    if not node.allow_negative:
        neg_cnt = sum(1 for v in vals if v < -1e-6)
        if neg_cnt > 0:
            neg_frac = neg_cnt / n
            score = min(score, max(0.0, 1.0 - 2.5 * neg_frac))
            reasons.append(f"{node.signal_id}: negative values on non-negative channel ({neg_cnt}/{n}, possible sign inversion)")

    # 2. Known unit-mismatch signatures
    if node.signal_id == "battery_temp_c":
        kelvin_cnt = sum(1 for v in vals if 230.0 <= v <= 390.0)
        if kelvin_cnt / n >= 0.25:
            score = min(score, 0.05)
            reasons.append(f"{node.signal_id}: Kelvin-scale values detected in °C channel (median={med:.1f})")
    elif node.signal_id == "soc_pct":
        frac_cnt = sum(1 for v in vals if 0.0 < v <= 1.05)
        if frac_cnt / n >= 0.8 and max(vals) <= 1.05:
            score = min(score, 0.1)
            reasons.append(f"{node.signal_id}: fractional [0..1] scale detected in % channel (max={max(vals):.2f})")
    elif node.signal_id == "energy_kwh_100km":
        wh_km_cnt = sum(1 for v in vals if v > 90.0)
        if wh_km_cnt / n >= 0.5:
            score = min(score, 0.1)
            reasons.append(f"{node.signal_id}: Wh/km scale suspected in kWh/100 km channel (median={med:.1f})")

    return _clamp01(score)


def _aligned_pairs(
    a: list[tuple[int, float]], b: list[tuple[int, float]]
) -> tuple[list[float], list[float], float]:
    """Return (vals_a, vals_b, ts_jaccard) on exact matching timestamps."""
    map_a = {t: v for t, v in a}
    map_b = {t: v for t, v in b}
    inter = sorted(set(map_a) & set(map_b))
    union_n = len(set(map_a) | set(map_b))
    jaccard = len(inter) / max(1, union_n)
    return [map_a[t] for t in inter], [map_b[t] for t in inter], jaccard


def _score_cross_signal(
    node: SignalNode,
    subgraph: QuerySubgraph,
    all_series: dict[str, list[tuple[int, float]]],
    reasons: list[str],
    corrob_notes: list[str],
) -> float:
    sid = node.signal_id
    my_series = all_series.get(sid, [])
    if len(my_series) < 4:
        return 1.0 if my_series else 0.0

    score = 1.0
    # 1. Timestamp alignment / time-shift check against TEMPORAL / PHYSICAL neighbors
    coupled = [
        e.dst if e.src == sid else e.src
        for e in subgraph.edges
        if (e.src == sid or e.dst == sid)
        and e.relation in (RelationType.PHYSICAL, RelationType.TEMPORAL, RelationType.RELIABILITY)
    ]
    for peer in coupled:
        p_series = all_series.get(peer, [])
        if len(p_series) < 5:
            continue
        va, vb, jac = _aligned_pairs(my_series, p_series)
        # If lengths are similar (not a missing-data fault) yet timestamp overlap collapsed -> time_shift!
        len_ratio = min(len(my_series), len(p_series)) / max(len(my_series), len(p_series))
        if len_ratio >= 0.75 and jac < 0.55:
            score = min(score, max(0.1, jac))
            reasons.append(f"{sid} vs {peer}: timestamp misalignment / time shift (overlap={jac:.2f})")
            continue

        # 2. Range <-> SoC physical proportionality & contradiction check
        if {sid, peer} == {"range_km", "soc_pct"} and len(va) >= 6:
            r_vals = va if sid == "range_km" else vb
            s_vals = vb if sid == "range_km" else va
            corr = _pearson(r_vals, s_vals)
            # Check positive-SoC ratio range/soc consistency
            ratios = [r / s for r, s in zip(r_vals, s_vals) if s > 5.0 and r >= 0.0]
            if corr is not None and corr < -0.25:
                score = min(score, 0.15)
                reasons.append(f"{sid} vs {peer}: physical contradiction (corr={corr:.2f}, range opposes SoC)")
            elif ratios and len(ratios) >= 6:
                med_r = statistics.median(ratios)
                if med_r > 0:
                    cv = statistics.pstdev(ratios) / med_r
                    if cv > 0.35:
                        score = min(score, 0.30)
                        reasons.append(f"{sid} vs {peer}: unstable range/SoC ratio (CV={cv:.2f})")
                    else:
                        corrob_notes.append(f"{sid}<->{peer} physically consistent (ratio CV={cv:.2f})")

        # 3. Range <-> Energy <-> SoC capacity invariant (R * E / SoC ~ usable_kWh)
        if sid in ("range_km", "energy_kwh_100km", "soc_pct") and peer in ("range_km", "energy_kwh_100km", "soc_pct"):
            if all(k in all_series and len(all_series[k]) >= 6 for k in ("range_km", "energy_kwh_100km", "soc_pct")):
                m_r = {t: v for t, v in all_series["range_km"]}
                m_e = {t: v for t, v in all_series["energy_kwh_100km"]}
                m_s = {t: v for t, v in all_series["soc_pct"]}
                common = sorted(set(m_r) & set(m_e) & set(m_s))
                caps = [
                    (m_r[t] * m_e[t]) / m_s[t]
                    for t in common
                    if m_s[t] > 5.0 and m_e[t] > 1.0 and m_r[t] > 0.0
                ]
                if len(caps) >= 6:
                    med_cap = statistics.median(caps)
                    # Plausible EV usable pack capacity is ~18..200 kWh and stable within a vehicle
                    if not (15.0 <= med_cap <= 220.0):
                        score = min(score, 0.20)
                        reasons.append(f"{sid}: implausible implied battery capacity ({med_cap:.1f} kWh)")
                    else:
                        cap_cv = statistics.pstdev(caps) / max(med_cap, 1e-6)
                        if cap_cv > 0.28:
                            score = min(score, 0.28)
                            reasons.append(f"{sid}: energy-range-SoC contradiction (capacity CV={cap_cv:.2f})")

        # 4. Dual velocity sensor corroboration (speed_kmh <-> gps_speed_kmh)
        if {sid, peer} == {"speed_kmh", "gps_speed_kmh"} and len(va) >= 5:
            disagreements = sum(
                1 for x, y in zip(va, vb)
                if max(abs(x), abs(y)) > 10.0 and abs(x - y) / max(abs(x), abs(y)) > 0.20
            )
            if disagreements / len(va) > 0.15:
                score = min(score, 0.15)
                reasons.append(f"{sid} vs {peer}: velocity sensor contradiction ({disagreements}/{len(va)} points)")

        # 5. Speed vs Energy sign / operating-state check
        if {sid, peer} == {"speed_kmh", "energy_kwh_100km"} and len(va) >= 6:
            sp = va if sid == "speed_kmh" else vb
            en = vb if sid == "speed_kmh" else va
            # Check if speed > 15 while energy <= 0 or vice-versa contradiction
            bad_state = sum(1 for s_v, e_v in zip(sp, en) if s_v > 15.0 and e_v <= 0.5)
            if bad_state / len(va) > 0.15:
                score = min(score, 0.20)
                reasons.append(f"{sid} vs {peer}: driving operating-state contradiction")

    # 6. P = V * I check when electrical channels exist
    if sid in ("pack_voltage_v", "pack_current_a", "pack_power_kw"):
        if all(k in all_series and len(all_series[k]) >= 5 for k in ("pack_voltage_v", "pack_current_a", "pack_power_kw")):
            mv = {t: v for t, v in all_series["pack_voltage_v"]}
            mi = {t: v for t, v in all_series["pack_current_a"]}
            mp = {t: v for t, v in all_series["pack_power_kw"]}
            common = sorted(set(mv) & set(mi) & set(mp))
            if len(common) >= 5:
                bad_vi = sum(
                    1 for t in common
                    if abs((mv[t] * mi[t] / 1000.0) - mp[t]) > max(3.0, 0.15 * abs(mp[t]))
                )
                if bad_vi / len(common) > 0.15:
                    score = min(score, 0.15)
                    reasons.append(f"{sid}: P != V*I physical violation ({bad_vi}/{len(common)})")

    return _clamp01(score)


def compute_signal_quality(
    node: SignalNode,
    query_tool: str,
    subgraph: QuerySubgraph,
    all_series: dict[str, list[tuple[int, float]]],
    window_start: int,
    window_end: int,
    corrob_notes: list[str] | None = None,
) -> SignalQuality:
    """Compute z_i = [f, c, p, t, u, x] and query-conditioned r_i(q) = g(z_i, q, G_q)."""
    pts = all_series.get(node.signal_id, [])
    ts_list = [int(t) for t, _ in pts]
    vals = [float(v) for _, v in pts]
    reasons: list[str] = []
    notes = corrob_notes if corrob_notes is not None else []

    f_i = _score_freshness(node, ts_list, vals, window_start, window_end, all_series, reasons)
    c_i = _score_completeness(node, ts_list, window_start, window_end, all_series, reasons)
    p_i = _score_physical(node, vals, reasons)
    t_i = _score_temporal(node, ts_list, vals, reasons)
    u_i = _score_unit_validity(node, vals, reasons)
    x_i = _score_cross_signal(node, subgraph, all_series, reasons, notes)

    w = QUERY_WEIGHTS.get(query_tool, QUERY_WEIGHTS["default"])
    z = (f_i, c_i, p_i, t_i, u_i, x_i)
    weighted = sum(wi * zi for wi, zi in zip(w, z))

    # Critical-failure floor: a severe defect in a query-critical dimension cannot be averaged away.
    critical_floor = min(p_i, u_i, x_i)
    if query_tool in ("largest_daily_drop", "signal_before_event", "pre_event_replay"):
        critical_floor = min(critical_floor, t_i, f_i)
    else:
        critical_floor = min(critical_floor, c_i, t_i if t_i < 0.45 else 1.0, f_i if f_i < 0.45 else 1.0)

    r_q = _clamp01(min(weighted, 0.35 * weighted + 0.65 * critical_floor))
    return SignalQuality(
        signal_id=node.signal_id,
        freshness=f_i,
        completeness=c_i,
        physical_plausibility=p_i,
        temporal_consistency=t_i,
        unit_validity=u_i,
        cross_signal_consistency=x_i,
        reliability_q=r_q,
        sample_count=len(pts),
        reasons=tuple(reasons),
    )


def assess_query_integrity(
    query_tool: str,
    target_signals: list[str] | tuple[str, ...],
    all_series: dict[str, list[tuple[int, float]]],
    window_start: int,
    window_end: int,
    *,
    graph: SignalGraph | None = None,
    abstain_threshold: float = 0.65,
    corroborate_threshold: float = 0.80,
) -> QueryIntegrityReport:
    """Assess telemetry integrity conditioned on query tool q and subgraph G_q."""
    g = graph or build_default_graph()
    subgraph = g.extract_query_subgraph(query_tool, target_signals, available_signals=set(all_series.keys()))
    qualities: dict[str, SignalQuality] = {}
    corrob_notes: list[str] = []
    reasons: list[str] = []

    for sid in subgraph.target_signals:
        node = subgraph.nodes[sid]
        q_score = compute_signal_quality(node, query_tool, subgraph, all_series, window_start, window_end, corrob_notes)
        qualities[sid] = q_score
        reasons.extend(q_score.reasons)

    overall = min((q.reliability_q for q in qualities.values()), default=1.0)
    if overall < abstain_threshold:
        decision = "abstain"
    elif overall < corroborate_threshold:
        decision = "corroborate"
    else:
        decision = "sufficient"

    return QueryIntegrityReport(
        query_tool=query_tool,
        target_signals=subgraph.target_signals,
        subgraph_signals=subgraph.all_signals,
        signal_qualities=qualities,
        overall_reliability=overall,
        decision=decision,
        reasons=tuple(dict.fromkeys(reasons)),
        corroboration_notes=tuple(dict.fromkeys(corrob_notes)),
    )


def load_window_series(
    reader: Reader,
    vehicle_key: str,
    signal_ids: list[str] | tuple[str, ...],
    start_ts: int,
    end_ts: int,
) -> dict[str, list[tuple[int, float]]]:
    """Load time-series points [(ts, val), ...] from SQLite samples table for Q-SIG."""
    meta = cat.VEHICLES[vehicle_key]
    src_ids = tuple(meta["sources"])
    ph = ",".join("?" * len(src_ids))
    valid_sigs = [s for s in signal_ids if s in cat.SIGNAL_BY_ID]
    if not valid_sigs:
        return {}
    cols = ", ".join(valid_sigs)
    rows = reader.fetchall(
        f"SELECT ts, {cols} FROM samples WHERE source_id IN ({ph}) AND ts >= ? AND ts < ? ORDER BY ts",
        (*src_ids, start_ts, end_ts),
    )
    out: dict[str, list[tuple[int, float]]] = {s: [] for s in valid_sigs}
    for row in rows:
        ts = int(row[0])
        for idx, s in enumerate(valid_sigs, start=1):
            val = row[idx]
            if val is not None:
                out[s].append((ts, float(val)))
    return out
