"""Proactive co-pilot: grounded, deterministic driver alerts computed from the store (no LLM).

``evaluate(store, now)`` is a pure function of the store contents and the reference time ``now``.
It returns candidate alerts. ``AlertFilter`` applies the stateful anti-spam rules (arming,
clearing, dedup, cooldown, driving-mode speech limit) and ``CopilotWatcher`` is the daemon
thread that runs both every ``PERIOD_S`` seconds. The thread is started only by the server
startup path (``server.make_server(..., enable_copilot=True)``), never on import.

Alert families (only signals that exist in the store):
  * battery_temp  : safety_gate tiers (45 caution / 50 takeover / 60 lock) on samples.battery_temp_c.
  * range         : samples.range_km against the planned remaining distance.
  * dtc           : new DTC_CONFIRMED / DTC_REPORTED events. Tyre pressure is not catalogued, so it is absent.
  * consumption   : PELT (pelt_l2) changepoint on samples.energy_kwh_100km.

Trend rule: Theil-Sen slope over the last window, time-to-threshold, and suppression when
n < MIN_SAMPLES, R^2 < MIN_R2 or the horizon is > MAX_HORIZON_MIN. Forecast wording always
carries the label "(trend extrapolation)".

Every number shown is taken from the ``figures`` dict of its alert. ``verify_alert`` runs
cel/verifier.verify_claim on that dict and an alert that fails is never returned.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import time
import sqlite3
import statistics
import threading
from dataclasses import dataclass, field
from typing import Any

from cel.ledger import EvidenceRecord
from cel.verifier import verify_claim
from safety import safety_gate as sgate

from . import catalogue as cat
from . import changepoint as cp
from . import tools

# ---- thresholds (fixed before the backtest; not tuned on the reported episodes) ----
BATTERY_TIERS = (  # (temperature threshold C, safety_gate severity, alert tier)
    (45.0, "DRIVE_CAUTION", "caution"),
    (50.0, "PULL_OVER_SOON", "amber"),
    (60.0, "STOP_SAFELY", "red"),
)
TREND_WINDOW_MIN = 10.0     # minutes of history for the battery and range trends
CONSUMPTION_WINDOW_MIN = 60.0
DTC_WINDOW_MIN = 15.0
MIN_SAMPLES = 6            # K: fewer samples in the trend window -> suppressed
MIN_R2 = 0.6               # R^2 below this -> suppressed
MAX_HORIZON_MIN = 30.0     # time-to-threshold above this -> suppressed
FRESH_S = 300              # a current-state alert needs a sample at most this old
CHANGEPOINT_RECENT = 12    # changepoint must be among the last this many samples
CHANGE_MIN_PCT = 15.0      # minimum relative mean shift for a consumption alert
ARM_N = 2                  # consecutive evaluations before a non-red alert is shown
CLEAR_N = 3                # consecutive absences before an alert is cleared
KEY_COOLDOWN_S = 300       # same alert key is not re-shown within this time
SPOKEN_GAP_S = 120         # driving mode: at most one spoken alert per this interval
PERIOD_S = 5               # watcher evaluation cadence
# Live feed only (1 Hz ring). The normal sim is 34.2 +/- 0.6 C with a ~94 s sine, so a short rising
# slice fits a line with R^2 near 1 and must not be extrapolated far. These gates stop that:
LIVE_MIN_SAMPLES = 10      # 10 s of 1 Hz frames before any trend is fitted
LIVE_MIN_RISE_C = 1.5      # fitted rise across the window must exceed the sim's +/-0.6 C noise band
LIVE_HORIZON_FACTOR = 1.0  # time-to-threshold may not exceed the span of the fitted samples

SAFE_ACTION = {  # wording mirrors safety_gate action_text for the same tiers
    "red": "Stop safely as soon as possible and switch off the vehicle; do not continue driving.",
    "amber": "Take manual control and pull over when safe to inspect the active vehicle warning.",
    "caution": "Drive with caution and schedule a service or charging stop soon.",
}
TIER_RANK = {"red": 3, "amber": 2, "caution": 1}


@dataclass
class Alert:
    key: str
    family: str
    tier: str
    text: str
    why: list[dict[str, Any]]
    what_to_do: str
    figures: dict[str, Any]
    trend: dict[str, Any] | None
    ts: int
    source: str
    spoken: bool = False
    verified: bool = False
    verification: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        return d


# ---------------------------------------------------------------- store access (read-only)

def _connect(store: str | sqlite3.Connection) -> sqlite3.Connection:
    if isinstance(store, sqlite3.Connection):
        return store
    return sqlite3.connect(f"file:{store}?mode=ro", uri=True)


def _sources(vehicle_key: str) -> tuple[str, ...]:
    v = cat.VEHICLES.get(vehicle_key)
    if v is None:
        raise ValueError(f"unknown vehicle {vehicle_key!r}")
    return tuple(v["sources"])


def latest_ts(store, vehicle_key: str = "synthetic") -> int | None:
    conn = _connect(store)
    src = _sources(vehicle_key)
    row = conn.execute(
        f"SELECT MAX(ts) FROM samples WHERE source_id IN ({','.join('?' * len(src))})", src
    ).fetchone()
    return int(row[0]) if row and row[0] is not None else None


def _samples(conn, src: tuple, t0: float, t1: float) -> list[dict[str, Any]]:
    cur = conn.execute(
        f"SELECT ts, speed_kmh, soc_pct, battery_temp_c, energy_kwh_100km, range_km, compressor_power_w "
        f"FROM samples WHERE source_id IN ({','.join('?' * len(src))}) AND ts >= ? AND ts <= ? ORDER BY ts",
        (*src, t0, t1),
    )
    return [dict(zip(("ts", "speed_kmh", "soc_pct", "battery_temp_c", "energy_kwh_100km", "range_km",
                      "compressor_power_w"), r))
            for r in cur.fetchall()]


# ---------------------------------------------------------------- statistics

def theil_sen(xs: list[float], ys: list[float]) -> tuple[float, float] | None:
    """Theil-Sen estimator: (slope, intercept). None when the x values are all equal."""
    slopes = []
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            dx = xs[j] - xs[i]
            if dx != 0:
                slopes.append((ys[j] - ys[i]) / dx)
    if not slopes:
        return None
    slope = statistics.median(slopes)
    intercept = statistics.median(y - slope * x for x, y in zip(xs, ys))
    return slope, intercept


def r_squared(xs: list[float], ys: list[float], slope: float, intercept: float) -> float:
    mean_y = sum(ys) / len(ys)
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    if ss_tot <= 0:
        return 0.0
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    return max(0.0, 1.0 - ss_res / ss_tot)


def trend_forecast(points: list[tuple[float, float]], threshold: float, now_min: float,
                   direction: str = "up", *, min_samples: int = MIN_SAMPLES,
                   max_horizon: float = MAX_HORIZON_MIN) -> dict[str, Any] | None:
    """Time-to-threshold from a Theil-Sen fit, or None when the fit must be suppressed.

    points: (minutes relative to now, value). direction "up" means the value rises to the
    threshold; "down" means it falls to it. Returns eta_min, slope, intercept, r2, n.
    """
    n = len(points)
    if n < min_samples:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    fit = theil_sen(xs, ys)
    if fit is None:
        return None
    slope, intercept = fit
    r2 = r_squared(xs, ys, slope, intercept)
    if r2 < MIN_R2:
        return None
    if direction == "up" and slope <= 0:
        return None
    if direction == "down" and slope >= 0:
        return None
    current = intercept + slope * now_min
    eta = (threshold - current) / slope
    if eta <= 0 or eta > max_horizon:
        return None
    return {"eta_min": eta, "slope": slope, "intercept": intercept, "r2": r2, "n": n,
            "current": current}


# ---------------------------------------------------------------- alert families

def _battery_alerts(rows: list[dict], now: int, src_name: str, *, live: bool = False) -> list[Alert]:
    pts = [(r["ts"], float(r["battery_temp_c"])) for r in rows if r["battery_temp_c"] is not None]
    if not pts:
        return []
    now_min = 0.0
    tl = [((t - now) / 60.0, v) for t, v in pts]
    latest_ts_, latest = pts[-1]
    out: list[Alert] = []
    # Current state: the gate tier the latest reading already sits in (fresh readings only).
    if now - latest_ts_ <= FRESH_S:
        for thr, sev, tier in reversed(BATTERY_TIERS):
            if latest >= thr:
                fig = {"temp_c": round(latest, 1), "threshold_c": thr}
                out.append(_mk(
                    key=f"battery_temp:{tier}", family="battery_temp", tier=tier,
                    text=(f"Battery is at {fig['temp_c']:.1f} °C, above the {thr:.0f} °C "
                          f"{'stop' if tier == 'red' else 'takeover' if tier == 'amber' else 'caution'} tier."),
                    why=[], figures=fig, trend=None, now=now, source=src_name,
                    signals=("battery_temp_c",), method="state_threshold", n=len(pts)))
                return out
    # Trend: nearest threshold above the latest reading.
    for thr, sev, tier in BATTERY_TIERS:
        if latest < thr:
            if live:
                span = tl[-1][0] - tl[0][0]  # minutes covered by the fitted samples
                if span <= 0:
                    return []
                fc = trend_forecast(tl, thr, 0.0, "up", min_samples=LIVE_MIN_SAMPLES,
                                    max_horizon=LIVE_HORIZON_FACTOR * span)
                if fc is None or fc["slope"] * span < LIVE_MIN_RISE_C:
                    return []
            else:
                fc = trend_forecast(tl, thr, 0.0, "up")
            if fc is None:
                return []
            fig = {"temp_c": round(latest, 1), "threshold_c": thr, "eta_min": round(fc["eta_min"], 1),
                   "r2": round(fc["r2"], 2), "n": fc["n"], "slope_c_per_min": round(fc["slope"], 3)}
            why = _battery_causes(rows, now, fc)
            out.append(_mk(
                key=f"battery_temp:{tier}", family="battery_temp", tier=tier,
                text=(f"Battery temperature is rising. At the current trend, it reaches {thr:.0f} °C "
                      f"in about {fig['eta_min']:.0f} min (trend extrapolation). "
                      f"Fit: R² {fig['r2']:.2f}, n={fig['n']}."),
                why=why, figures=fig, trend={"points": [[round(x, 2), round(y, 2)] for x, y in tl],
                                              "threshold": thr, "slope": fc["slope"],
                                              "intercept": fc["intercept"], "eta_min": fig["eta_min"],
                                              "r2": fig["r2"], "n": fig["n"]},
                now=now, source=src_name, signals=("battery_temp_c",), method="trend_theil_sen", n=fc["n"]))
            return out
    return out


def _median(xs: list[float]) -> float | None:
    return statistics.median(xs) if xs else None


def _battery_causes(rows: list[dict], now: int, fc: dict) -> list[dict[str, Any]]:
    """Top 2 factors from the RCA ranker (bench/eval_rca_suite.score_episode) on store features."""
    from bench import eval_rca_suite as rca  # lazy: the ranker lives in the bench suite

    temps = [float(r["battery_temp_c"]) for r in rows if r["battery_temp_c"] is not None]
    energy = [float(r["energy_kwh_100km"]) for r in rows if r["energy_kwh_100km"] is not None]
    comp = [float(r["compressor_power_w"]) for r in rows if r.get("compressor_power_w") is not None]
    base = temps[0]
    # HVAC excess: compressor power, median of the last 5 vs the first 5 readings in the window.
    # No compressor readings in the window means no HVAC evidence (0 W), not a measured zero.
    hvac_excess = (_median(comp[-5:]) - _median(comp[:5])) if len(comp) >= 10 else 0.0
    feats = {
        "temp_excess_c": temps[-1] - base,
        "temp_slope_c_per_min": fc["slope"],
        "hvac_excess_w": hvac_excess,
        "energy_excess_kwh_100km": (energy[-1] - energy[0]) if len(energy) >= 2 else 0.0,
        # The store has no integrated-energy (SoC) residual, so the BMS-drift class is not
        # computed. Its score is held at 0 and it is excluded from the ranking below.
        "soc_residual_pct": 0.0,
    }
    res = rca.score_episode(feats)
    ranked = sorted((kv for kv in res["scores"].items() if kv[0] != "bms_sensor_drift"),
                    key=lambda kv: kv[1], reverse=True)[:2]
    why = []
    for name, score in ranked:
        if score <= 0:
            continue
        why.append({"factor": name.replace("_", " "), "text": f"ranker score {score:.2f} (z-units)",
                    "figures": {"score": round(score, 2)}})
    why.append({"factor": "battery temperature change", "text": f"{feats['temp_excess_c']:+.1f} °C over the window",
                "figures": {"delta_c": round(feats["temp_excess_c"], 1)}})
    return why[:2]


def _range_alerts(rows: list[dict], now: int, planned_km: float, src_name: str) -> list[Alert]:
    pts = [(r["ts"], float(r["range_km"])) for r in rows if r["range_km"] is not None]
    if not pts:
        return []
    tl = [((t - now) / 60.0, v) for t, v in pts]
    latest_ts_, latest = pts[-1]
    if latest < planned_km and now - latest_ts_ <= FRESH_S:
        fig = {"range_km": round(latest, 1), "planned_km": round(planned_km, 1)}
        return [_mk(key="range:amber", family="range", tier="amber",
                    text=(f"Estimated range is {fig['range_km']:.1f} km, below the {fig['planned_km']:.1f} km "
                          "planned distance."),
                    why=[], figures=fig, trend=None, now=now, source=src_name,
                    signals=("range_km",), method="state_threshold", n=len(pts),
                    action="Plan a charging stop before the remaining planned distance.")]
    fc = trend_forecast(tl, planned_km, 0.0, "down")
    if fc is None:
        return []
    fig = {"range_km": round(latest, 1), "planned_km": round(planned_km, 1),
           "eta_min": round(fc["eta_min"], 1), "r2": round(fc["r2"], 2), "n": fc["n"],
           "slope_km_per_min": round(fc["slope"], 3)}
    return [_mk(key="range:caution", family="range", tier="caution",
                text=(f"At the current trend, estimated range falls below the {fig['planned_km']:.0f} km "
                      f"planned distance in about {fig['eta_min']:.0f} min (trend extrapolation). "
                      f"Fit: R² {fig['r2']:.2f}, n={fig['n']}."),
                why=[{"factor": "estimated range trend", "text": f"{fig['slope_km_per_min']:+.3f} km/min",
                      "figures": {"slope_km_per_min": fig["slope_km_per_min"]}}],
                figures=fig,
                trend={"points": [[round(x, 2), round(y, 2)] for x, y in tl], "threshold": planned_km,
                       "slope": fc["slope"], "intercept": fc["intercept"], "eta_min": fig["eta_min"],
                       "r2": fig["r2"], "n": fig["n"]},
                now=now, source=src_name, signals=("range_km",), method="trend_theil_sen", n=fc["n"],
                action="Plan a charging stop before the remaining planned distance.")]


def _dtc_code(detail: str) -> tuple[str, dict]:
    try:
        d = json.loads(detail)
    except (TypeError, ValueError):
        return "", {}
    if not isinstance(d, dict):
        return "", {}
    return str(d.get("value") or "").upper(), d


def _dtc_alerts(conn, src: tuple, now: int, src_name: str) -> list[Alert]:
    lo = now - int(DTC_WINDOW_MIN * 60)
    ph = ",".join("?" * len(src))
    tp = ",".join("?" * len(tools.DTC_TYPES))
    rows = conn.execute(
        f"SELECT ts, detail FROM events WHERE source_id IN ({ph}) AND type IN ({tp}) AND ts <= ? "
        f"ORDER BY ts, id", (*src, *tools.DTC_TYPES, now)).fetchall()
    earlier_codes = {_dtc_code(detail)[0] for ts, detail in rows if ts < lo}
    out: list[Alert] = []
    seen: set[str] = set()
    for ts, detail in rows:
        if ts < lo:
            continue
        code, d = _dtc_code(detail)
        if not code or code in seen or code in earlier_codes:
            continue  # not new: already on record before the window
        seen.add(code)
        sev = sgate.evaluate_safety_gate(active_dtcs=(code,)).severity
        tier = {"STOP_SAFELY": "red", "PULL_OVER_SOON": "amber"}.get(sev, "caution")
        bits = tools._status_bits(d.get("raw_ref", ""))
        fig = {"event_time": cat.fmt_ts(ts), "occurrences": 1}
        out.append(_mk(
            key=f"dtc:{code}", family="dtc", tier=tier,
            text=f"New diagnostic trouble code {code} ({tools.describe_dtc(code)}) at {cat.fmt_ts(ts)[11:]}.",
            why=[{"factor": "status", "text": ", ".join(bits) if bits else "reported",
                  "figures": {}}],
            figures=fig, trend=None, now=now, source=src_name, signals=("dtc",),
            method="dtc_events", n=1))
    return out


def _consumption_alerts(rows: list[dict], now: int, src_name: str) -> list[Alert]:
    pts = [(r["ts"], float(r["energy_kwh_100km"])) for r in rows if r["energy_kwh_100km"] is not None]
    if len(pts) < 10:
        return []
    series = [v for _, v in pts]
    cps = cp.pelt_l2(series, penalty=25.0, min_seg=5)
    n = len(series)
    for c in reversed(cps):
        if c < n - CHANGEPOINT_RECENT:
            continue
        before, after = series[:c], series[c:]
        mb, ma = sum(before) / len(before), sum(after) / len(after)
        if mb <= 0:
            continue
        pct = (ma / mb - 1.0) * 100.0
        if pct < CHANGE_MIN_PCT:
            continue
        t_cp = pts[c][0]
        sp_before = [float(r["speed_kmh"]) for r in rows[:c] if r["speed_kmh"] is not None]
        sp_after = [float(r["speed_kmh"]) for r in rows[c:] if r["speed_kmh"] is not None]
        why = []
        if sp_before and sp_after:
            why.append({"factor": "mean speed", "text": f"{sum(sp_before)/len(sp_before):.0f} → {sum(sp_after)/len(sp_after):.0f} km/h",
                        "figures": {"before_kmh": round(sum(sp_before) / len(sp_before), 0),
                                    "after_kmh": round(sum(sp_after) / len(sp_after), 0)}})
        fig = {"before": round(mb, 1), "after": round(ma, 1), "change_pct": round(pct, 1), "n": n,
           "basis_km": 100, "event_time": cat.fmt_ts(t_cp)}
        return [_mk(key="consumption:caution", family="consumption", tier="caution",
                    text=(f"Energy use rose from {fig['before']:.1f} to {fig['after']:.1f} kWh/100 km "
                          f"(+{fig['change_pct']:.1f}%) at {cat.fmt_ts(t_cp)[11:]} (changepoint)."),
                    why=why, figures=fig, trend=None, now=now, source=src_name,
                    signals=("energy_kwh_100km",), method="changepoint_pelt_l2", n=n,
                    action="Ease off speed and check the climate setting; compare the trip plan again.")]
    return []


def _mk(*, key, family, tier, text, why, figures, trend, now, source, signals, method, n,
        action: str | None = None) -> Alert:
    return Alert(key=key, family=family, tier=tier, text=text, why=why,
                 what_to_do=action or SAFE_ACTION.get(tier, SAFE_ACTION["caution"]),
                 figures=figures, trend=trend, ts=int(now), source=source,
                 verification={"method": method, "signals": list(signals), "n": n})


# ---------------------------------------------------------------- public API

def evaluate(store, now: int, *, vehicle_key: str = "synthetic", planned_km: float | None = None) -> list[Alert]:
    """Pure, deterministic candidate alerts for the window ending at ``now``.

    ``store`` is a path to the SQLite store (or an open connection). Output is sorted by key.
    The range family runs only when ``planned_km`` (remaining planned distance) is given.
    Nothing here reads the clock or keeps state.
    """
    owned = not isinstance(store, sqlite3.Connection)
    conn = _connect(store)
    try:
        src = _sources(vehicle_key)
        src_name = ",".join(src)
        now = int(now)
        t_trend = now - int(TREND_WINDOW_MIN * 60)
        rows_trend = _samples(conn, src, t_trend, now)
        rows_cons = _samples(conn, src, now - int(CONSUMPTION_WINDOW_MIN * 60), now)
        alerts: list[Alert] = []
        alerts += _battery_alerts(rows_trend, now, src_name)
        if planned_km is not None:
            alerts += _range_alerts(rows_trend, now, float(planned_km), src_name)
        alerts += _dtc_alerts(conn, src, now, src_name)
        alerts += _consumption_alerts(rows_cons, now, src_name)
    finally:
        if owned:
            conn.close()
    good = [a for a in (verify_alert(a) for a in alerts) if a.verified]
    return sorted(good, key=lambda a: a.key)


def verify_alert(a: Alert) -> Alert:
    """Run cel/verifier.verify_claim on the alert's figures. Unverified alerts are not shown."""
    result = {"figures": a.figures, "trend": a.trend or {}, "why": [w.get("figures", {}) for w in a.why]}
    rec = EvidenceRecord(
        claim_id=f"copilot:{a.key}:{a.ts}",
        vehicle_id=None,
        time_interval={"end_ts": a.ts},
        supporting_signals=tuple(a.verification.get("signals", ())),
        source_dataset=({"source": a.source, "kind": "store_samples"},),
        units=None,
        calculation_method=a.verification.get("method", "state_threshold"),
        result=result,
        assumptions=("trend extrapolation is labelled and gated by R2, n and horizon",),
        uncertainty={"sample_count": int(a.verification.get("n", 0)), "r2": a.figures.get("r2")},
        verification_status="verified",
    )
    texts = [a.text] + [w.get("text", "") for w in a.why]
    rep = verify_claim(rec, a.text, [{"v": t} for t in texts[1:]] if len(texts) > 1 else None)
    a.verified = rep.passed
    a.verification = {**a.verification, "passed": rep.passed, "violations": list(rep.violations)}
    return a


class AlertFilter:
    """Stateful anti-spam: arm/clear hysteresis, dedup, cooldown and driving-mode speech limit.

    Red-tier alerts bypass arming, the key cooldown and the speech limit.
    """

    def __init__(self) -> None:
        self._present: dict[str, int] = {}
        self._absent: dict[str, int] = {}
        self._active: set[str] = set()
        self._last_emit: dict[str, int] = {}
        self._last_spoken: int | None = None

    def active_keys(self) -> set[str]:
        return set(self._active)

    def step(self, alerts: list[Alert], now: int, driving: bool) -> list[Alert]:
        keys = {a.key for a in alerts}
        for k in list(self._present):
            if k not in keys:
                self._present[k] = 0
        for k in keys:
            self._present[k] = self._present.get(k, 0) + 1
            self._absent[k] = 0
        for k in list(self._active):
            if k not in keys:
                self._absent[k] = self._absent.get(k, 0) + 1
                if self._absent[k] >= CLEAR_N:
                    self._active.discard(k)
        out: list[Alert] = []
        for a in sorted(alerts, key=lambda x: (-TIER_RANK.get(x.tier, 0), x.key)):
            red = a.tier == "red"
            if not red and self._present.get(a.key, 0) < ARM_N:
                continue  # hysteresis: not armed yet
            if a.key in self._active:
                continue  # dedup: already shown and still present
            higher = [k for k in self._active if k.split(":")[0] == a.family
                      and TIER_RANK.get(k.split(":")[1], 0) > TIER_RANK.get(a.tier, 0)]
            if higher:
                continue  # a higher tier of this family is already shown; do not re-alert lower
            last = self._last_emit.get(a.key)
            if not red and last is not None and now - last < KEY_COOLDOWN_S:
                continue  # cooldown after a clear
            spoken = True
            if driving and not red:
                spoken = self._last_spoken is None or now - self._last_spoken >= SPOKEN_GAP_S
            if spoken:
                self._last_spoken = now
            a.spoken = spoken
            self._active.add(a.key)
            self._last_emit[a.key] = now
            out.append(a)
        return out


def live_frames(live) -> list[dict[str, Any]]:
    """Read-only copy of the live 1 Hz ring (demo/live_stream.py). The frame sequence number is the
    time axis: one tick is one second, so Theil-Sen sees exact 1 s spacing."""
    ring = getattr(live, "_ring", None)
    lock = getattr(live, "_lock", None)
    if ring is None or lock is None:
        return []
    with lock:
        frames = [dict(f) for f in ring]
    return [{"ts": int(f["seq"]), "battery_temp_c": f.get("battery_temp_c"),
             "speed_kmh": f.get("speed_kmh"), "energy_kwh_100km": f.get("energy_kwh_100km"),
             "range_km": f.get("range_km")} for f in frames]


def evaluate_live(frames: list[dict[str, Any]]) -> list[Alert]:
    """Battery-temperature alerts (state tiers and trend) from live frames, source ``live_feed``."""
    if not frames:
        return []
    now = int(frames[-1]["ts"])
    alerts = _battery_alerts(frames, now, "live_feed", live=True)
    good = [a for a in (verify_alert(a) for a in alerts) if a.verified]
    return sorted(good, key=lambda a: a.key)


log = logging.getLogger("vgpt.copilot")
ERROR_LOG_INTERVAL_S = 60.0  # at most one logged traceback per interval; every error is counted


class CopilotWatcher(threading.Thread):
    """Daemon thread: evaluates the store every PERIOD_S seconds and caches the latest result."""

    def __init__(self, db_path: str, *, vehicle_key: str = "synthetic", planned_km: float | None = None,
                 period_s: float = PERIOD_S, live=None, profile: str = "default",
                 prefs_path: str | None = None):
        super().__init__(name="vgpt-copilot", daemon=True)
        self._db = db_path
        self._live = live
        self._vkey = vehicle_key
        self._planned = planned_km
        self._period = period_s
        self._profile = profile          # driver profile for saved preferences (suggestions only)
        self._prefs_path = prefs_path    # None = preferences.default_path(); a missing file means no suggestions
        self._sfilter = SuggestionFilter()
        self.last_suggest_ms: float | None = None
        self._mode: str | None = None    # UI mode from the last /api/driver/alerts poll: parked | driving
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._filter = AlertFilter()
        self._latest: dict[str, Any] = {"alerts": [], "now": None, "driving": False}
        self.last_error: str | None = None
        self.last_error_ts: float | None = None
        self.error_count = 0
        self.last_tick_ts: float | None = None
        self._last_logged = 0.0

    def run(self) -> None:
        while not self._stop_evt.is_set():
            try:
                self.tick()
                self.last_tick_ts = time.time()
            except Exception as exc:  # keep the watcher alive; the last good result stays cached
                now = time.time()
                self.error_count += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                self.last_error_ts = now
                if now - self._last_logged >= ERROR_LOG_INTERVAL_S:
                    self._last_logged = now
                    log.exception("copilot watcher tick failed (%d errors so far)", self.error_count)
            self._stop_evt.wait(self._period)

    def health(self) -> dict[str, Any]:
        """Watcher health for /api/driver/alerts: the last error and the last successful tick."""
        return {"last_error": self.last_error, "last_error_ts": self.last_error_ts,
                "error_count": self.error_count, "last_tick_ts": self.last_tick_ts}

    def tick(self) -> None:
        cands: list[Alert] = []
        store_now = latest_ts(self._db, self._vkey)
        driving = False
        if store_now is not None:
            cands += evaluate(self._db, store_now, vehicle_key=self._vkey, planned_km=self._planned)
            conn = _connect(self._db)
            try:
                recent = _samples(conn, _sources(self._vkey), store_now - 60, store_now)
            finally:
                conn.close()
            driving = bool(recent and (recent[-1]["speed_kmh"] or 0) > 0.5)
        frames = live_frames(self._live) if self._live is not None else []
        if frames:
            cands += evaluate_live(frames)
            driving = (frames[-1].get("speed_kmh") or 0) > 0.5
        if not cands and store_now is None and not frames:
            return
        # Suggestions: separate list, computed outside the alert lock; never touches the alert filter.
        sugg_dicts: list[dict[str, Any]] = []
        if store_now is not None:
            t_s = time.perf_counter()
            mode = self._mode
            # Suggestion gate: the UI's Parked view when a mode was sent, else the store speed.
            sugg_driving = (mode != "parked") if mode is not None else driving
            sugg_dicts = self._suggest(store_now, sugg_driving)
            self.last_suggest_ms = (time.perf_counter() - t_s) * 1000.0
        # The filter runs on the wall clock so cooldowns and the speech gap are real seconds.
        clock = int(time.time())
        with self._lock:
            # Alert speech limit stays strict: driving if the speed says so OR the UI is in Driving mode.
            alert_driving = driving or self._mode == "driving"
            emitted = {a.key: a for a in self._filter.step(cands, clock, alert_driving)}
            shown = [a for a in cands if a.key in self._filter.active_keys()]
            for a in shown:
                a.spoken = bool(a.key in emitted and emitted[a.key].spoken)
            self._latest = {"alerts": [a.to_dict() for a in shown], "now": store_now,
                            "live_seq": frames[-1]["ts"] if frames else None, "driving": driving,
                            "candidates": [a.key for a in cands]}
            self._latest["suggestions"] = sugg_dicts

    def note_mode(self, mode: str | None) -> None:
        """Record the UI mode the driver chose (Parked or Driving view). Anything else clears it.
        Suggestions are display-only: they show only when mode == 'parked'. Alert speech stays strict."""
        with self._lock:
            self._mode = mode if mode in ("parked", "driving") else None

    def _suggest(self, store_now: int, driving: bool) -> list[dict[str, Any]]:
        from . import preferences as prefs_mod
        prefs = prefs_mod.get(self._profile, path=self._prefs_path)
        if not prefs:
            return []
        cands = suggestions_for(self._db, store_now, prefs=prefs, vehicle_key=self._vkey, driving=driving)
        shown = self._sfilter.step(cands, int(time.time()), driving=driving,
                                   quiet=prefs.get("alert_verbosity") == "quiet")
        return [a.to_dict() for a in shown]

    def latest(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._latest)

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_evt.set()
        if self.is_alive():
            self.join(timeout)


ACTIVE_DTC_LOOKBACK_DAYS = 28


def active_dtcs(store, vehicle_key: str = "synthetic", now: int | None = None) -> list[str]:
    """Codes whose latest DTC event in the lookback is still active (confirmed, testFailed or pending).

    Read from the store's DTC events, not from a constant.
    """
    owned = not isinstance(store, sqlite3.Connection)
    conn = _connect(store)
    try:
        src = _sources(vehicle_key)
        if now is None:
            now = latest_ts(conn, vehicle_key)
        if now is None:
            return []
        lo = int(now) - ACTIVE_DTC_LOOKBACK_DAYS * 86400
        ph = ",".join("?" * len(src))
        tp = ",".join("?" * len(tools.DTC_TYPES))
        rows = conn.execute(
            f"SELECT ts, detail FROM events WHERE source_id IN ({ph}) AND type IN ({tp}) AND ts >= ? AND ts <= ? "
            f"ORDER BY ts, id", (*src, *tools.DTC_TYPES, lo, int(now))).fetchall()
    finally:
        if owned:
            conn.close()
    latest: dict[str, dict] = {}
    for _ts, detail in rows:
        code, d = _dtc_code(detail)
        if code:
            latest[code] = d
    out = []
    for code, d in sorted(latest.items()):
        bits = tools._status_bits(d.get("raw_ref", ""))
        if any(b in ("confirmedDTC", "testFailed", "pendingDTC") for b in bits):
            out.append(code)
    return out


# ---------------------------------------------------------------- proactive suggestions (driver preferences)
# Suggestions are a separate list from alerts: evaluate() and AlertFilter are unchanged. Each suggestion
# carries its own figures and source, passes cel/verifier.verify_claim before it is returned, is shown
# only when parked (never while driving), is rate limited to one per family per SUGGESTION_RATE_S, and is
# suppressed in quiet mode unless its tier is "caution" (a critical reserve state). No LLM is involved.
# Families: reserve_watch (trip_advisor range above the saved reserve), daily_distance (energy for the
# saved usual day against the logged state of charge) and eco_tip (logged speed band consumption from the
# store, only when eco_preference is on and both bands have enough samples).
SUGGESTION_RATE_S = 30 * 60      # re-show a family at most once per this, counted from its first show
SUGGESTION_DISPLAY_S = 10 * 60   # a shown family stays on the card for at most this (while parked)
SUGGESTION_SOURCE = "logged trips and your saved preferences (on this device)"
ECO_LOW_KMH = (40.0, 80.0)
ECO_FAST_KMH = 100.0
ECO_MIN_SAMPLES = 30
ECO_MIN_GAP_KWH = 1.0


def _int_or_float(x: float) -> int | float:
    r = round(float(x), 1)
    return int(r) if r == int(r) else r


def _reserve_suggestion(db_path: str, vid: str, reserve: float, src_name: str, now: int) -> list[Alert]:
    from . import trip_advisor as ta
    res = ta.advise_from_db(db_path, vid, 0.0, reserve_pct=float(reserve))
    if res.get("status") != "ok":
        return []
    usable = float(res["usable_range_km"])
    res_i = _int_or_float(reserve)
    if usable <= 0:
        text = (f"At your logged consumption you are at or below your {res_i}% reserve now, "
                "so no range is left above it.")
        tier, n_km = "caution", 0
    else:
        n_km = int(round(usable))
        text = f"At your logged consumption you have about {n_km} km before your {res_i}% reserve."
        tier = "info"
    fig = {"reserve_pct": res_i, "soc_pct": _int_or_float(res["soc_pct"]), "usable_range_km": n_km,
           "consumption_kwh_100km": round(float(res["logged_consumption_kwh_100km"]), 2)}
    return [_mk(key="suggest:reserve_watch", family="reserve_watch", tier=tier, text=text, why=[],
                figures=fig, trend=None, now=now, source=src_name, signals=("soc_pct", "energy_kwh_100km"),
                method="suggestion_logged_consumption", n=int(res["consumption_samples"]),
                action="Plan a charging stop before the reserve if the trip is longer.")]


def _daily_suggestion(db_path: str, vid: str, daily_km: float, reserve: float | None, src_name: str,
                      now: int) -> list[Alert]:
    from . import trip_advisor as ta
    res = ta.advise_from_db(db_path, vid, float(daily_km), reserve_pct=float(reserve or 15.0))
    if res.get("status") != "ok":
        return []
    pack = float(res["pack_kwh"])
    need_pct = int(round(float(res["needed_kwh"]) / pack * 100.0))
    soc_i = int(round(float(res["soc_pct"])))
    d_i = _int_or_float(daily_km)
    text = f"Your usual {d_i} km day needs about {need_pct}% charge at your logged consumption; you have {soc_i}%."
    fig = {"typical_daily_km": d_i, "needed_pct": need_pct, "soc_pct": soc_i,
           "consumption_kwh_100km": round(float(res["logged_consumption_kwh_100km"]), 2), "pack_kwh": _int_or_float(pack)}
    return [_mk(key="suggest:daily_distance", family="daily_distance", tier="info", text=text, why=[],
                figures=fig, trend=None, now=now, source=src_name, signals=("soc_pct", "energy_kwh_100km"),
                method="suggestion_logged_consumption", n=int(res["consumption_samples"]),
                action="Charge to your reserve before the day if the planned trips need it.")]


def _eco_suggestion(db_path: str, vkey: str, src_name: str, now: int) -> list[Alert]:
    conn = _connect(db_path)
    try:
        src = _sources(vkey)
        ph = ",".join("?" * len(src))
        lo_b, hi_b = ECO_LOW_KMH
        low_avg, n_low = conn.execute(
            f"SELECT AVG(energy_kwh_100km), COUNT(*) FROM samples WHERE source_id IN ({ph}) "
            "AND energy_kwh_100km > 0 AND speed_kmh BETWEEN ? AND ?", (*src, lo_b, hi_b)).fetchone()
        fast_avg, n_fast = conn.execute(
            f"SELECT AVG(energy_kwh_100km), COUNT(*) FROM samples WHERE source_id IN ({ph}) "
            "AND energy_kwh_100km > 0 AND speed_kmh > ?", (*src, ECO_FAST_KMH)).fetchone()
    finally:
        conn.close()
    if not n_low or not n_fast or n_low < ECO_MIN_SAMPLES or n_fast < ECO_MIN_SAMPLES:
        return []
    gap = float(fast_avg) - float(low_avg)
    if gap < ECO_MIN_GAP_KWH:
        return []
    lo_i, hi_i, fast_i = int(lo_b), int(hi_b), int(ECO_FAST_KMH)
    text = (f"At your logged consumption, {lo_i} to {hi_i} km/h averages {low_avg:.1f} kWh/100 km, "
            f"against {fast_avg:.1f} above {fast_i} km/h.")
    fig = {"low_band_kmh": [lo_i, hi_i], "fast_kmh": fast_i, "consumption_low_band": round(float(low_avg), 1),
           "consumption_fast": round(float(fast_avg), 1), "n_low_band": int(n_low), "n_fast": int(n_fast),
           "gap_kwh_100km": round(gap, 1)}
    return [_mk(key="suggest:eco_tip", family="eco_tip", tier="info", text=text, why=[], figures=fig,
                trend=None, now=now, source=src_name, signals=("energy_kwh_100km", "speed_kmh"),
                method="suggestion_speed_band", n=int(n_low + n_fast),
                action="Holding the lower speed band uses less energy per 100 km on your logged trips.")]


def suggestions_for(db_path: str, now: int, *, prefs: dict[str, Any], vehicle_key: str = "synthetic",
                    driving: bool = False) -> list[Alert]:
    """Verified suggestions for the saved preferences at store time ``now``. Empty while driving."""
    if driving or not prefs or not isinstance(db_path, str):
        return []
    v = cat.VEHICLES.get(vehicle_key)
    if v is None:
        return []
    vid = v["vehicle_id"]
    src_name = ",".join(_sources(vehicle_key))
    cands: list[Alert] = []
    reserve = prefs.get("reserve_pct")
    if reserve is not None:
        cands += _reserve_suggestion(db_path, vid, float(reserve), src_name, now)
    if prefs.get("typical_daily_km") is not None:
        cands += _daily_suggestion(db_path, vid, float(prefs["typical_daily_km"]),
                                   reserve, src_name, now)
    if prefs.get("eco_preference"):
        cands += _eco_suggestion(db_path, vehicle_key, src_name, now)
    out = [a for a in (verify_alert(a) for a in cands) if a.verified]
    return sorted(out, key=lambda a: a.key)


class SuggestionFilter:
    """Sticky display gating for suggestions. step() returns the full list currently on the card.

    A family, once shown, stays on every tick (numbers refreshed from its current candidate) while the
    candidate exists, the view is parked, and it has been shown for less than SUGGESTION_DISPLAY_S.
    It is dropped immediately on driving, when its candidate disappears, or when its display time ends.
    SUGGESTION_RATE_S, counted from the first show, only blocks RE-showing a family after it was dropped.
    Quiet mode keeps only "caution" suggestions (a critical reserve state).
    """

    def __init__(self) -> None:
        self._first: dict[str, int] = {}                  # family -> first show time (rate-limit clock)
        self._shown: dict[str, tuple[Alert, int]] = {}    # family -> (current alert, shown since)

    def visible_families(self) -> set[str]:
        return set(self._shown)

    def step(self, cands: list[Alert], now: int, *, driving: bool, quiet: bool = False) -> list[Alert]:
        if driving:
            self._shown.clear()
            return []
        eligible: dict[str, Alert] = {}
        for a in sorted(cands, key=lambda x: x.key):
            if quiet and a.tier != "caution":
                continue
            eligible.setdefault(a.family, a)
        for fam in list(self._shown):
            _, since = self._shown[fam]
            if fam not in eligible or now - since >= SUGGESTION_DISPLAY_S:
                del self._shown[fam]
            else:
                self._shown[fam] = (eligible[fam], since)  # keep showing, numbers refreshed
        for fam, a in eligible.items():
            if fam in self._shown:
                continue
            first = self._first.get(fam)
            if first is not None and now - first < SUGGESTION_RATE_S:
                continue
            self._first[fam] = now
            self._shown[fam] = (a, now)
        return [alert for _, (alert, _) in sorted(self._shown.items())]


_ONCE_FILTER = SuggestionFilter()  # shared by the server path that runs without the watcher


def suggest_once(db_path: str, vehicle_key: str, now: int, *, profile: str = "default",
                 prefs_path: str | None = None, mode: str | None = None) -> list[dict[str, Any]]:
    """One-shot suggestions for the server path without the watcher. Shown only when mode == 'parked'
    (display gate, the UI Parked view); with no mode the old rule applies (not driving)."""
    from . import preferences as prefs_mod
    prefs = prefs_mod.get(profile, path=prefs_path)
    driving = (mode != "parked") if mode in ("parked", "driving") else False
    cands = suggestions_for(db_path, now, prefs=prefs, vehicle_key=vehicle_key, driving=driving)
    shown = _ONCE_FILTER.step(cands, int(time.time()), driving=driving,
                              quiet=prefs.get("alert_verbosity") == "quiet")
    return [a.to_dict() for a in shown]
