"""Precomputed physics totals for explain_change: a per-sample prefix-sum table written at replay time.

explain_change used to scan every driving sample of both periods on each question (about 0.6 s on
a laptop and about 1.6 s on the Pi for the brief5 store). The per-sample terms of
demo/analytics.energy_components_for_period do not depend on the window, except at the window's
two ends (the spacing rule borrows a neighbour inside the window). So the terms are computed once
for the whole store, and a period's totals are two prefix-sum lookups per component plus the
window's last sample, which uses the backward spacing exactly as the window-local rule does.

    build(conn, source_id)               at replay time (demo/brief5/replay.py, run_brief5.sh)
    period_energy(conn, source_id, lo, hi)   same dict as energy_components_for_period, or None
    highway_share(conn, source_id, lo, hi)   same number as analytics.hw_share, or None
    ready(conn, source_id)               True when build() has run for the source

The tools fall back to the sample scan whenever the cache is absent or the window is not whole
days (the measured-SOC term is per day). tests/test_brief5_physics_cache.py checks equality with
the scan on the brief5 store and on the synthetic fleet.
"""
from __future__ import annotations

import sqlite3

from demo import analytics as A

DAY_S = 86400
NAMES = ("speed_kmh", "accel_ms2", "hvac_kw", "ambient_c", "pack_temp_c", "tyre_kpa", "pump_on", "soc_pct")
COMPS = ("motion", "inertia", "cold_battery", "auxiliary", "hvac")

SCHEMA = """
CREATE TABLE IF NOT EXISTS physics_cum (
    source_id TEXT NOT NULL,
    ord INTEGER NOT NULL,
    ts REAL NOT NULL,
    cum_motion REAL, cum_inertia REAL, cum_cold_battery REAL, cum_auxiliary REAL, cum_hvac REAL,
    cum_dist REAL, cum_speed REAL, cum_hw_speed REAL,
    u_motion REAL, u_inertia REAL, u_cold_battery REAL, u_auxiliary REAL, u_hvac REAL, u_dist REAL,
    dtb REAL,
    PRIMARY KEY (source_id, ord)
);
CREATE INDEX IF NOT EXISTS physics_cum_ts ON physics_cum (source_id, ts);
CREATE TABLE IF NOT EXISTS physics_soc_day (
    source_id TEXT NOT NULL,
    day INTEGER NOT NULL,
    soc_first REAL NOT NULL,
    soc_last REAL NOT NULL,
    PRIMARY KEY (source_id, day)
);
CREATE TABLE IF NOT EXISTS physics_cache_meta (
    source_id TEXT PRIMARY KEY,
    samples INTEGER NOT NULL
);
"""


def _gap_back(sp_t: list, k: int) -> float:
    """Spacing used for sample k when it is the last sample of a window (backward neighbour)."""
    if k > 0:
        gap = sp_t[k] - sp_t[k - 1]
        if gap <= 0 or gap > A.MAX_GAP_S:
            return 0.0
        return min(gap, A.MAX_DT_S)
    return A.MAX_DT_S


def _gap_fwd(sp_t: list, k: int) -> float:
    """Spacing used for sample k when a later sample of the window follows it."""
    if k + 1 < len(sp_t):
        gap = sp_t[k + 1] - sp_t[k]
        if gap <= 0 or gap > A.MAX_GAP_S:
            return 0.0
        return min(gap, A.MAX_DT_S)
    return A.MAX_DT_S


def _series(conn: sqlite3.Connection, source_id: str) -> dict:
    out: dict = {}
    for name in NAMES:
        rows = conn.execute("SELECT ts, value FROM physics_signals WHERE source_id = ? AND name = ? ORDER BY ts",
                            (source_id, name)).fetchall()
        out[name] = ([float(r[0]) for r in rows], [float(r[1]) for r in rows])
    return out


def build(conn: sqlite3.Connection, source_id: str) -> int:
    """Write the cache rows for one source (replaces earlier rows). Returns the sample count."""
    conn.executescript(SCHEMA)
    series = _series(conn, source_id)
    for name in ("speed_kmh", "accel_ms2", "hvac_kw", "ambient_c", "pack_temp_c", "tyre_kpa", "pump_on"):
        if not series[name][0]:
            series[name] = ([], [])
    sp_t, sp_v = series["speed_kmh"]
    spec = A.VEHICLE_SPEC
    hw_kmh = A.HIGHWAY_KMH_PHYS
    cum = [0.0] * 7   # motion, inertia, cold, aux, hvac, dist, speed
    cum_hw = 0.0
    rows = []
    for k, t in enumerate(sp_t):
        v_kmh = sp_v[k]
        p_w = A.sample_power(series, t, v_kmh, spec)
        u = [p_w[c] / 3.6e6 for c in COMPS] + [v_kmh / 3600.0]
        dtf = _gap_fwd(sp_t, k)
        for j in range(6):
            cum[j] += u[j] * dtf
        cum[6] += v_kmh
        cum_hw += v_kmh if v_kmh >= hw_kmh else 0.0
        rows.append((source_id, k, float(t), cum[0], cum[1], cum[2], cum[3], cum[4], cum[5], cum[6], cum_hw,
                     u[0], u[1], u[2], u[3], u[4], u[5], _gap_back(sp_t, k)))
    conn.execute("DELETE FROM physics_cum WHERE source_id = ?", (source_id,))
    conn.executemany("INSERT INTO physics_cum VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    # measured SOC per day: first and last SOC sample of the day (the day starts at the overnight charge)
    soc_t, soc_v = series["soc_pct"]
    days: dict = {}
    for t, s_ in zip(soc_t, soc_v):
        d = int(t // DAY_S)
        if d not in days:
            days[d] = [s_, s_]
        days[d][1] = s_
    conn.execute("DELETE FROM physics_soc_day WHERE source_id = ?", (source_id,))
    conn.executemany("INSERT INTO physics_soc_day VALUES (?,?,?,?)",
                     [(source_id, d, v[0], v[1]) for d, v in sorted(days.items())])
    conn.execute("INSERT OR REPLACE INTO physics_cache_meta VALUES (?,?)", (source_id, len(rows)))
    conn.commit()
    return len(rows)


def ready(conn: sqlite3.Connection, source_id: str) -> bool:
    try:
        row = conn.execute("SELECT samples FROM physics_cache_meta WHERE source_id = ?", (source_id,)).fetchone()
    except sqlite3.OperationalError:
        return False
    return row is not None and row[0] > 0


def _window(conn: sqlite3.Connection, source_id: str, lo: int, hi: int):
    """(first_ord, last_ord) of the driving samples in [lo, hi), or None when there are none."""
    first = conn.execute("SELECT ord FROM physics_cum WHERE source_id = ? AND ts >= ? AND ts < ? "
                         "ORDER BY ts LIMIT 1", (source_id, lo, hi)).fetchone()
    if first is None:
        return None
    last = conn.execute("SELECT ord FROM physics_cum WHERE source_id = ? AND ts >= ? AND ts < ? "
                        "ORDER BY ts DESC LIMIT 1", (source_id, lo, hi)).fetchone()
    return first[0], last[0]


def _at(conn: sqlite3.Connection, source_id: str, ords: list) -> dict:
    marks = ",".join("?" * len(ords))
    rows = conn.execute(
        "SELECT ord, cum_motion, cum_inertia, cum_cold_battery, cum_auxiliary, cum_hvac, cum_dist, cum_speed, "
        "cum_hw_speed, u_motion, u_inertia, u_cold_battery, u_auxiliary, u_hvac, u_dist, dtb "
        f"FROM physics_cum WHERE source_id = ? AND ord IN ({marks})", (source_id, *ords)).fetchall()
    return {r[0]: r[1:] for r in rows}


def _window_sums(conn: sqlite3.Connection, source_id: str, lo: int, hi: int):
    """Sums over the driving samples in [lo, hi): energy by component and distance (kWh and km, with
    the window-local spacing rule), speed sum and highway speed sum (km/h). None when the window has
    no driving samples."""
    w = _window(conn, source_id, lo, hi)
    if w is None:
        return None
    first, last = w
    need = sorted({o for o in (first - 1, last - 1, last) if o >= 0})
    got = _at(conn, source_id, need)
    last_row = got[last]

    def cum(o: int, j: int) -> float:
        return got[o][j] if o >= 0 else 0.0

    if first == last:
        # one sample: the window-local rule uses the nominal spacing
        sums = [last_row[8 + j] * A.MAX_DT_S for j in range(6)]
    else:
        # samples first..last-1 take their forward spacing; the last sample takes the backward one
        sums = [(cum(last - 1, j) - cum(first - 1, j)) + last_row[8 + j] * last_row[14] for j in range(6)]
    return {"sums": sums, "speed": cum(last, 6) - cum(first - 1, 6), "hw": cum(last, 7) - cum(first - 1, 7),
            "count": last - first + 1}


def period_energy(conn: sqlite3.Connection, source_id: str, lo: int, hi: int):
    """energy_components_for_period for [lo, hi), from the cache. None when the window is not whole days
    (the caller then uses the sample scan). Raises ValueError when the window has no driving samples."""
    if lo % DAY_S or hi % DAY_S:
        return None
    res = _window_sums(conn, source_id, lo, hi)
    if res is None:
        raise ValueError("no driving samples in the period")
    sums = res["sums"]
    comps = {"motion": sums[0], "inertia": sums[1], "cold_battery": sums[2],
             "auxiliary": sums[3], "hvac": sums[4]}
    dist_km = sums[5]
    capacity = A.VEHICLE_SPEC["capacity_kwh"]
    soc = conn.execute("SELECT soc_first, soc_last FROM physics_soc_day WHERE source_id = ? AND day >= ? AND day < ? "
                       "ORDER BY day", (source_id, lo // DAY_S, hi // DAY_S)).fetchall()
    measured = sum(capacity * (f - l) / 100.0 for f, l in soc)
    modelled = sum(comps.values())
    return {"components_kwh": {k: round(v, 4) for k, v in comps.items()}, "modelled_kwh": round(modelled, 4),
            "measured_kwh": round(measured, 4), "distance_km": round(dist_km, 3),
            "closure_pct": round(100.0 * modelled / measured, 2) if measured > 1e-9 else None,
            "per100_kwh": {k: (100.0 * v / dist_km if dist_km > 0 else 0.0) for k, v in comps.items()}
            | {"measured": 100.0 * measured / dist_km if dist_km > 0 else 0.0}}


def highway_share(conn: sqlite3.Connection, source_id: str, lo: int, hi: int) -> float:
    """analytics.hw_share for [lo, hi), from the cache (0.0 when there is no speed in the window)."""
    res = _window_sums(conn, source_id, lo, hi)
    if res is None or res["speed"] <= 0:
        return 0.0
    return round(100.0 * res["hw"] / res["speed"], 1)
