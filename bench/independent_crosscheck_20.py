#!/usr/bin/env python3
"""Independent 20-item plain-Python/raw-SQLite cross-check (Win Plan Rank 6).

Computes all 20 ground-truth answers DIRECTLY from raw SQLite tables (`samples`, `events`,
`trips`, `detected_anomalies`) with ZERO imports of `demo/tools.py` or `demo/analytics.py`
in the oracle computation. Then queries `demo.pipeline.Pipeline` (rules or live model) and
checks every answer against the independent oracle with fixed tolerances + Wilson 95% CI.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sqlite3
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SOURCE_ID = "synthetic-v1"


def _day_bounds_utc(day_iso: str) -> tuple[int, int]:
    d = dt.date.fromisoformat(day_iso)
    t0 = int(dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc).timestamp())
    return t0, t0 + 86400


def _wilson95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def _raw_daily_means(conn: sqlite3.Connection, col: str, start_day: str, end_day: str) -> list[tuple[str, float]]:
    d = dt.date.fromisoformat(start_day)
    end = dt.date.fromisoformat(end_day)
    out: list[tuple[str, float]] = []
    while d <= end:
        t0, t1 = _day_bounds_utc(d.isoformat())
        row = conn.execute(
            f"SELECT AVG({col}), COUNT({col}) FROM samples "
            f"WHERE source_id = ? AND ts >= ? AND ts < ? AND {col} IS NOT NULL",
            (SOURCE_ID, t0, t1),
        ).fetchone()
        if row and row[1] > 0 and row[0] is not None:
            out.append((d.isoformat(), float(row[0])))
        d += dt.timedelta(days=1)
    return out


def _raw_compare_modes(conn: sqlite3.Connection, col: str, start_day: str, end_day: str) -> dict[str, float]:
    t0, _ = _day_bounds_utc(start_day)
    _, t1 = _day_bounds_utc(end_day)
    rows = conn.execute(
        f"SELECT mode, AVG({col}) FROM samples "
        f"WHERE source_id = ? AND ts >= ? AND ts < ? AND mode IN ('city', 'highway') AND {col} IS NOT NULL "
        f"GROUP BY mode",
        (SOURCE_ID, t0, t1),
    ).fetchall()
    return {str(m): float(v) for m, v in rows if v is not None}


def _raw_largest_drop(conn: sqlite3.Connection, col: str, start_day: str, end_day: str) -> dict[str, Any]:
    series = _raw_daily_means(conn, col, start_day, end_day)
    best_day, best_drop = None, -1e18
    for (prev_day, prev_v), (cur_day, cur_v) in zip(series, series[1:]):
        drop = prev_v - cur_v
        if drop > best_drop:
            best_drop = drop
            best_day = cur_day
    return {"day": best_day, "drop": best_drop}


def _raw_events(conn: sqlite3.Connection, ev_type: str, start_day: str, end_day: str) -> int:
    t0, _ = _day_bounds_utc(start_day)
    _, t1 = _day_bounds_utc(end_day)
    return int(conn.execute(
        "SELECT COUNT(*) FROM events WHERE source_id = ? AND type = ? AND ts >= ? AND ts < ?",
        (SOURCE_ID, ev_type, t0, t1),
    ).fetchone()[0])


def _raw_signal_before_event(
    conn: sqlite3.Connection, ev_type: str, col: str, day: str, minutes_before: int
) -> dict[str, Any]:
    t0, t1 = _day_bounds_utc(day)
    ev = conn.execute(
        "SELECT MIN(ts) FROM events WHERE source_id = ? AND type = ? AND ts >= ? AND ts < ?",
        (SOURCE_ID, ev_type, t0, t1),
    ).fetchone()
    if not ev or ev[0] is None:
        return {"found": False}
    ev_ts = int(ev[0])
    row = conn.execute(
        f"SELECT AVG({col}), COUNT({col}) FROM samples "
        f"WHERE source_id = ? AND ts >= ? AND ts < ? AND {col} IS NOT NULL",
        (SOURCE_ID, ev_ts - minutes_before * 60, ev_ts),
    ).fetchone()
    return {"found": True, "ev_ts": ev_ts, "mean": float(row[0]) if row and row[0] is not None else None}


def build_independent_items(db_path: str) -> list[dict[str, Any]]:
    """Build 20 ground-truth items computed solely from raw SQLite tables."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        items: list[dict[str, Any]] = []

        # 1-6: signal_daily_mean (6 distinct signals)
        daily_specs = [
            ("ic01", "speed_kmh", "2026-10-03", "2026-10-05", "What was the daily average speed between 2026-10-03 and 2026-10-05?"),
            ("ic02", "soc_pct", "2026-10-02", "2026-10-06", "What was the daily average state of charge between 2026-10-02 and 2026-10-06?"),
            ("ic03", "battery_temp_c", "2026-10-04", "2026-10-08", "What was the daily average battery temperature between 2026-10-04 and 2026-10-08?"),
            ("ic04", "energy_kwh_100km", "2026-10-01", "2026-10-04", "What was the daily average energy consumption between 2026-10-01 and 2026-10-04?"),
            ("ic05", "range_km", "2026-10-05", "2026-10-09", "What was the daily average estimated range between 2026-10-05 and 2026-10-09?"),
            ("ic06", "compressor_power_w", "2026-10-06", "2026-10-08", "What was the daily average compressor power between 2026-10-06 and 2026-10-08?"),
        ]
        for qid, col, s, e, q in daily_specs:
            items.append({
                "id": qid, "kind": "daily_mean", "question": q,
                "expected": {"series": _raw_daily_means(conn, col, s, e)},
            })

        # 7-10: compare_modes (city vs highway)
        mode_specs = [
            ("ic07", "speed_kmh", "2026-10-01", "2026-10-10", "Compare speed between city and highway driving from 2026-10-01 to 2026-10-10."),
            ("ic08", "soc_pct", "2026-10-03", "2026-10-12", "Compare state of charge between city and highway driving from 2026-10-03 to 2026-10-12."),
            ("ic09", "battery_temp_c", "2026-10-05", "2026-10-14", "Compare battery temperature between city and highway driving from 2026-10-05 to 2026-10-14."),
            ("ic10", "energy_kwh_100km", "2026-10-01", "2026-10-15", "Compare energy consumption between city and highway driving from 2026-10-01 to 2026-10-15."),
        ]
        for qid, col, s, e, q in mode_specs:
            items.append({
                "id": qid, "kind": "compare_modes", "question": q,
                "expected": _raw_compare_modes(conn, col, s, e),
            })

        # 11-13: largest_daily_drop
        drop_specs = [
            ("ic11", "range_km", "2026-10-01", "2026-10-15", "Which day between 2026-10-01 and 2026-10-15 had the largest drop in estimated range?"),
            ("ic12", "soc_pct", "2026-10-01", "2026-10-15", "Which day between 2026-10-01 and 2026-10-15 had the largest drop in state of charge?"),
            ("ic13", "speed_kmh", "2026-10-01", "2026-10-15", "Which day between 2026-10-01 and 2026-10-15 had the largest drop in speed?"),
        ]
        for qid, col, s, e, q in drop_specs:
            items.append({
                "id": qid, "kind": "largest_drop", "question": q,
                "expected": _raw_largest_drop(conn, col, s, e),
            })

        # 14-16: find_events
        ev_specs = [
            ("ic14", "ADAS_DISENGAGE", "2026-10-01", "2026-10-21", "Find all ADAS disengagement events between 2026-10-01 and 2026-10-21."),
            ("ic15", "BATTERY_OVERHEAT_WARN", "2026-10-01", "2026-10-21", "Find all battery overheating warnings between 2026-10-01 and 2026-10-21."),
            ("ic16", "ADAS_DISENGAGE", "2026-10-01", "2026-10-10", "Find all ADAS disengagement events between 2026-10-01 and 2026-10-10."),
        ]
        for qid, ev_t, s, e, q in ev_specs:
            items.append({
                "id": qid, "kind": "find_events", "question": q,
                "expected": {"count": _raw_events(conn, ev_t, s, e)},
            })

        # 17-18: signal_before_event (pick first days in store that actually have each event)
        oh_row = conn.execute(
            "SELECT MIN(ts) FROM events WHERE source_id = ? AND type = 'BATTERY_OVERHEAT_WARN'",
            (SOURCE_ID,),
        ).fetchone()
        oh_day = dt.datetime.fromtimestamp(int(oh_row[0]), tz=dt.timezone.utc).date().isoformat() if oh_row and oh_row[0] else "2026-10-19"
        items.append({
            "id": "ic17", "kind": "before_event",
            "question": f"What was the average state of charge 15 minutes before the first battery overheating warning on {oh_day}?",
            "expected": _raw_signal_before_event(conn, "BATTERY_OVERHEAT_WARN", "soc_pct", oh_day, 15),
        })
        adas_row = conn.execute(
            "SELECT MIN(ts) FROM events WHERE source_id = ? AND type = 'ADAS_DISENGAGE'",
            (SOURCE_ID,),
        ).fetchone()
        adas_day = dt.datetime.fromtimestamp(int(adas_row[0]), tz=dt.timezone.utc).date().isoformat() if adas_row and adas_row[0] else "2026-10-05"
        items.append({
            "id": "ic18", "kind": "before_event",
            "question": f"What was the average speed 15 minutes before the first ADAS driver takeover on {adas_day}?",
            "expected": _raw_signal_before_event(conn, "ADAS_DISENGAGE", "speed_kmh", adas_day, 15),
        })

        # 19-20: trip_summary & list_anomalies (direct raw table counts)
        t0, _ = _day_bounds_utc("2026-10-01")
        _, t1 = _day_bounds_utc("2026-10-21")
        trip_cnt = int(conn.execute(
            "SELECT COUNT(*) FROM trips WHERE source_id = ? AND start_ts >= ? AND start_ts < ?",
            (SOURCE_ID, t0, t1),
        ).fetchone()[0])
        items.append({
            "id": "ic19", "kind": "trip_summary",
            "question": "Show trip summary from 2026-10-01 to 2026-10-21.",
            "expected": {"trip_count": trip_cnt},
        })
        anom_cnt = int(conn.execute(
            "SELECT COUNT(*) FROM detected_anomalies WHERE source_id = ? AND start_ts >= ? AND start_ts < ?",
            (SOURCE_ID, t0, t1),
        ).fetchone()[0])
        items.append({
            "id": "ic20", "kind": "list_anomalies",
            "question": "List all detected anomalies between 2026-10-01 and 2026-10-21.",
            "expected": {"anomaly_count": anom_cnt},
        })
        return items
    finally:
        conn.close()


def _close(a: float | None, b: float | None, tol: float = 0.05) -> bool:
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) <= max(tol, 0.005 * abs(float(b)))


def evaluate(db_path: str, *, mode: str = "rules", llm_url: str | None = None) -> dict[str, Any]:
    from demo.llm import LlamaClient
    from demo.pipeline import Pipeline

    items = build_independent_items(db_path)
    llm = LlamaClient(llm_url) if llm_url else None
    pipe = Pipeline(db_path, llm=llm, mode=mode)

    results = []
    passed = 0
    for it in items:
        resp = pipe.ask(it["question"], "synthetic")
        env = resp.get("envelope") or {}
        val = env.get("value")
        exp = it["expected"]
        kind = it["kind"]
        ok = False
        detail = ""

        if kind == "daily_mean":
            exp_s = exp["series"]
            if not exp_s:
                ok = resp.get("status") in ("signal_unavailable", "no_data_in_window")
                detail = f"expected abstention (0 raw rows), got status={resp.get('status')}"
            else:
                if isinstance(val, list) and len(val) == len(exp_s):
                    ok = all(
                        row[0] == ed and _close(row[1], ev, tol=0.1)
                        for row, (ed, ev) in zip(val, exp_s)
                    )
                detail = f"got {len(val) if isinstance(val, list) else type(val).__name__} days vs {len(exp_s)}"
        elif kind == "compare_modes":
            if isinstance(val, dict):
                ok = _close(val.get("city"), exp.get("city"), tol=0.1) and _close(val.get("highway"), exp.get("highway"), tol=0.1)
            detail = f"got {val} vs {exp}"
        elif kind == "largest_drop":
            if isinstance(val, dict):
                ok = (val.get("day") == exp["day"]) and _close(val.get("drop"), exp["drop"], tol=0.15)
            detail = f"got {val} vs {exp}"
        elif kind == "find_events":
            got_n = len(val) if isinstance(val, list) else -1
            ok = got_n == exp["count"]
            detail = f"got {got_n} events vs {exp['count']}"
        elif kind == "before_event":
            if not exp.get("found"):
                ok = env.get("status") != "ok"
            elif isinstance(val, dict):
                ok = _close(val.get("mean"), exp.get("mean"), tol=0.1)
            detail = f"got {val} vs {exp}"
        elif kind == "trip_summary":
            if isinstance(val, dict):
                got_n = sum(
                    int(val[k].get("count", 0))
                    for k in ("highway_like", "urban_like", "unknown")
                    if isinstance(val.get(k), dict)
                )
            else:
                got_n = -1
            ok = got_n == exp["trip_count"]
            detail = f"got {got_n} trips vs {exp['trip_count']}"
        elif kind == "list_anomalies":
            if isinstance(val, dict) and isinstance(val.get("items"), list):
                got_n = len(val["items"])
            elif isinstance(val, list):
                got_n = len(val)
            else:
                got_n = -1
            ok = got_n == exp["anomaly_count"]
            detail = f"got {got_n} anomalies vs {exp['anomaly_count']}"

        if ok:
            passed += 1
        results.append({
            "id": it["id"], "kind": kind, "passed": ok, "status": resp.get("status"),
            "family": resp.get("family"), "detail": detail,
        })

    lo, hi = _wilson95(passed, len(results))
    return {
        "mode": mode,
        "total": len(results),
        "passed": passed,
        "accuracy": round(passed / len(results), 4) if results else 0.0,
        "wilson95": [lo, hi],
        "items": results,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default=str(ROOT / "demo" / "data" / "vehicle_demo.sqlite"))
    ap.add_argument("--mode", default="rules", choices=("rules", "model"))
    ap.add_argument("--llm", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    rep = evaluate(args.db, mode=args.mode, llm_url=args.llm)
    txt = json.dumps(rep, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(txt, encoding="utf-8")
    print(f"Independent 20-item cross-check ({args.mode}): {rep['passed']}/{rep['total']} "
          f"({rep['accuracy']*100:.1f}%, Wilson 95% CI [{rep['wilson95'][0]*100:.1f}%, {rep['wilson95'][1]*100:.1f}%])")
    return 0 if rep["passed"] == rep["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
