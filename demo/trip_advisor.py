"""Feature F1: Trip-Feasibility & Charge Advisor (Phase A8).

Uses ONLY logged state-of-charge (SoC) and logged energy consumption (kWh/100 km) from the
local SQLite store. All range/charge arithmetic is pure deterministic Python.
Every output is explicitly labelled "based on your logged driving" — NEVER "forecast".
"""
from __future__ import annotations

import sqlite3
from typing import Any

DEFAULT_PACK_KWH = 75.0


def compute_trip_feasibility(
    *,
    soc_pct: float,
    consumption_kwh_per_100km: float,
    distance_km: float,
    pack_kwh: float = DEFAULT_PACK_KWH,
    reserve_pct: float = 15.0,
    charger_kw: float = 50.0,
) -> dict[str, Any]:
    """Pure deterministic trip-feasibility and charge arithmetic from logged telemetry."""
    soc = max(0.0, min(100.0, float(soc_pct)))
    cons = max(1.0, float(consumption_kwh_per_100km))
    dist = max(0.0, float(distance_km))
    cap = max(1.0, float(pack_kwh))
    res = max(0.0, min(50.0, float(reserve_pct)))

    current_kwh = cap * (soc / 100.0)
    reserve_kwh = cap * (res / 100.0)
    usable_kwh = max(0.0, current_kwh - reserve_kwh)
    needed_kwh = (dist / 100.0) * cons
    estimated_range_km = (usable_kwh / cons) * 100.0
    total_range_to_zero_km = (current_kwh / cons) * 100.0
    margin_km = estimated_range_km - dist
    feasible = margin_km >= 0.0
    charge_needed_kwh = 0.0 if feasible else round(needed_kwh - usable_kwh, 2)
    est_charge_min = round((charge_needed_kwh / max(1.0, float(charger_kw))) * 60.0, 1) if charge_needed_kwh > 0 else 0.0

    if feasible:
        summary = (
            f"Feasible based on your logged driving ({cons:.1f} kWh/100 km at {soc:.0f}% SoC): "
            f"{estimated_range_km:.0f} km usable range above {res:.0f}% reserve for a {dist:.0f} km trip "
            f"(+{margin_km:.0f} km margin)."
        )
    else:
        summary = (
            f"Charge stop needed based on your logged driving ({cons:.1f} kWh/100 km at {soc:.0f}% SoC): "
            f"{estimated_range_km:.0f} km usable range above {res:.0f}% reserve is {abs(margin_km):.0f} km short; "
            f"add ~{charge_needed_kwh:.1f} kWh (~{est_charge_min:.0f} min at {charger_kw:.0f} kW)."
        )

    return {
        "feature": "F1_trip_feasibility",
        "basis_label": "based on your logged driving",
        "soc_pct": round(soc, 1),
        "logged_consumption_kwh_100km": round(cons, 2),
        "pack_kwh": round(cap, 1),
        "reserve_pct": round(res, 1),
        "distance_km": round(dist, 1),
        "usable_kwh": round(usable_kwh, 2),
        "needed_kwh": round(needed_kwh, 2),
        "usable_range_km": round(estimated_range_km, 1),
        "total_range_to_zero_km": round(total_range_to_zero_km, 1),
        "margin_km": round(margin_km, 1),
        "feasible": feasible,
        "charge_needed_kwh": charge_needed_kwh,
        "est_charge_minutes": est_charge_min,
        "summary": summary,
    }


def advise_from_db(
    db_path: str,
    vehicle_id: str,
    distance_km: float,
    *,
    reserve_pct: float = 15.0,
    pack_kwh: float = DEFAULT_PACK_KWH,
) -> dict[str, Any]:
    """Read latest logged SoC and mean logged consumption from SQLite and compute feasibility."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        row_soc = conn.execute(
            "SELECT m.soc_pct FROM samples m JOIN sources s ON s.id = m.source_id "
            "WHERE s.vehicle_id = ? AND m.soc_pct IS NOT NULL ORDER BY m.ts DESC LIMIT 1",
            (vehicle_id,),
        ).fetchone()
        row_cons = conn.execute(
            "SELECT AVG(m.energy_kwh_100km), COUNT(*) FROM samples m JOIN sources s ON s.id = m.source_id "
            "WHERE s.vehicle_id = ? AND m.energy_kwh_100km > 0",
            (vehicle_id,),
        ).fetchone()
    finally:
        conn.close()

    if not row_soc or not row_cons or row_cons[0] is None:
        return {
            "feature": "F1_trip_feasibility",
            "basis_label": "based on your logged driving",
            "status": "empty",
            "message": f"Missing logged SoC or energy consumption for {vehicle_id}.",
            "next_step": "Log at least one drive with SoC and energy consumption samples first.",
        }

    out = compute_trip_feasibility(
        soc_pct=float(row_soc[0]),
        consumption_kwh_per_100km=float(row_cons[0]),
        distance_km=distance_km,
        pack_kwh=pack_kwh,
        reserve_pct=reserve_pct,
    )
    out["vehicle_id"] = vehicle_id
    out["consumption_samples"] = int(row_cons[1])
    out["status"] = "ok"
    return out
