"""Deterministic synthetic EV diagnostics fleet (28 days, cold snap, drift, and 1 Hz pre-event buffers).

Generates 2026-10-01 .. 2026-10-28 (28 days, 3 trips/day = 84 trips) for vehicle EV-DIAG-01:
  - Days 0-13: mild temperatures (15-25 C), moderate HVAC (0.2-1.6 kW)
  - Days 14-27: cold snap (2-9 C), high cabin heating HVAC (1.7-3.1 kW)
  - Efficiency drift starting on day 10 (+0.08 kWh/100km per day after day 10)
  - Injected BATTERY_OVERHEAT_WARN events on days 5, 13, 22 (2026-10-06, 2026-10-14, 2026-10-23)
    with 180-second 1 Hz pre-event telemetry buffers ramping past 55.0 C
  - Injected ADAS_DISENGAGE events on highway trips

The trip-level energy model uses exact linear physics (TRUE_COEFFS) with independent
day-to-day/trip-to-trip variation so OLS attribution recovers the injected parameters accurately.
"""
from __future__ import annotations

import math
import random

from . import catalogue as cat

SOURCE_ID = "synthetic-diag-v1"
VEHICLE_ID = "EV-DIAG-01"
NUM_DAYS = 28
PACK_CAPACITY_KWH = 64.0
OVERHEAT_DAYS = (5, 13, 22)
PRE_EVENT_WINDOW_S = 180

# Ground-truth linear energy model (kWh/100km):
#   energy = intercept
#          + cold_deg * max(0, 20 - ambient_temp_c)
#          + hvac_kw * hvac_kw
#          + speed_excess * (mean_speed_kmh - 50)
#          + speed_std_kmh * speed_std_kmh
#          + drift_days * max(0, day - 10)
TRUE_COEFFS = {
    "intercept": 13.5,
    "cold_deg": 0.18,
    "hvac_kw": 1.60,
    "speed_excess": 0.095,
    "speed_std_kmh": 0.25,
    "drift_days": 0.08,
}
DRIFT_START_DAY = 10


def _trip_specs_for_day(day: int, rng: random.Random) -> list[dict]:
    """Return 3 trip specs (morning urban, midday highway/mixed, evening urban) for `day`."""
    cold_snap = day >= 14
    if cold_snap:
        base_amb = rng.uniform(2.5, 8.5)
        base_hvac = rng.uniform(1.8, 3.0)
    else:
        base_amb = rng.uniform(15.0, 25.0)
        base_hvac = rng.uniform(0.25, 1.55)

    specs = [
        {
            "start_min": 7 * 60 + 45,
            "length": 35,
            "mode": "city",
            "target_speed": rng.uniform(26.0, 38.0),
            "target_std": rng.uniform(3.5, 6.5),
            "ambient_temp_c": round(base_amb - rng.uniform(0.5, 2.0), 2),
            "hvac_kw": round(max(0.15, base_hvac + rng.uniform(-0.25, 0.35)), 3),
        },
        {
            "start_min": 12 * 60 + 30,
            "length": 50,
            "mode": "highway" if day % 2 == 1 or day >= 16 else "city",
            "target_speed": rng.uniform(82.0, 104.0) if (day % 2 == 1 or day >= 16) else rng.uniform(34.0, 44.0),
            "target_std": rng.uniform(5.0, 10.5),
            "ambient_temp_c": round(base_amb + rng.uniform(0.5, 2.5), 2),
            "hvac_kw": round(max(0.15, base_hvac + rng.uniform(-0.35, 0.45)), 3),
        },
        {
            "start_min": 18 * 60 + 15,
            "length": 40,
            "mode": "city",
            "target_speed": rng.uniform(28.0, 41.0),
            "target_std": rng.uniform(4.0, 8.5),
            "ambient_temp_c": round(base_amb + rng.uniform(-1.0, 1.0), 2),
            "hvac_kw": round(max(0.15, base_hvac + rng.uniform(-0.30, 0.40)), 3),
        },
    ]
    return specs


def generate_diag_fleet(seed: int = 101) -> dict:
    """Generate deterministic diagnostic fleet rows, trips, events, and 1 Hz pre-event buffers."""
    rng = random.Random(seed)
    samples = []
    events = []
    trips = []
    pre_event_frames = []

    trip_counter = 0
    for day in range(NUM_DAYS):
        day_base_ts = cat.BASE_TS + day * cat.DAY_S
        soc = 91.0 + rng.uniform(-1.5, 1.5)
        drift_days = max(0, day - DRIFT_START_DAY)
        specs = _trip_specs_for_day(day, rng)
        overheat_today = day in OVERHEAT_DAYS

        for idx, sp in enumerate(specs):
            trip_counter += 1
            length = sp["length"]
            start_ts = day_base_ts + sp["start_min"] * 60
            # Build speed profile with exact target mean & std
            raw_sp = [rng.gauss(0.0, 1.0) for _ in range(length)]
            mu_r = sum(raw_sp) / length
            sd_r = math.sqrt(sum((x - mu_r) ** 2 for x in raw_sp) / length) or 1.0
            speeds = [
                max(5.0, round(sp["target_speed"] + (x - mu_r) / sd_r * sp["target_std"], 2))
                for x in raw_sp
            ]
            mean_spd = sum(speeds) / length
            std_spd = math.sqrt(sum((v - mean_spd) ** 2 for v in speeds) / length)

            cold_deg = max(0.0, 20.0 - sp["ambient_temp_c"])
            expected_energy = (
                TRUE_COEFFS["intercept"]
                + TRUE_COEFFS["cold_deg"] * cold_deg
                + TRUE_COEFFS["hvac_kw"] * sp["hvac_kw"]
                + TRUE_COEFFS["speed_excess"] * (mean_spd - 50.0)
                + TRUE_COEFFS["speed_std_kmh"] * std_spd
                + TRUE_COEFFS["drift_days"] * drift_days
                + rng.gauss(0.0, 0.10)
            )
            expected_energy = max(9.5, expected_energy)

            # Distribute small zero-mean minute jitter so trip mean energy == expected_energy
            e_jit = [rng.uniform(-0.35, 0.35) for _ in range(length)]
            e_jit_mean = sum(e_jit) / length
            e_jit = [x - e_jit_mean for x in e_jit]

            temp = 27.0 + max(0.0, sp["ambient_temp_c"] - 10.0) * 0.25 + rng.uniform(-0.8, 0.8)
            overheat_here = overheat_today and idx == len(specs) - 1
            trip_socs, trip_energies, trip_ranges, trip_temps = [], [], [], []
            event_ts = None

            for m in range(length):
                ts = start_ts + m * 60
                speed = speeds[m]
                energy = round(max(8.0, expected_energy + e_jit[m]), 3)
                km = speed / 60.0
                soc = max(10.0, soc - (km * energy / 100.0) / PACK_CAPACITY_KWH * 100.0)
                range_km = soc / 100.0 * PACK_CAPACITY_KWH / (energy / 100.0)

                temp += (speed / 95.0) * 0.04 + rng.uniform(-0.04, 0.04)
                temp = max(21.0, min(temp, 46.5))

                if overheat_here and 24 <= m <= 32:
                    if m == 24:
                        temp = 55.4
                        event_ts = ts
                        events.append((ts, "BATTERY_OVERHEAT_WARN", SOURCE_ID, "pack > 55C"))
                    else:
                        temp = 55.6 + (m - 24) * 0.25 + rng.uniform(0.0, 0.2)

                comp_w = round(sp["hvac_kw"] * 1000.0 + rng.uniform(-60.0, 60.0), 1)
                samples.append((
                    SOURCE_ID,
                    ts,
                    sp["mode"],
                    round(speed, 2),
                    round(soc, 3),
                    round(temp, 3),
                    round(energy, 3),
                    round(range_km, 2),
                    comp_w,
                ))
                trip_socs.append(soc)
                trip_energies.append(energy)
                trip_ranges.append(range_km)
                trip_temps.append(temp)

                if sp["mode"] == "highway" and m > 5 and rng.random() < 0.015:
                    events.append((ts, "ADAS_DISENGAGE", SOURCE_ID, "driver takeover"))

            if overheat_here and event_ts is not None:
                # Emit 180-second 1 Hz pre-event buffer leading into the overheat warning
                soc_at_ev = trip_socs[24]
                spd_at_ev = speeds[24]
                base_comp = sp["hvac_kw"] * 1000.0
                for off in range(-PRE_EVENT_WINDOW_S + 1, 1):
                    frac = (off + PRE_EVENT_WINDOW_S - 1) / float(PRE_EVENT_WINDOW_S - 1)
                    # Smooth nonlinear ramp from ~38.0 C -> 55.4 C crossing 55 C near off=-4
                    t_ramp = 38.0 + 17.4 * (frac ** 1.35) + rng.uniform(-0.05, 0.05)
                    if off == 0:
                        t_ramp = 55.4
                    spd_1hz = max(0.0, spd_at_ev + 4.0 * math.sin(off / 12.0) + rng.uniform(-0.4, 0.4))
                    soc_1hz = max(10.0, soc_at_ev + (-off / 180.0) * 0.35)
                    comp_1hz = max(200.0, base_comp + 450.0 * frac + rng.uniform(-35.0, 35.0))
                    pre_event_frames.append((
                        SOURCE_ID,
                        "BATTERY_OVERHEAT_WARN",
                        event_ts,
                        off,
                        event_ts + off,
                        round(spd_1hz, 2),
                        round(soc_1hz, 3),
                        round(t_ramp, 3),
                        round(comp_1hz, 1),
                    ))

            trips.append({
                "source_id": SOURCE_ID,
                "trip_id": f"diag-T{trip_counter:03d}",
                "day": day,
                "start_ts": start_ts,
                "end_ts": start_ts + (length - 1) * 60,
                "duration_s": (length - 1) * 60,
                "sample_count": length,
                "mean_speed_kmh": round(mean_spd, 3),
                "speed_std_kmh": round(std_spd, 3),
                "ambient_temp_c": sp["ambient_temp_c"],
                "hvac_kw": sp["hvac_kw"],
                "mean_soc_pct": round(sum(trip_socs) / length, 3),
                "mean_energy_kwh_100km": round(sum(trip_energies) / length, 3),
                "mean_range_km": round(sum(trip_ranges) / length, 3),
                "max_temp_c": round(max(trip_temps), 3),
            })

    return {
        "samples": samples,
        "events": events,
        "trips": trips,
        "pre_event_frames": pre_event_frames,
        "num_days": NUM_DAYS,
        "seed": seed,
    }
