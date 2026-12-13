"""Deterministic EV scenario engine: YAML scenario -> neutral timeline JSONL plus ground truth.

Usage:
    python3 -m scenarios.engine --scenario scenarios/yaml/range_drop_2wk.yaml \
        --out scenarios/out/range_drop_2wk.jsonl [--truth scenarios/out/range_drop_2wk.truth.json]

The timeline format is documented in scenarios/schema.md. The ground truth is the generator's own
internal state (per trip, per day, per fault), never a re-analysis of the emitted records.

Physics (simplified and documented, not calibrated against a real vehicle):
  * 1 s integration while driving; 60 s exact exponential steps while parked.
  * Wheel power = v * (inertia + rolling + aero + grade). Traction efficiency 0.88 when driving;
    regeneration recovers 60 % of braking power up to 50 kW.
  * Air density from the ideal-gas law at ambient temperature (cold air = more aero drag).
  * Rolling resistance rises in the cold and with under-inflated tyres.
  * Battery power is scaled by a cold-pack loss factor (internal resistance) when driving.
  * Auxiliary load = base + cabin HVAC (scenario) + coolant pump (when the pump service is up).
  * Pack temperature: C dT/dt = 0.03 |P_drive| - h (T - T_coolant), h = 150 W/K pump on,
    25 W/K pump off; coolant temperature = ambient + 5 K.
  * Range estimate = stored energy / exponentially averaged consumption (tau 300 s).
  * Overnight charge is an instantaneous reset to charge_to_pct at 00:00 (UTC) each day.
"""
from __future__ import annotations

import argparse
import calendar
import json
import math
import os
import random
import sys
import time

try:
    import yaml
except ImportError:  # pragma: no cover - PyYAML is needed to read scenario files
    yaml = None

ENGINE_VERSION = "scen-engine-v1"
BASE_TS = calendar.timegm((2026, 10, 1, 0, 0, 0))
DAY_S = 86400
G = 9.81

VEHICLE_DEFAULTS = {
    "mass_kg": 2100.0, "cd": 0.37, "area_m2": 2.6, "crr": 0.0095,
    "eta_drive": 0.88, "regen_eff": 0.6, "regen_max_kw": 50.0,
    "capacity_kwh": 75.0, "aux_base_kw": 0.35, "pump_kw": 0.25, "nominal_bar": 2.5,
    "pack_c_kj_per_k": 150.0, "h_pump_on_w_per_k": 150.0, "h_pump_off_w_per_k": 25.0,
    "heat_fraction": 0.03, "energy_tau_s": 300.0, "charge_to_pct": 90.0,
}

# Sensor noise applied to emitted values only (the truth is always noise-free).
NOISE = {
    "speed_kmh": 0.2, "accel_ms2": 0.05, "steer_deg": 0.3, "pedal_pct": 0.5,
    "soc_pct": 0.03, "temp_c": 0.15, "range_km": 0.4, "energy": 0.2,
    "ambient_c": 0.2, "hvac_w": 20.0, "tyre_kpa": 2.0,
}

# key -> (VSS-style path, unit, protocol). Paths reuse the repository catalogue where it has one;
# the rest are project-local under Vehicle.Demo.* (see scenarios/schema.md).
SIG = {
    "speed": ("Vehicle.Speed", "km/h", "canfd"),
    "accel": ("Vehicle.Acceleration.Longitudinal", "m/s^2", "canfd"),
    "steer": ("Vehicle.Chassis.SteeringWheel.Angle", "deg", "canfd"),
    "throttle": ("Vehicle.Driver.AcceleratorPedalPosition", "%", "canfd"),
    "brake": ("Vehicle.Demo.Brake.PedalPosition", "%", "canfd"),
    "soc": ("Vehicle.Powertrain.TractionBattery.StateOfCharge.Current", "%", "vhal"),
    "pack_temp": ("Vehicle.Powertrain.TractionBattery.Temperature", "°C", "vhal"),
    "range": ("Vehicle.Powertrain.Range", "km", "vhal"),
    "energy": ("Vehicle.Demo.Energy.ConsumptionPer100km", "kWh/100 km", "vhal"),
    "ambient": ("Vehicle.Exterior.AirTemperature", "°C", "vhal"),
    "hvac": ("Vehicle.Demo.Hvac.Power", "W", "vhal"),
    "tyre": ("Vehicle.Chassis.Axle.Row1.Wheel.Left.Tire.Pressure", "kPa", "vhal"),
}

PROFILES = ("urban", "highway", "climb")
FAULT_TYPES = ("tyre_leak", "coolant_pump_outage", "coolant_pump_restore", "someip_stopoffer",
               "comms_loss", "adas_disengage")
REASONS = ("driver_override", "sensor_blocked", "lane_lines_lost")


# --------------------------------------------------------------------------- helpers

def _hm(text) -> int:
    """'HH:MM' or 'HH:MM:SS' -> seconds after the day start (the clock is UTC)."""
    parts = [int(p) for p in str(text).split(":")]
    while len(parts) < 3:
        parts.append(0)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def _uni(rng: random.Random, span) -> float:
    if isinstance(span, (int, float)):
        return float(span)
    lo, hi = float(span[0]), float(span[1])
    return rng.uniform(lo, hi) if hi > lo else lo


def air_density(t_c: float) -> float:
    return 101325.0 / (287.05 * (t_c + 273.15))


def speed_profile(profile: str, seconds: int, cruise_ms: float, rng: random.Random) -> list:
    """Per-second speed (m/s). 'urban' is stop-go; 'highway' and 'climb' hold a cruise speed."""
    out: list = []
    if profile == "urban":
        while len(out) < seconds:
            out.extend([0.0] * rng.randint(5, 20))
            tgt = rng.uniform(25.0, 45.0) / 3.6
            v = 0.0
            while v < tgt and len(out) < seconds:
                v = min(tgt, v + 1.4)
                out.append(v)
            ou = 0.0
            for _ in range(rng.randint(15, 50)):
                ou = max(-0.6, min(0.6, 0.8 * ou + rng.gauss(0.0, 0.06)))
                out.append(max(0.0, tgt + ou))
            v = out[-1]
            while v > 0.0 and len(out) < seconds:
                v = max(0.0, v - 1.8)
                out.append(v)
    elif profile in ("highway", "climb"):
        v, ou = 0.0, 0.0
        while v < cruise_ms and len(out) < seconds:
            v = min(cruise_ms, v + 1.0)
            out.append(v)
        while len(out) < seconds:
            ou = max(-1.7, min(1.7, 0.9 * ou + rng.gauss(0.0, 0.25)))
            out.append(max(0.0, cruise_ms + ou))
    else:
        raise ValueError(f"unknown profile {profile!r}")
    return out[:seconds]


# --------------------------------------------------------------------------- scenario plan

def load_scenario(path: str) -> dict:
    if yaml is None:
        raise RuntimeError("PyYAML is required to read scenario files (pip install pyyaml)")
    with open(path, encoding="utf-8") as fh:
        scn = yaml.safe_load(fh)
    validate(scn, path)
    return scn


def validate(scn: dict, where: str = "scenario") -> None:
    for key in ("name", "seed", "days", "phases", "templates"):
        if key not in scn:
            raise ValueError(f"{where}: missing key {key!r}")
    for name, tpl in scn["templates"].items():
        for sg in tpl["segments"]:
            if sg["profile"] not in PROFILES:
                raise ValueError(f"{where}: template {name} has unknown profile {sg['profile']!r}")
    for ph in scn["phases"]:
        lo, hi = ph["days"]
        if not (0 <= lo <= hi < int(scn["days"])):
            raise ValueError(f"{where}: phase days {ph['days']} outside 0..{int(scn['days']) - 1}")
        for name in ph.get("trips", []):
            if name not in scn["templates"]:
                raise ValueError(f"{where}: phase uses unknown template {name!r}")
    for f in scn.get("faults", []) or []:
        if f["type"] not in FAULT_TYPES:
            raise ValueError(f"{where}: unknown fault type {f['type']!r}")
        if f["type"] == "adas_disengage" and f.get("reason") not in REASONS:
            raise ValueError(f"{where}: unknown adas reason {f.get('reason')!r}")
    days = [d for ph in scn["phases"] for d in range(ph["days"][0], ph["days"][1] + 1)]
    if sorted(days) != list(range(int(scn["days"]))):
        raise ValueError(f"{where}: phases must cover every day exactly once")


def _phase_for_day(phases: list, day: int) -> dict:
    for ph in phases:
        if ph["days"][0] <= day <= ph["days"][1]:
            return ph
    raise ValueError(f"no phase covers day {day}")


def build_plan(scn: dict) -> list:
    """Expand the scenario into concrete trips. Every draw is seeded per day and per trip."""
    seed = scn["seed"]
    plan = []
    for d in range(int(scn["days"])):
        ph = _phase_for_day(scn["phases"], d)
        drng = random.Random(f"{seed}:day:{d}")
        day = {
            "day": d,
            "ambient_c": _uni(drng, ph.get("ambient_c", [15.0, 20.0])),
            "hvac_kw": _uni(drng, ph.get("hvac_kw", [0.3, 0.6])),
            "headwind_ms": _uni(drng, ph.get("headwind_ms", [0.0, 0.0])),
            "trips": [],
        }
        for ti, name in enumerate(ph.get("trips", [])):
            tpl = scn["templates"][name]
            trng = random.Random(f"{seed}:day:{d}:trip:{ti}")
            start = d * DAY_S + _hm(tpl["start"])
            segs = []
            for sg in tpl["segments"]:
                secs = int(round(_uni(trng, sg["minutes"]) * 60))
                cruise = _uni(trng, sg.get("cruise_kmh", [90.0, 100.0])) / 3.6
                speeds = speed_profile(sg["profile"], secs, cruise, trng)
                segs.append({"profile": sg["profile"], "speeds": speeds,
                             "grade_pct": float(sg.get("grade_pct", 0.0))})
            day["trips"].append({"trip_id": f"d{d:02d}-t{ti}", "template": name,
                                 "start_s": start, "segments": segs})
        plan.append(day)
    return plan


# --------------------------------------------------------------------------- simulation

class _Trip:
    def __init__(self, trip_id, template, start_s, ambient_c, hvac_kw):
        self.trip_id = trip_id
        self.template = template
        self.start_s = start_s
        self.end_s = start_s
        self.ambient_c = ambient_c
        self.hvac_kw = hvac_kw
        self.profiles: list = []
        self.distance_km = 0.0
        self.energy_kwh = 0.0
        self.seconds = 0
        self.speed_sum = 0.0
        self.range_sum = 0.0
        self.range_n = 0

    def finish(self) -> dict:
        km = self.distance_km
        return {
            "trip_id": self.trip_id, "template": self.template,
            "start_ts": BASE_TS + self.start_s, "end_ts": BASE_TS + self.end_s,
            "duration_s": self.seconds, "distance_km": round(km, 4),
            "energy_kwh": round(self.energy_kwh, 5),
            "kwh_per_100km": round(self.energy_kwh / km * 100.0, 3) if km > 0.01 else None,
            "mean_speed_kmh": round(self.speed_sum / max(1, self.seconds) * 3.6, 3),
            "ambient_c": round(self.ambient_c, 3), "hvac_kw": round(self.hvac_kw, 3),
            "mean_range_km": round(self.range_sum / self.range_n, 3) if self.range_n else None,
            "profiles": sorted(set(self.profiles)),
            "highway_share": round(sum(1 for p in self.profiles if p != "urban") / max(1, len(self.profiles)), 3),
        }


class _State:
    def __init__(self, veh: dict):
        self.veh = veh
        self.soc_kwh = veh["capacity_kwh"] * veh["charge_to_pct"] / 100.0
        self.temp = 15.0
        self.ambient = 15.0
        self.hvac_kw = 0.0
        self.headwind = 0.0
        self.driving = False
        self.in_highway = False
        self.pump_on = True
        # Exponential averages (per second) of energy and distance, seeded at a nominal
        # 18 kWh/100 km so the range estimate before the first trip is meaningful.
        self.d_ema = 0.01
        self.e_ema = self.d_ema * 0.18
        self.v_ms = 0.0
        self.accel = 0.0
        self.speed_kmh = 0.0
        self.range_km = 0.0
        self.tyre_bar = veh["nominal_bar"]
        self.dtc_set: set = set()


def simulate(scn: dict, plan: list | None = None, *, emit: bool = True, noise: bool = True,
             account: bool = False) -> dict:
    """Run the scenario. Returns {'records': [...], 'truth': {...}}.

    emit=False integrates the physics only (used by the counterfactual oracle runs). Records are
    dicts {'ts': float epoch seconds, 'protocol': str, 'payload': dict}, sorted by ts.
    """
    veh = dict(VEHICLE_DEFAULTS)
    veh.update(scn.get("vehicle", {}) or {})
    emit_cfg = dict(scn.get("emit", {}) or {})
    canfd_period = float(emit_cfg.get("canfd_period_s", 1.0))
    vhal_period = float(emit_cfg.get("vhal_period_s", 10.0))
    parked_period = float(emit_cfg.get("parked_period_s", 600.0))
    if plan is None:
        plan = build_plan(scn)
    total_days = int(scn["days"])
    end_s = total_days * DAY_S

    nrng = random.Random(f"{scn['seed']}:noise")

    def nz(key: str) -> float:
        return nrng.gauss(0.0, NOISE[key]) if noise else 0.0

    recs: list = []
    st = _State(veh)
    truth: dict = {"events": [], "dtcs": [], "someip": [], "disengagements": [],
                   "chain": {}, "pump_outage_ts": None, "trips": [], "days": {}}
    day_acc: dict = {}
    breakdown: dict = {}   # day -> component -> kWh at the battery (truth-only, account=True)

    def emit_rec(ts: float, protocol: str, payload: dict) -> None:
        if emit:
            recs.append({"ts": float(round(ts, 3)), "protocol": protocol, "payload": payload})

    def sig(key: str, value: float, ts: float) -> None:
        name, unit, proto = SIG[key]
        emit_rec(ts, proto, {"vss": name, "value": round(value, 3), "unit": unit})

    # Faults are timed actions. Leaks are continuous (pressure curve), the rest are one-shot.
    faults = []
    leaks = []
    for f in scn.get("faults", []) or []:
        t_abs = int(f["day"]) * DAY_S + _hm(f.get("time", "00:00"))
        faults.append((t_abs, f))
        if f["type"] == "tyre_leak":
            leaks.append({"start_s": t_abs, "ramp_s": float(f.get("ramp_min", 20)) * 60.0,
                          "from_bar": float(f.get("from_bar", veh["nominal_bar"])),
                          "to_bar": float(f["to_bar"])})
    faults.sort(key=lambda x: x[0])
    fault_times = [t for t, _ in faults]
    fault_ptr = [0]
    cadence = {"canfd": -1e18, "vhal": -1e18, "parked": -1e18}
    flags = {"dtc_hold": 0, "dtc_52": False, "warn": False, "t45": False, "last_day": -1}

    def dtc(t: int, code: str, kind: str) -> None:
        if code in st.dtc_set:
            return
        st.dtc_set.add(code)
        ts = BASE_TS + t
        emit_rec(ts, "uds", {
            "dtc": code,
            "status": {"testFailed": True, "confirmedDTC": True, "pendingDTC": False},
            "freeze_frame": {"speed_kmh": round(st.speed_kmh, 1), "battery_temp_c": round(st.temp, 2),
                             "soc_pct": round(st.soc_kwh / veh["capacity_kwh"] * 100.0, 2),
                             "ambient_c": round(st.ambient, 2)},
        })
        truth["dtcs"].append({"dtc": code, "ts": ts, "kind": kind})

    def do_fault(t: int, f: dict) -> None:
        ft = f["type"]
        ts = BASE_TS + t
        if ft == "coolant_pump_outage":
            st.pump_on = False
            truth["pump_outage_ts"] = ts
            emit_rec(ts, "someip", {"service": "BatteryManagement", "state": "down", "cause": "StopOffer"})
            truth["someip"].append({"ts": ts, "service": "BatteryManagement", "state": "down"})
            truth["events"].append({"ts": ts, "type": "COOLANT_PUMP_SERVICE_DOWN", "detail": "StopOffer"})
            truth["chain"]["pump_service_down"] = ts
        elif ft == "coolant_pump_restore":
            st.pump_on = True
            emit_rec(ts, "someip", {"service": "BatteryManagement", "state": "up"})
            truth["someip"].append({"ts": ts, "service": "BatteryManagement", "state": "up"})
        elif ft == "someip_stopoffer":
            svc = f.get("service", "ChassisControl")
            emit_rec(ts, "someip", {"service": svc, "state": "down", "cause": "StopOffer"})
            truth["someip"].append({"ts": ts, "service": svc, "state": "down"})
        elif ft == "comms_loss":
            ecus = list(f.get("ecus", ["U0100"]))
            for code in ecus:
                dtc(t, code, "U")
            for j in range(int(f.get("slog_errors", 0))):
                emit_rec(ts + j * 0.05, "qnx", {"event": "slog2_error", "level": "ERROR",
                                                "source": "ipc", "seq": j + 1})
            truth["events"].append({"ts": ts, "type": "COMMS_LOSS", "detail": ",".join(ecus)})
        elif ft == "adas_disengage":
            if not (st.driving and st.in_highway):
                raise ValueError(f"adas_disengage at {ts} is not on a highway segment")
            feature = f.get("feature", "LKA")
            reason = f["reason"]
            emit_rec(ts, "adas", {"event": "ADAS_DISENGAGE", "feature": feature, "reason": reason,
                                  "speed_kmh": round(st.speed_kmh, 1)})
            if reason == "lane_lines_lost":
                emit_rec(ts + 0.2, "camera", {"event": "lane_lines_lost", "camera": "front_wide",
                                              "confidence": round(0.3 + 0.1 * (t % 4), 2)})
            if reason == "sensor_blocked":
                emit_rec(ts + 0.1, "adas", {"event": "SENSOR_BLOCKED", "sensor": "front_radar"})
            truth["disengagements"].append({"ts": ts, "feature": feature, "reason": reason,
                                            "speed_kmh": round(st.speed_kmh, 1)})
        elif ft == "tyre_leak":
            pass  # continuous, handled by the pressure curve

    def run_faults_until(t: int) -> None:
        while fault_ptr[0] < len(faults) and faults[fault_ptr[0]][0] <= t:
            t_f, f = faults[fault_ptr[0]]
            do_fault(t_f, f)
            fault_ptr[0] += 1

    def tyre_update(t: int) -> None:
        bar = veh["nominal_bar"]
        for lk in leaks:
            if t >= lk["start_s"]:
                frac = min(1.0, (t - lk["start_s"]) / max(1.0, lk["ramp_s"]))
                bar = min(bar, lk["from_bar"] - (lk["from_bar"] - lk["to_bar"]) * frac)
        st.tyre_bar = bar
        if leaks and bar < 2.0:
            dtc(t, "C0750", "C")

    def pack_update(t: int, dt: float, p_drive_w: float) -> None:
        if dt == 1.0 and st.driving:
            q = veh["heat_fraction"] * abs(p_drive_w)
            h = veh["h_pump_on_w_per_k"] if st.pump_on else veh["h_pump_off_w_per_k"]
            c = veh["pack_c_kj_per_k"] * 1000.0
            st.temp += (q - h * (st.temp - (st.ambient + 5.0))) / c
        else:
            h = veh["h_pump_on_w_per_k"] if st.pump_on else veh["h_pump_off_w_per_k"]
            tau = veh["pack_c_kj_per_k"] * 1000.0 / h
            t_cool = st.ambient + 5.0
            st.temp = t_cool + (st.temp - t_cool) * math.exp(-dt / tau)
        if st.temp >= 45.0 and not flags["t45"]:
            flags["t45"] = True
            truth["chain"]["pack_45c"] = BASE_TS + t
        if st.temp >= 52.0:
            flags["dtc_hold"] += int(dt)
            if flags["dtc_hold"] >= 30 and not flags["dtc_52"]:
                flags["dtc_52"] = True
                dtc(t, "P0A80", "P")
                truth["chain"]["bms_dtc_p0a80"] = BASE_TS + t
        else:
            flags["dtc_hold"] = 0
        if st.temp >= 55.0 and not flags["warn"]:
            flags["warn"] = True
            ts = BASE_TS + t
            emit_rec(ts, "vhal", {"event": "BATTERY_OVERHEAT_WARN", "battery_temp_c": round(st.temp, 2)})
            truth["events"].append({"ts": ts, "type": "BATTERY_OVERHEAT_WARN",
                                    "detail": f"pack {st.temp:.2f} C"})
            truth["chain"]["overheat_warn_55c"] = ts

    def emit_vhal(t: int) -> None:
        ts = BASE_TS + t
        sig("soc", st.soc_kwh / veh["capacity_kwh"] * 100.0 + nz("soc_pct"), ts)
        sig("pack_temp", st.temp + nz("temp_c"), ts)
        sig("range", st.range_km + nz("range_km"), ts)
        cons = (st.e_ema / st.d_ema * 100.0) if st.d_ema > 1e-9 else 0.0
        sig("energy", cons + nz("energy"), ts)
        sig("ambient", st.ambient + nz("ambient_c"), ts)
        sig("hvac", (st.hvac_kw * 1000.0 if st.driving else 0.0) + nz("hvac_w"), ts)
        sig("tyre", st.tyre_bar * 100.0 + nz("tyre_kpa"), ts)

    def emit_driving(t: int) -> None:
        """Driving cadence: CAN-FD signals every canfd_period_s (sub-second values when < 1 s)."""
        if canfd_period < 1.0:
            n = int(round(1.0 / canfd_period))
            offsets = [k * canfd_period for k in range(n)]
        else:
            offsets = [0.0] if t >= cadence["canfd"] + canfd_period else []
            if offsets:
                cadence["canfd"] = t
        for off in offsets:
            tsv = BASE_TS + t + off
            sig("speed", st.speed_kmh + nz("speed_kmh"), tsv)
            sig("accel", st.accel + nz("accel_ms2"), tsv)
            sig("steer", 1.5 * math.sin((t + off) / 31.0) + nz("steer_deg"), tsv)
            sig("throttle", max(0.0, min(100.0, 40.0 * max(0.0, st.accel) / 1.4 + 8.0)) + nz("pedal_pct"), tsv)
            sig("brake", max(0.0, min(100.0, 35.0 * max(0.0, -st.accel) / 1.8)) + nz("pedal_pct"), tsv)
        if t - cadence["vhal"] >= vhal_period:
            cadence["vhal"] = t
            emit_vhal(t)

    def start_day(t: int) -> None:
        d = t // DAY_S
        if d == flags["last_day"] or d >= total_days:
            return
        flags["last_day"] = d
        plan_day = plan[d]
        st.ambient = plan_day["ambient_c"]
        st.hvac_kw = plan_day["hvac_kw"]
        st.headwind = plan_day["headwind_ms"]
        st.soc_kwh = veh["capacity_kwh"] * veh["charge_to_pct"] / 100.0
        emit_rec(BASE_TS + d * DAY_S, "vhal", {"event": "CHARGE_COMPLETE",
                                                "soc_pct": round(veh["charge_to_pct"], 1)})

    def day_bucket(d: int) -> dict:
        if d not in day_acc:
            day_acc[d] = {"energy": 0.0, "km": 0.0, "range_sum": 0.0, "range_n": 0,
                          "ambient_sum": 0.0, "hvac_sum": 0.0, "n": 0}
        return day_acc[d]

    def park_until(cur: int, limit: int) -> int:
        nxt = min(limit, end_s)
        for ft in fault_times:
            if cur < ft < nxt:
                nxt = ft
                break
        midnight = (cur // DAY_S + 1) * DAY_S
        if cur < midnight < nxt:
            nxt = midnight
        step = max(1, min(60, nxt - cur))
        st.driving = False
        st.in_highway = False
        st.v_ms = 0.0
        st.accel = 0.0
        st.speed_kmh = 0.0
        start_day(cur)
        run_faults_until(cur)
        pack_update(cur, float(step), 0.0)
        tyre_update(cur)
        if cur - cadence["parked"] >= parked_period:
            cadence["parked"] = cur
            emit_vhal(cur)
        return cur + step

    cur = 0
    trips = []
    for day in plan:
        for trip in day["trips"]:
            trips.append((trip, day))
    trips.sort(key=lambda x: x[0]["start_s"])

    for trip, day in trips:
        while cur < trip["start_s"]:
            cur = park_until(cur, trip["start_s"])
        tr = _Trip(trip["trip_id"], trip["template"], trip["start_s"], day["ambient_c"], day["hvac_kw"])
        t = trip["start_s"]
        profs = {sg["profile"] for sg in trip["segments"]}
        label = "city" if profs == {"urban"} else ("highway" if profs <= {"highway", "climb"} else "mixed")
        emit_rec(BASE_TS + t, "vhal", {"event": "TRIP_START", "trip_id": trip["trip_id"], "class": label})
        for seg in trip["segments"]:
            tr.profiles.append(seg["profile"])
            grade = seg["grade_pct"] if seg["profile"] == "climb" else 0.0
            theta = math.atan(grade / 100.0)
            for v in seg["speeds"]:
                start_day(t)
                st.driving = True
                st.in_highway = seg["profile"] in ("highway", "climb")
                st.accel = v - st.v_ms
                st.v_ms = v
                st.speed_kmh = v * 3.6
                if account:
                    bd = _drive_breakdown(st, veh, theta)
                    dd = breakdown.setdefault(t // DAY_S, {})
                    for k, w in bd.items():
                        if not k.startswith("_"):
                            dd[k] = dd.get(k, 0.0) + w / 3.6e6
                    dd["battery_check_w"] = dd.get("battery_check_w", 0.0) + bd["_battery_w"]
                e_kwh, km, p_drive = _drive_second(st, veh, theta)
                tr.distance_km += km
                tr.energy_kwh += e_kwh
                tr.speed_sum += v
                tr.seconds += 1
                st.e_ema += (e_kwh - st.e_ema) / veh["energy_tau_s"]
                st.d_ema += (km - st.d_ema) / veh["energy_tau_s"]
                st.range_km = st.soc_kwh * st.d_ema / max(st.e_ema, 1e-9)
                tr.range_sum += st.range_km
                tr.range_n += 1
                run_faults_until(t)
                pack_update(t, 1.0, p_drive)
                tyre_update(t)
                emit_driving(t)
                db = day_bucket(t // DAY_S)
                db["energy"] += e_kwh
                db["km"] += km
                db["range_sum"] += st.range_km
                db["range_n"] += 1
                db["ambient_sum"] += st.ambient
                db["hvac_sum"] += st.hvac_kw
                db["n"] += 1
                t += 1
        tr.end_s = t
        emit_rec(BASE_TS + t, "vhal", {"event": "TRIP_END", "trip_id": trip["trip_id"]})
        truth["trips"].append(dict(tr.finish(), **{"class": label}))
        cur = t

    while cur < end_s:
        cur = park_until(cur, end_s)
    run_faults_until(end_s)

    for d, a in sorted(day_acc.items()):
        km = a["km"]
        truth["days"][str(d)] = {
            "day": d, "date": time.strftime("%Y-%m-%d", time.gmtime(BASE_TS + d * DAY_S)),
            "distance_km": round(km, 4), "energy_kwh": round(a["energy"], 5),
            "kwh_per_100km": round(a["energy"] / km * 100.0, 3) if km > 0.01 else None,
            "mean_range_km": round(a["range_sum"] / a["range_n"], 3) if a["range_n"] else None,
            "mean_ambient_c": round(a["ambient_sum"] / max(1, a["n"]), 3),
            "mean_hvac_kw": round(a["hvac_sum"] / max(1, a["n"]), 3),
        }
    truth["final"] = {"soc_pct": round(st.soc_kwh / veh["capacity_kwh"] * 100.0, 3),
                      "pack_temp_c": round(st.temp, 3), "dtcs_active": sorted(st.dtc_set)}
    truth["vehicle"] = veh
    truth["engine_version"] = ENGINE_VERSION
    if account:
        truth["energy_breakdown_kwh"] = {str(d): {k: round(v, 6) for k, v in dd.items()}
                                         for d, dd in sorted(breakdown.items())}
    recs.sort(key=lambda r: r["ts"])
    return {"records": recs, "truth": truth}


def _drive_breakdown(st: _State, veh: dict, theta: float) -> dict:
    """Truth-only accounting: the same battery power as _drive_second, split into components (W).

    Mirrors _drive_second term by term without changing it (the emitted timeline is unchanged);
    the caller checks that the parts add up to the battery power. Call with the state before
    _drive_second updates it."""
    v = st.v_ms
    rho = air_density(st.ambient)
    crr = veh["crr"] * (1.0 + 0.006 * max(0.0, 15.0 - st.ambient))
    deficit = max(0.0, (veh["nominal_bar"] - st.tyre_bar) / veh["nominal_bar"])
    crr *= 1.0 + 1.2 * deficit
    m = veh["mass_kg"]
    parts = {
        "inertia": m * st.accel * 1.04 * v,
        "rolling": (m * G * crr * math.cos(theta) if v > 0.1 else 0.0) * v,
        "aero": (0.5 * rho * veh["cd"] * veh["area_m2"] * v * (v + st.headwind) if v > 0 else 0.0) * v,
        "grade": m * G * math.sin(theta) * v,
    }
    p_wheel = sum(parts.values())
    if p_wheel >= 0:
        drive = {k: x / veh["eta_drive"] for k, x in parts.items()}
        p_drive = p_wheel / veh["eta_drive"]
    else:
        p_drive = max(p_wheel * veh["regen_eff"], -veh["regen_max_kw"] * 1000.0)
        frac = p_drive / p_wheel if p_wheel != 0 else 0.0
        drive = {k: x * frac for k, x in parts.items()}
    cold_loss = min(1.25, 1.0 + 0.008 * max(0.0, 20.0 - st.temp))
    cold = p_drive * (cold_loss - 1.0) if p_drive > 0 else 0.0
    out = {"rolling": drive["rolling"], "aero": drive["aero"], "grade": drive["grade"],
           "inertia": drive["inertia"], "cold_battery": cold,
           "auxiliary": veh["aux_base_kw"] * 1000.0, "pump": (veh["pump_kw"] * 1000.0 if st.pump_on else 0.0),
           "hvac": st.hvac_kw * 1000.0}
    out["drivetrain_loss"] = (p_drive - p_wheel) if p_wheel >= 0 else 0.0
    out["_battery_w"] = p_drive * (cold_loss if p_drive > 0 else 1.0) + veh["aux_base_kw"] * 1000.0 \
        + st.hvac_kw * 1000.0 + (veh["pump_kw"] * 1000.0 if st.pump_on else 0.0)
    return out


def _drive_second(st: _State, veh: dict, theta: float) -> tuple:
    """One second of driving. Returns (battery energy kWh, km, drive power W at the wheel side)."""
    v = st.v_ms
    rho = air_density(st.ambient)
    crr = veh["crr"] * (1.0 + 0.006 * max(0.0, 15.0 - st.ambient))
    deficit = max(0.0, (veh["nominal_bar"] - st.tyre_bar) / veh["nominal_bar"])
    crr *= 1.0 + 1.2 * deficit
    m = veh["mass_kg"]
    f_inert = m * st.accel * 1.04
    f_roll = m * G * crr * math.cos(theta) if v > 0.1 else 0.0
    f_aero = 0.5 * rho * veh["cd"] * veh["area_m2"] * v * (v + st.headwind) if v > 0 else 0.0
    f_grade = m * G * math.sin(theta)
    p_wheel = (f_inert + f_roll + f_aero + f_grade) * v
    if p_wheel >= 0:
        p_drive = p_wheel / veh["eta_drive"]
    else:
        p_drive = max(p_wheel * veh["regen_eff"], -veh["regen_max_kw"] * 1000.0)
    cold_loss = min(1.25, 1.0 + 0.008 * max(0.0, 20.0 - st.temp))
    p_batt = p_drive * (cold_loss if p_drive > 0 else 1.0)
    p_batt += veh["aux_base_kw"] * 1000.0 + st.hvac_kw * 1000.0
    if st.pump_on:
        p_batt += veh["pump_kw"] * 1000.0
    e_kwh = p_batt / 3.6e6
    st.soc_kwh = min(veh["capacity_kwh"], max(0.0, st.soc_kwh - e_kwh))
    return e_kwh, v / 1000.0, p_drive


# --------------------------------------------------------------------------- CLI

def write_jsonl(records: list, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, separators=(",", ":"), ensure_ascii=False))
            fh.write("\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--out", required=True, help="timeline JSONL path")
    ap.add_argument("--truth", help="optional ground-truth JSON path")
    ap.add_argument("--no-noise", action="store_true")
    args = ap.parse_args(argv)
    scn = load_scenario(args.scenario)
    t0 = time.perf_counter()
    res = simulate(scn, noise=not args.no_noise)
    gen_s = time.perf_counter() - t0
    write_jsonl(res["records"], args.out)
    if args.truth:
        with open(args.truth, "w", encoding="utf-8") as fh:
            json.dump(res["truth"], fh, indent=1, sort_keys=True)
    print(json.dumps({"scenario": scn["name"], "records": len(res["records"]),
                      "gen_seconds": round(gen_s, 2), "out": args.out}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
