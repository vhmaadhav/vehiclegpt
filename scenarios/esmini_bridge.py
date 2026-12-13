"""esmini bridge: ASAM OpenSCENARIO 1.x runs (esmini, headless, CPU only) -> neutral timeline JSONL.

Pipeline (scenarios/schema.md is the output format):
  1. esmini runs the .xosc at a fixed 0.05 s step and writes its CSV logger file (--csv_logger).
     The CSV is the only input to the rest of this module (parse_csv), so a CSV made elsewhere works.
  2. Motion and events are derived from the CSV (the 0.05 s truth):
       HARD_BRAKE      ego longitudinal acceleration below -6 m/s^2 (rising edge = one event)
       LANE_DEPARTURE  |lane_offset| (offset from the lane centre) beyond half the lane width, read from the
                       OpenDRIVE file, with no change of lane id during the excursion (a lane change is not a
                       departure). Re-arms when the ego is back inside the lane.
       COLLISION       the ego's collision_ids column is non-empty (esmini run with --collision)
  3. The ego motion is fed through the engine's EV energy model (scenarios/engine.py: _State and
     _drive_second, VEHICLE_DEFAULTS). Each second of motion is one engine step: the mean speed and
     acceleration over that second. State of charge, range, energy and pack temperature come from it.
     The pack-temperature and energy moving averages repeat two lines of engine.simulate (they are closures
     there and cannot be imported); tests/test_scenarios_esmini.py checks the constants against the engine.
  4. Position is road coordinates only: s (distance along the road) and t (lateral distance). No world
     coordinates or GPS are read or written.

Signals added for this source (project-local, mapped by the adapter, not yet in schema.md):
  Vehicle.Demo.Road.S (m), Vehicle.Demo.Road.T (m), Vehicle.Demo.Lane.Id (-), Vehicle.Demo.Lane.Offset (m),
  Vehicle.Demo.Heading.Relative (rad). All are canfd records at `canfd_period_s` (0.1 s).
  The adas events and the vhal/energy signals use the names in schema.md and engine.py.

Usage:
    python3 -m scenarios.esmini_bridge --scenario cut_in_hard_brake            # runs esmini (needs ESMINI_HOME)
    python3 -m scenarios.esmini_bridge --scenario city_highway_mix --workdir scenarios/out/esmini
    python3 -m scenarios.esmini_bridge --csv scenarios/esmini/samples/cut_in_hard_brake_sample.csv \
        --xodr scenarios/esmini/xodr/straight_3000m.xodr --out /tmp/x.jsonl
Environment: ESMINI_HOME = the unpacked esmini release directory (the one that contains bin/esmini).
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scenarios import engine as E  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ESM_DIR = os.path.join(HERE, "esmini")
DT = 0.05                      # esmini fixed timestep (s)
CANFD_PERIOD_S = 0.1           # signal cadence written to the timeline
VHAL_PERIOD_S = 10.0
HARD_BRAKE_MS2 = -6.0          # decel > 6 m/s^2 (acceleration below -6)
AMBIENT_C = 20.0               # constant ambient for these runs (the engine's per-day plan is not used)
HVAC_KW = 0.5
PACK_START_C = AMBIENT_C + 5.0  # pack starts at coolant temperature
ENGINE_TAG = "esmini-bridge-v1"

ESM_SIG = {  # key -> (path, unit); all canfd
    "road_s": ("Vehicle.Demo.Road.S", "m"),
    "road_t": ("Vehicle.Demo.Road.T", "m"),
    "lane_id": ("Vehicle.Demo.Lane.Id", "-"),
    "lane_offset": ("Vehicle.Demo.Lane.Offset", "m"),
    "heading_rel": ("Vehicle.Demo.Heading.Relative", "rad"),
}

# Scenario registry: the files, the trip class from the template, the phase labels used by the oracles,
# and the expected events (kept here so the oracle and the test share one definition).
SCENARIOS = {
    "cut_in_hard_brake": {
        "xosc": os.path.join(ESM_DIR, "xosc", "cut_in_hard_brake.xosc"),
        "xodr": os.path.join(ESM_DIR, "xodr", "straight_3000m.xodr"),
        "class": "highway", "phases": [("highway", 0.0, 1e9)],
        "description": "ego 100 km/h; target cuts into lane -1 at 40 m, ego brakes at 7 m/s^2, target at 6",
    },
    "lane_departure": {
        "xosc": os.path.join(ESM_DIR, "xosc", "lane_departure.xosc"),
        "xodr": os.path.join(ESM_DIR, "xodr", "straight_3000m.xodr"),
        "class": "highway", "phases": [("highway", 0.0, 1e9)],
        "description": "ego 100 km/h; lateral offset 2.6 m to the left at 8 s, back to centre at 16 s",
    },
    "city_highway_mix": {
        "xosc": os.path.join(ESM_DIR, "xosc", "city_highway_mix.xosc"),
        "xodr": os.path.join(ESM_DIR, "xodr", "straight_15km.xodr"),
        "class": "mixed", "phases": [("city", 0.0, 300.0), ("highway", 300.0, 1e9)],
        "description": "0-300 s stop-go between 0 and 50 km/h, 300-600 s cruise at 100-120 km/h",
    },
}


# --------------------------------------------------------------------------- road geometry

def lane_half_widths(xodr_path: str) -> dict:
    """lane id -> half the lane width (m), from the first lane section of the first road.

    Widths are constant along the straight roads used here; the value at the start of the lane is used.
    """
    root = ET.parse(xodr_path).getroot()
    road = root.find("road")
    sec = road.find("lanes").find("laneSection")
    out = {}
    for side in ("left", "center", "right"):
        el = sec.find(side)
        if el is None:
            continue
        for lane in el.findall("lane"):
            w = lane.find("width")
            if w is not None:
                out[int(lane.get("id"))] = float(w.get("a")) / 2.0
    return out


# --------------------------------------------------------------------------- CSV (esmini --csv_logger)

_FIELD = re.compile(r"^#(\d+) (.+)$")


def _short(field: str) -> str:
    return re.sub(r"\s*\[[^\]]*\]\s*$", "", field).strip()


def parse_csv(path: str, ego_name: str = "Ego") -> dict:
    """Read one esmini CSV log and return the ego track as parallel lists (truth, 0.05 s grid).

    Keys: t, speed (m/s), accel (m/s^2), s (m), t_lat (m), lane_id, lane_offset (m), heading_rel (rad),
    collision_other (list of other entity names per sample; empty list when none), name.
    """
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    head_i = next(i for i, r in enumerate(rows) if r and r[0].strip() == "Index [-]")
    head = [h.strip() for h in rows[head_i]]
    cols = {}
    names = {}
    for j, h in enumerate(head):
        m = _FIELD.match(h)
        if m:
            cols[(int(m.group(1)), _short(m.group(2)))] = j
    ids = sorted({k for k, _ in cols})
    data = [r for r in rows[head_i + 1:] if r and r[0].strip().isdigit()]
    if not data:
        raise ValueError(f"{path}: no data rows")
    # Entity names are per-row values; take them from the first row.
    for k in ids:
        names[k] = data[0][cols[(k, "Entity_Name")]].strip()
    ego_k = next((k for k in ids if names[k] == ego_name), None)
    if ego_k is None:
        raise ValueError(f"{path}: no entity named {ego_name!r}; found {sorted(names.values())}")

    def g(r, k, f):
        return r[cols[(k, f)]]

    tr = {"t": [], "speed": [], "accel": [], "s": [], "t_lat": [], "lane_id": [], "lane_offset": [],
          "heading_rel": [], "collision_other": [], "name": ego_name}
    id_to_name = {}
    for k in ids:
        id_to_name[int(data[0][cols[(k, "Entity_ID")]].strip() or 0)] = names[k]
    for r in data:
        tr["t"].append(float(r[1]))
        tr["speed"].append(float(g(r, ego_k, "Current_Speed")))
        tr["accel"].append(float(g(r, ego_k, "Acc_X")))
        tr["s"].append(float(g(r, ego_k, "Distance_Travelled_Along_Road_Segment")))
        tr["t_lat"].append(float(g(r, ego_k, "Lateral_Distance_Lanem")))
        tr["lane_id"].append(int(float(g(r, ego_k, "lane_id"))))
        tr["lane_offset"].append(float(g(r, ego_k, "lane_offset")))
        tr["heading_rel"].append(float(g(r, ego_k, "Relative_Heading_Angle")))
        ids_txt = g(r, ego_k, "collision_ids").strip()
        others = []
        for tok in re.findall(r"-?\d+", ids_txt):
            others.append(id_to_name.get(int(tok), f"entity{tok}"))
        tr["collision_other"].append(others)
    return tr


# --------------------------------------------------------------------------- event detection

def detect_events(tr: dict, half_width: dict, ego_speed_unit: float = 3.6) -> list:
    """Derive HARD_BRAKE, LANE_DEPARTURE and COLLISION events from the 0.05 s truth track.

    Returns dicts {"event", "t", "speed_kmh", ...} sorted by time. One event per episode.
    """
    evs = []
    n = len(tr["t"])
    braking = False
    departed = False
    in_collision = False
    for i in range(n):
        t = tr["t"][i]
        v_kmh = tr["speed"][i] * ego_speed_unit
        a = tr["accel"][i]
        # HARD_BRAKE: rising edge of acceleration below the threshold.
        if a < HARD_BRAKE_MS2 and not braking:
            evs.append({"event": "HARD_BRAKE", "t": t, "speed_kmh": round(v_kmh, 3), "decel_ms2": round(a, 3)})
        braking = a < HARD_BRAKE_MS2
        # LANE_DEPARTURE: the offset beyond the half-width of the lane the ego is in, with the lane unchanged.
        lane = tr["lane_id"][i]
        lane_changed = i > 0 and tr["lane_id"][i - 1] != lane
        hw = half_width.get(lane)
        outside = hw is not None and abs(tr["lane_offset"][i]) > hw
        if outside and not departed and not lane_changed:
            evs.append({"event": "LANE_DEPARTURE", "t": t, "speed_kmh": round(v_kmh, 3), "lane_id": lane,
                        "offset_m": round(tr["lane_offset"][i], 3)})
            departed = True
        elif not outside:
            departed = False
        # COLLISION: rising edge of a non-empty collision list.
        coll = bool(tr["collision_other"][i])
        if coll and not in_collision:
            evs.append({"event": "COLLISION", "t": t, "speed_kmh": round(v_kmh, 3),
                        "other": tr["collision_other"][i][0]})
        in_collision = coll
    return evs


# --------------------------------------------------------------------------- energy model

def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def energy_run(tr: dict, phases: list, name: str, noise: bool = True) -> dict:
    """Feed the ego motion through the engine's EV model at 1 s steps (mean speed and accel per second).

    Returns {"records": [...], "by_phase": {...}, "final": {...}, "seconds": int}.
    Records here are the vhal state records and the 1 s energy steps; canfd records are built by the caller.
    """
    veh = dict(E.VEHICLE_DEFAULTS)
    st = E._State(veh)
    st.ambient = AMBIENT_C
    st.hvac_kw = HVAC_KW
    st.headwind = 0.0
    st.temp = PACK_START_C
    st.pump_on = True
    st.driving = True
    st.tyre_bar = veh["nominal_bar"]
    nrng = random.Random(f"{name}:esmini-noise")

    def nz(key):
        return nrng.gauss(0.0, E.NOISE[key]) if noise else 0.0

    t_end = tr["t"][-1]
    seconds = int(math.floor(t_end + 1e-9))
    phase_acc = {p[0]: {"energy": 0.0, "km": 0.0, "seconds": 0} for p in phases}
    recs = []
    vhal_every = int(round(VHAL_PERIOD_S))
    for k in range(seconds):
        lo = bisect.bisect_left(tr["t"], k - 1e-9)
        hi = bisect.bisect_left(tr["t"], k + 1 - 1e-9)
        v = _mean(tr["speed"][lo:hi])
        a = _mean(tr["accel"][lo:hi])
        st.v_ms = v
        st.accel = a
        st.speed_kmh = v * 3.6
        st.in_highway = _phase_of(phases, k) == "highway"
        e_kwh, km, p_drive = E._drive_second(st, veh, 0.0)
        st.e_ema += (e_kwh - st.e_ema) / veh["energy_tau_s"]
        st.d_ema += (km - st.d_ema) / veh["energy_tau_s"]
        st.range_km = st.soc_kwh * st.d_ema / max(st.e_ema, 1e-9)
        # Pack temperature: the engine's pack_update for a driving second (dt = 1 s).
        q = veh["heat_fraction"] * abs(p_drive)
        h = veh["h_pump_on_w_per_k"] if st.pump_on else veh["h_pump_off_w_per_k"]
        c = veh["pack_c_kj_per_k"] * 1000.0
        st.temp += (q - h * (st.temp - (st.ambient + 5.0))) / c
        ph = _phase_of(phases, k)
        phase_acc[ph]["energy"] += e_kwh
        phase_acc[ph]["km"] += km
        phase_acc[ph]["seconds"] += 1
        if (k + 1) % vhal_every == 0:
            ts_t = float(k + 1)
            soc = st.soc_kwh / veh["capacity_kwh"] * 100.0
            recs.append(("vhal", ts_t, "Vehicle.Powertrain.TractionBattery.StateOfCharge.Current", soc + nz("soc_pct"), "%"))
            recs.append(("vhal", ts_t, "Vehicle.Powertrain.TractionBattery.Temperature", st.temp + nz("temp_c"), "°C"))
            recs.append(("vhal", ts_t, "Vehicle.Powertrain.Range", st.range_km + nz("range_km"), "km"))
            cons = (st.e_ema / st.d_ema * 100.0) if st.d_ema > 1e-9 else 0.0
            recs.append(("vhal", ts_t, "Vehicle.Demo.Energy.ConsumptionPer100km", cons + nz("energy"), "kWh/100 km"))
            recs.append(("vhal", ts_t, "Vehicle.Exterior.AirTemperature", st.ambient + nz("ambient_c"), "°C"))
            recs.append(("vhal", ts_t, "Vehicle.Demo.Hvac.Power", st.hvac_kw * 1000.0 + nz("hvac_w"), "W"))
            recs.append(("vhal", ts_t, "Vehicle.Chassis.Axle.Row1.Wheel.Left.Tire.Pressure", st.tyre_bar * 100.0 + nz("tyre_kpa"), "kPa"))
    by_phase = {}
    for ph, a in phase_acc.items():
        by_phase[ph] = {
            "seconds": a["seconds"],
            "distance_km": round(a["km"], 4),
            "energy_kwh": round(a["energy"], 5),
            "kwh_per_100km": round(a["energy"] / a["km"] * 100.0, 3) if a["km"] > 0.01 else None,
        }
    final = {"soc_pct": round(st.soc_kwh / veh["capacity_kwh"] * 100.0, 3),
             "pack_temp_c": round(st.temp, 3), "range_km": round(st.range_km, 3)}
    return {"vhal": recs, "by_phase": by_phase, "final": final, "seconds": seconds}


def _phase_of(phases: list, k: float) -> str:
    for name, lo, hi in phases:
        if lo <= k < hi:
            return name
    return phases[-1][0]


# --------------------------------------------------------------------------- timeline

def _sig(ts, proto, path, value, unit):
    return {"ts": round(ts, 3), "protocol": proto,
            "payload": {"vss": path, "value": round(float(value), 3), "unit": unit}}


def build_timeline(tr: dict, events: list, energy: dict, scenario: str, klass: str,
                   noise: bool = True) -> list:
    """Neutral timeline records (schema.md), sorted by ts. t is seconds from the scenario start."""
    base = E.BASE_TS
    nrng = random.Random(f"{scenario}:esmini-canfd")
    recs = [{"ts": round(base, 3), "protocol": "vhal",
             "payload": {"event": "TRIP_START", "trip_id": f"esmini-{scenario}", "class": klass}}]
    last_emit = -1e9
    for i in range(len(tr["t"])):
        t = tr["t"][i]
        if t - last_emit < CANFD_PERIOD_S - 1e-9:
            continue
        last_emit = t
        ts = base + t
        v_kmh = tr["speed"][i] * 3.6
        a = tr["accel"][i]
        if noise:
            v_kmh += nrng.gauss(0.0, E.NOISE["speed_kmh"])
            a += nrng.gauss(0.0, E.NOISE["accel_ms2"])
        recs.append(_sig(ts, "canfd", E.SIG["speed"][0], v_kmh, E.SIG["speed"][1]))
        recs.append(_sig(ts, "canfd", E.SIG["accel"][0], a, E.SIG["accel"][1]))
        recs.append(_sig(ts, "canfd", ESM_SIG["road_s"][0], tr["s"][i], ESM_SIG["road_s"][1]))
        recs.append(_sig(ts, "canfd", ESM_SIG["road_t"][0], tr["t_lat"][i], ESM_SIG["road_t"][1]))
        recs.append(_sig(ts, "canfd", ESM_SIG["lane_id"][0], tr["lane_id"][i], ESM_SIG["lane_id"][1]))
        recs.append(_sig(ts, "canfd", ESM_SIG["lane_offset"][0], tr["lane_offset"][i], ESM_SIG["lane_offset"][1]))
        recs.append(_sig(ts, "canfd", ESM_SIG["heading_rel"][0], tr["heading_rel"][i], ESM_SIG["heading_rel"][1]))
    for proto, t, path, value, unit in energy["vhal"]:
        recs.append(_sig(base + t, proto, path, value, unit))
    for ev in events:
        payload = {k: v for k, v in ev.items() if k != "t"}
        payload = {"event": payload.pop("event"), **payload}
        recs.append({"ts": round(base + ev["t"], 3), "protocol": "adas", "payload": payload})
    end = base + tr["t"][-1]
    recs.append({"ts": round(end, 3), "protocol": "vhal",
                 "payload": {"event": "TRIP_END", "trip_id": f"esmini-{scenario}"}})
    recs.sort(key=lambda r: r["ts"])
    return recs


def esmini_version() -> str:
    try:
        with open(os.path.join(os.path.dirname(esmini_binary()), "..", "version.txt"), encoding="utf-8") as fh:
            m = re.search(r'ESMINI_GIT_TAG="([^"]+)"', fh.read())
            return m.group(1) if m else "unknown"
    except (RuntimeError, OSError):
        return "unknown"


def make_oracle(name: str, res: dict, osc_name: str) -> dict:
    """Ground-truth answers from the bridge's internal state (the 0.05 s track and the energy run)."""
    ev_summary = {}
    for e in res["events"]:
        d = ev_summary.setdefault(e["event"], {"count": 0, "t_s": [], "speed_kmh": []})
        d["count"] += 1
        d["t_s"].append(round(e["t"], 3))
        d["speed_kmh"].append(e["speed_kmh"])
    for typ in ("HARD_BRAKE", "LANE_DEPARTURE", "COLLISION"):
        ev_summary.setdefault(typ, {"count": 0, "t_s": [], "speed_kmh": []})
    return {
        "scenario": name,
        "source": {"simulator": "esmini", "version": esmini_version(), "xosc": osc_name,
                   "fixed_timestep_s": DT, "bridge": ENGINE_TAG},
        "duration_s": round(res["duration_s"], 3),
        "samples": res["samples"],
        "events": ev_summary,
        "energy_by_phase": res["energy"]["by_phase"],
        "final": res["energy"]["final"],
        "thresholds": {"hard_brake_decel_ms2": -HARD_BRAKE_MS2},
    }


def write_jsonl(records: list, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, separators=(",", ":"), ensure_ascii=False))
            fh.write("\n")


# --------------------------------------------------------------------------- esmini run

def esmini_binary() -> str:
    home = os.environ.get("ESMINI_HOME")
    if not home:
        raise RuntimeError("ESMINI_HOME is not set (point it at the unpacked esmini release directory)")
    exe = os.path.join(home, "bin", "esmini")
    if not os.path.exists(exe):
        raise RuntimeError(f"no esmini binary at {exe}")
    return exe


def run_esmini(osc: str, csv_out: str, log_out: str, timeout_s: float = 600.0) -> float:
    """Run esmini headless at the fixed step; returns wall seconds. Raises on a non-zero exit."""
    exe = esmini_binary()
    os.makedirs(os.path.dirname(os.path.abspath(csv_out)), exist_ok=True)
    cmd = [exe, "--osc", os.path.abspath(osc), "--headless", "--fixed_timestep", str(DT),
           "--csv_logger", os.path.abspath(csv_out), "--logfile_path", os.path.abspath(log_out),
           "--disable_stdout", "--collision"]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(osc)), capture_output=True, text=True,
                          timeout=timeout_s)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"esmini exited {proc.returncode}: {proc.stderr[-500:]}")
    return wall


# --------------------------------------------------------------------------- driver

def process(csv_path: str, xodr_path: str, scenario: str, klass: str, phases: list,
            out_path: str | None = None, noise: bool = True) -> dict:
    tr = parse_csv(csv_path)
    hw = lane_half_widths(xodr_path)
    events = detect_events(tr, hw)
    energy = energy_run(tr, phases, scenario, noise=noise)
    records = build_timeline(tr, events, energy, scenario, klass, noise=noise)
    if out_path:
        write_jsonl(records, out_path)
    return {"records": records, "events": events, "energy": energy, "duration_s": tr["t"][-1],
            "samples": len(tr["t"]), "trace": tr}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), help="run this scenario with esmini")
    ap.add_argument("--csv", help="use an existing esmini CSV instead of running esmini")
    ap.add_argument("--xodr", help="OpenDRIVE road for the CSV (default: the scenario's road)")
    ap.add_argument("--klass", default="highway", help="trip class label when --csv is used")
    ap.add_argument("--workdir", default=os.path.join(HERE, "out", "esmini"),
                    help="where esmini writes its CSV and log")
    ap.add_argument("--out", help="timeline JSONL path (default: <workdir>/<scenario>.jsonl)")
    ap.add_argument("--oracle", help="also write the oracle JSON here (scenarios/oracles/esmini_<name>.json)")
    ap.add_argument("--no-noise", action="store_true")
    args = ap.parse_args(argv)
    if not args.scenario and not args.csv:
        ap.error("give --scenario or --csv")
    if args.scenario:
        spec = SCENARIOS[args.scenario]
        name, klass, phases = args.scenario, spec["class"], spec["phases"]
        xodr = args.xodr or spec["xodr"]
        csv_path = os.path.join(args.workdir, f"{name}.csv")
        wall = run_esmini(spec["xosc"], csv_path, os.path.join(args.workdir, f"{name}.log"))
        print(json.dumps({"esmini_wall_s": round(wall, 3), "csv": csv_path}))
    else:
        name = os.path.splitext(os.path.basename(args.csv))[0]
        csv_path = args.csv
        xodr = args.xodr or SCENARIOS["cut_in_hard_brake"]["xodr"]
        klass, phases = args.klass, [("highway", 0.0, 1e9)]
    out = args.out or os.path.join(args.workdir, f"{name}.jsonl")
    res = process(csv_path, xodr, name, klass, phases, out_path=out, noise=not args.no_noise)
    if args.oracle:
        osc_name = os.path.basename(SCENARIOS[args.scenario]["xosc"]) if args.scenario else os.path.basename(csv_path)
        with open(args.oracle, "w", encoding="utf-8") as fh:
            json.dump(make_oracle(name, res, osc_name), fh, indent=1, sort_keys=True)
            fh.write("\n")
    print(json.dumps({"scenario": name, "records": len(res["records"]), "samples": res["samples"],
                      "events": [e["event"] for e in res["events"]], "out": out}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
