"""CARLA bridge: maps CARLA ego-vehicle telemetry onto the neutral timeline (scenarios/schema.md).

Status: INTERFACE ONLY on this machine. CARLA 0.9.15 is not installed. The laptop has 3.4 GB free
on /home and the CARLA package is about 20 GB, so the spike was not attempted (rule: skip when
free space is under 40 GB). The mapping below is exercised by tests/test_scenarios_carla.py with
synthetic frames; the live path (record_scenario) has never run against a CARLA server.

Mapping (CARLA -> timeline key -> protocol):
  vehicle.get_velocity()          -> Vehicle.Speed (km/h, 10 Hz)                        canfd
  vehicle.get_acceleration().x    -> projected on heading -> Vehicle.Acceleration.Longitudinal  canfd
  vehicle.get_control().throttle  -> Vehicle.Driver.AcceleratorPedalPosition (%)        canfd
  vehicle.get_control().brake     -> Vehicle.Demo.Brake.PedalPosition (%)               canfd
  vehicle.get_control().steer     -> Vehicle.Chassis.SteeringWheel.Angle (deg = steer * max_steer_deg)  canfd
  sensor.other.collision          -> {"event": "COLLISION", "impulse_ns", "other"}      adas
  sensor.other.lane_invasion      -> {"event": "LANE_DEPARTURE", "markings"}            adas
  derived: decel < -6 m/s^2       -> {"event": "HARD_BRAKE", "decel_ms2"}               adas
CARLA provides kinematics only. There is no battery model in CARLA, so state of charge, pack
temperature, range and energy are NOT mapped from CARLA; a scenario that needs them must keep the
engine's battery model and use CARLA only for the driving profile.

Usage (needs the CARLA Python API and a running server; not run here):
    python3 -m scenarios.carla_bridge --host 127.0.0.1 --port 2000 --scenario hard_brake \
        --out scenarios/out/carla_hard_brake.jsonl
    python3 -m scenarios.carla_bridge --self-test     # mapping only, no CARLA needed
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scenarios import engine as E  # noqa: E402

HARD_BRAKE_MS2 = -6.0


def frame_to_records(ts: float, frame: dict, prev: dict | None = None) -> list:
    """Map one CARLA sample to timeline records. Pure function, no CARLA import.

    frame keys (all optional except speed_mps):
      speed_mps, accel_long_mps2, throttle (0..1), brake (0..1), steer (-1..1),
      max_steer_deg (default 70), collisions [{"impulse_ns", "other"}], lane_invasions [{"markings"}]
    prev: the previous frame's dict (used to derive hard braking from speed change).
    """
    out = []

    def sig(key, value):
        name, unit, proto = E.SIG[key]
        out.append({"ts": round(ts, 3), "protocol": proto,
                    "payload": {"vss": name, "value": round(float(value), 3), "unit": unit}})

    v_kmh = float(frame["speed_mps"]) * 3.6
    sig("speed", v_kmh)
    if "accel_long_mps2" in frame:
        sig("accel", frame["accel_long_mps2"])
    if "throttle" in frame:
        sig("throttle", 100.0 * float(frame["throttle"]))
    if "brake" in frame:
        sig("brake", 100.0 * float(frame["brake"]))
    if "steer" in frame:
        sig("steer", float(frame["steer"]) * float(frame.get("max_steer_deg", 70.0)))

    for c in frame.get("collisions", []) or []:
        out.append({"ts": round(ts, 3), "protocol": "adas",
                    "payload": {"event": "COLLISION", "impulse_ns": c.get("impulse_ns"),
                                "other": c.get("other"), "speed_kmh": round(v_kmh, 2)}})
    for li in frame.get("lane_invasions", []) or []:
        out.append({"ts": round(ts, 3), "protocol": "adas",
                    "payload": {"event": "LANE_DEPARTURE", "markings": li.get("markings", []),
                                "speed_kmh": round(v_kmh, 2)}})
    if prev is not None and "dt_s" in frame and frame["dt_s"] > 0:
        decel = (float(frame["speed_mps"]) - float(prev["speed_mps"])) / float(frame["dt_s"])
        if decel <= HARD_BRAKE_MS2:
            out.append({"ts": round(ts, 3), "protocol": "adas",
                        "payload": {"event": "HARD_BRAKE", "decel_ms2": round(decel, 3),
                                    "speed_kmh": round(v_kmh, 2)}})
    return out


def self_test() -> dict:
    """Map a synthetic 3-frame snippet (1 s apart): cruise, then a 6.8 m/s^2 stop with a collision
    and a lane invasion. Used by the unit tests; needs no CARLA."""
    frames = [
        {"speed_mps": 27.8, "accel_long_mps2": 0.0, "throttle": 0.4, "brake": 0.0, "steer": 0.0, "dt_s": 1.0},
        {"speed_mps": 26.8, "accel_long_mps2": -1.0, "throttle": 0.0, "brake": 0.1, "steer": 0.02, "dt_s": 1.0,
         "collisions": [{"impulse_ns": 1200.0, "other": "static.prop.streetsign"}]},
        {"speed_mps": 20.0, "accel_long_mps2": -6.8, "throttle": 0.0, "brake": 1.0, "steer": 0.05, "dt_s": 1.0,
         "lane_invasions": [{"markings": ["Broken"]}]},
    ]
    recs = []
    prev = None
    for i, f in enumerate(frames):
        recs.extend(frame_to_records(1790812800.0 + i, f, prev))
        prev = f
    return {"records": recs, "frames": len(frames)}


SCENARIOS = {
    # name: (town substring, seconds, description)
    "hard_brake": ("Town10", 180.0, "autopilot; static obstacle 35 m ahead at t=60 s; forced 3 s full brake at t=66 s"),
    "lane_departure": ("Town03", 150.0, "autopilot; takeover at t=30 s; 5 s steering drift; autopilot resumes"),
    "mixed_drive": ("Town04", 600.0, "autopilot for 10 min with NPC traffic (Town04 includes highway sections)"),
}
NPC_VEHICLES = {"hard_brake": 15, "lane_departure": 15, "mixed_drive": 30}
TM_PORT = 8000
SAMPLE_EVERY_TICKS = 2          # 0.05 s fixed delta -> telemetry at 10 Hz
MAX_STEER_DEG = 70.0


def _resolve_map(client, substring: str) -> str:
    names = client.get_available_maps()
    hits = [n for n in names if substring in n]
    if not hits:
        raise RuntimeError(f"no CARLA map containing {substring!r}; available: {names}")
    return sorted(hits)[0]


def record_scenario(host: str, port: int, scenario: str, out_path: str, seconds: float | None = None,
                    seed: int = 7, delta: float = 0.05, tm_port: int = TM_PORT) -> dict:
    """Live recording on a running CARLA server (synchronous mode, fixed delta).

    Writes the neutral timeline JSONL to out_path (records sorted by ts, epoch base E.BASE_TS) and a
    metadata JSON next to it (out_path with .meta.json). Returns the metadata dict.
    Requires the CARLA Python API; raises RuntimeError when it is missing.
    """
    try:
        import carla
    except ImportError as exc:
        raise RuntimeError(
            "CARLA Python API not installed. Install the CARLA 0.9.15 wheel from the official "
            "release (carla.org or github.com/carla-simulator/carla) on a machine with at least "
            "40 GB free. This module does not download it.") from exc
    import queue
    import random
    import time

    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {sorted(SCENARIOS)}")
    town_sub, default_s, desc = SCENARIOS[scenario]
    duration = float(seconds if seconds is not None else default_s)
    rng = random.Random(seed)

    client = carla.Client(host, port)
    client.set_timeout(120.0)
    town = _resolve_map(client, town_sub)
    world = client.load_world(town)
    orig = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = delta
    settings.no_rendering_mode = True   # physics and non-render sensors only; no camera sensors attached
    world.apply_settings(settings)
    tm = client.get_trafficmanager(tm_port)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(seed)

    actors = []
    collisions_q: queue.Queue = queue.Queue()
    lanes_q: queue.Queue = queue.Queue()
    lib = world.get_blueprint_library()
    bp = lib.find("vehicle.tesla.model3")
    spawns = world.get_map().get_spawn_points()
    ego = None
    t0 = time.time()
    counts = {"collisions": 0, "lane_invasions": 0, "hard_brake_events": 0}
    records_path = out_path
    try:
        ego = world.spawn_actor(bp, rng.choice(spawns))
        actors.append(ego)
        col_bp = lib.find("sensor.other.collision")
        lane_bp = lib.find("sensor.other.lane_invasion")
        col = world.spawn_actor(col_bp, carla.Transform(), attach_to=ego)
        lane = world.spawn_actor(lane_bp, carla.Transform(), attach_to=ego)
        actors += [col, lane]
        col.listen(lambda ev: collisions_q.put(ev))
        lane.listen(lambda ev: lanes_q.put(ev))

        npc_bps = [b for b in lib.filter("vehicle.*") if b.has_attribute("number_of_wheels")
                   and int(b.get_attribute("number_of_wheels")) == 4]
        n_npc = NPC_VEHICLES[scenario]
        for sp in rng.sample(spawns[1:], min(len(spawns) - 1, n_npc * 2)):
            if sum(1 for a in actors if a.type_id.startswith("vehicle.")) - 1 >= n_npc:
                break
            npc = world.try_spawn_actor(rng.choice(npc_bps), sp)
            if npc is not None:
                npc.set_autopilot(True, tm_port)
                actors.append(npc)
        ego.set_autopilot(True, tm_port)
        world.tick()

        obstacle = None
        n_ticks = int(round(duration / delta))
        samples = []
        prev = None
        for i in range(n_ticks):
            t = (i + 1) * delta
            # scripted events, keyed on simulated time
            if scenario == "hard_brake":
                if obstacle is None and t >= 60.0:
                    wp = world.get_map().get_waypoint(ego.get_location())
                    ahead = wp.next(35.0)
                    if ahead:
                        tr = ahead[0].transform
                        tr.location.z += 0.5
                        obstacle = world.try_spawn_actor(lib.find("vehicle.audi.a2"), tr)
                        if obstacle is not None:
                            actors.append(obstacle)
                if 66.0 <= t < 69.0:
                    ego.set_autopilot(False, tm_port)
                    ego.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0))
                elif abs(t - 69.0) < delta / 2:
                    ego.set_autopilot(True, tm_port)
            elif scenario == "lane_departure":
                if abs(t - 30.0) < delta / 2:
                    ego.set_autopilot(False, tm_port)
                if 30.0 <= t < 35.0:
                    ego.apply_control(carla.VehicleControl(throttle=0.35, brake=0.0, steer=0.25))
                if abs(t - 35.0) < delta / 2:
                    ego.set_autopilot(True, tm_port)
            world.tick()
            if (i + 1) % SAMPLE_EVERY_TICKS:
                # drain events so they are not stuck in the queue; attached to the next sample
                continue
            vel = ego.get_velocity()
            acc = ego.get_acceleration()
            fwd = ego.get_transform().get_forward_vector()
            ctl = ego.get_control()
            col_list, lane_list = [], []
            while not collisions_q.empty():
                ev = collisions_q.get()
                imp = ev.normal_impulse
                col_list.append({"impulse_ns": round(float((imp.x ** 2 + imp.y ** 2 + imp.z ** 2) ** 0.5), 3),
                                 "other": ev.other_actor.type_id})
                counts["collisions"] += 1
            while not lanes_q.empty():
                ev = lanes_q.get()
                lane_list.append({"markings": [str(m.type) for m in ev.crossed_lane_markings]})
                counts["lane_invasions"] += 1
            frame = {
                "speed_mps": (vel.x ** 2 + vel.y ** 2 + vel.z ** 2) ** 0.5,
                "accel_long_mps2": acc.x * fwd.x + acc.y * fwd.y + acc.z * fwd.z,
                "throttle": ctl.throttle, "brake": ctl.brake, "steer": ctl.steer,
                "max_steer_deg": MAX_STEER_DEG,
                "collisions": col_list, "lane_invasions": lane_list,
                "dt_s": delta * SAMPLE_EVERY_TICKS,
            }
            samples.append((t, frame, prev))
            prev = frame
        records = []
        for t, frame, p in samples:
            records.extend(frame_to_records(E.BASE_TS + t, frame, p))
        for r in records:
            if r["protocol"] == "adas" and r["payload"].get("event") == "HARD_BRAKE":
                counts["hard_brake_events"] += 1
        records.sort(key=lambda r: r["ts"])
        os.makedirs(os.path.dirname(os.path.abspath(records_path)), exist_ok=True)
        with open(records_path, "w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r, separators=(",", ":")) + "\n")
        meta = {
            "carla_version": carla.__version__ if hasattr(carla, "__version__") else "0.9.15",
            "scenario": scenario, "description": desc, "town": town, "seed": seed,
            "delta_s": delta, "telemetry_period_s": delta * SAMPLE_EVERY_TICKS,
            "sim_duration_s": round(n_ticks * delta, 3), "wall_s": round(time.time() - t0, 1),
            "ticks": n_ticks, "records": len(records), "counts": counts,
            "ego_blueprint": bp.id, "obstacle_spawned": obstacle is not None,
            "base_ts": E.BASE_TS,
        }
        with open(out_path.replace(".jsonl", "") + ".meta.json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=1)
        return meta
    finally:
        try:
            tm.set_synchronous_mode(False)
            world.apply_settings(orig)
        except Exception:
            pass
        for a in reversed(actors):
            try:
                a.destroy()
            except Exception:
                pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--scenario", default="hard_brake")
    ap.add_argument("--out")
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    if args.self_test:
        res = self_test()
        print(json.dumps(res, indent=1))
        return 0
    if not args.out:
        ap.error("--out is required for a live recording")
    try:
        print(json.dumps(record_scenario(args.host, args.port, args.scenario, args.out,
                                         seconds=args.seconds, seed=args.seed)))
    except (RuntimeError, NotImplementedError) as exc:
        print(f"carla_bridge: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
