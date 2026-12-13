"""Convert a neutral scenario timeline into the ingest replay format (ingest/replay.py).

    python3 -m scenarios.to_ingest --timeline scenarios/out/dtc_storm_someip_outage.jsonl \
        --out scenarios/out/dtc_storm_someip_outage.ingest.jsonl

The neutral timeline (scenarios/schema.md) stays the source of truth. This module only renames and
reshapes records for the adapters' payload formats. Output ts is seconds from the timeline start
(the replay adds the store clock). A neutral key with no adapter field is not written; it is
counted under `unmapped` in the returned report, so a gap is always visible. A converted run of
the seven scenarios has zero unmapped keys (see the report).

Routing (neutral protocol -> adapter that carries it):
- canfd speed -> can_fd PT_Vehicle.vehicle_speed.
- canfd acceleration, steering, accelerator, brake -> can_fd VCU_Dynamics (one frame per tick,
  sent only when all four are present in the tick; a partial tick is counted, not padded).
- vhal state of charge + pack temperature, same tick -> can_fd BMS_Status (one frame; a tick with
  only one of the two is counted, not padded). The schema names protocol vhal for these; the
  DBC carries them, as before.
- vhal energy + HVAC power, same tick -> can_fd BMS_Energy (same rule). The schema names vhal;
  the brief puts both on CAN-FD.
- vhal range -> VHAL RANGE_REMAINING (m; km x 1000).
- vhal ambient -> VHAL ENV_OUTSIDE_TEMPERATURE (degC).
- vhal front-left tyre pressure -> VHAL TIRE_PRESSURE area 1 (kPa).
- vhal scenario markers: TRIP_START / TRIP_END -> VENDOR_TRIP_STATE (area = trip number, value =
  class code); BATTERY_OVERHEAT_WARN -> VENDOR_BATTERY_OVERHEAT_WARN; CHARGE_COMPLETE ->
  VENDOR_CHARGE_COMPLETE. These are project-local vendor properties (not AAOS IDs).
- someip BatteryManagement and ChassisControl: up -> offer, down with cause StopOffer ->
  stop_offer. The offer TTL is the 3-byte maximum so the service stays up for the whole
  timeline; outages are only the explicit StopOffer records. BatteryManagement is 0x4010,
  ChassisControl is 0x4020 (project-local assignment, see ingest/someip.py).
- uds DTC records -> one uds record per DTC. status int = testFailed 1 | pendingDTC 4 |
  confirmedDTC 8. freeze: battery_temp_c -> temp_c, soc_pct -> soc_pct, speed_kmh -> speed_kmh,
  ambient_c -> ambient_c (DIDs in ingest/uds.py).
- qnx slog2_error -> one line: bufset = source, sev = ERR, message with the sequence number.
- adas ADAS_DISENGAGE -> adas ADAS_DISENGAGE with feature, reason (driver_override,
  sensor_blocked and lane_lines_lost are adapter reasons now, so no approximation) and speed.
- adas SENSOR_BLOCKED -> adas SENSOR_BLOCKED with sensor (no speed in the timeline).
- camera lane_lines_lost -> camera CAMERA_TRIGGER with trigger ADAS_DISENGAGE and confidence.
  The frame digest is a SYNTHETIC sha256 of camera id and timestamp (the scenario has no frames).

CARLA bridge events (scenarios/carla_bridge.py) are mapped in _carla_adas() only, so another
branch can change that table without touching the scenario mapping. Its mappings are still
approximations: HARD_BRAKE -> AEB_ACTIVATION (emergency_brake; the brake is scripted),
LANE_DEPARTURE -> LANE_DEPARTURE_WARNING (lane_departure), COLLISION -> COLLISION (collision).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scenarios import engine as E  # noqa: E402

PT_SPEED_MAX = 300.0
BMS_SOC_RANGE = (0.0, 100.0)
BMS_TEMP_RANGE = (-40.0, 120.0)
DTC_TEMP_RANGE = (-40.0, 215.0)   # freeze raw = temp + 40 must fit one byte
DTC_SOC_RANGE = (0.0, 255.0)
DTC_SPEED_RANGE = (0.0, 255.0)    # freeze raw = km/h must fit one byte
DTC_AMBIENT_RANGE = (-40.0, 215.0)
ACCEL_RANGE = (-20.0, 20.0)       # VCU_Dynamics accel_long
STEER_RANGE = (-780.0, 780.0)
PEDAL_RANGE = (0.0, 100.0)
HVAC_RANGE = (0.0, 20000.0)       # BMS_Energy hvac_power (W)
ENERGY_RANGE = (0.0, 600.0)       # BMS_Energy energy_consumption (kWh/100 km)
SOMEIP_SERVICE = {"BatteryManagement": 16400, "ChassisControl": 16416}   # 0x4010, 0x4020
SOMEIP_TTL_MAX = 0xFFFFFF
ADAS_REASON = {"driver_override": "driver_override", "sensor_blocked": "sensor_blocked",
               "lane_lines_lost": "lane_lines_lost"}
DTC_STATUS_BITS = {"testFailed": 1, "pendingDTC": 4, "confirmedDTC": 8}
FREEZE_KEYS = {"battery_temp_c": "temp_c", "soc_pct": "soc_pct", "speed_kmh": "speed_kmh",
               "ambient_c": "ambient_c"}
FREEZE_RANGE = {"temp_c": DTC_TEMP_RANGE, "soc_pct": DTC_SOC_RANGE, "speed_kmh": DTC_SPEED_RANGE,
                "ambient_c": DTC_AMBIENT_RANGE}
TRIP_CLASS_CODE = {"end": 0, "city": 1, "highway": 2, "mixed": 3}
TRIP_ID = re.compile(r"^d(\d{2})-t(\d+)$")
VHAL_TRIP_STATE = 0
# CARLA bridge events -> adapter ADAS events (approximations; see the module docstring)
CARLA_ADAS = {
    "HARD_BRAKE": ("AEB_ACTIVATION", "emergency_brake"),
    "LANE_DEPARTURE": ("LANE_DEPARTURE_WARNING", "lane_departure"),
    "COLLISION": ("COLLISION", "collision"),
}

# CAN-FD frames built from several neutral signals: message -> {neutral key: DBC signal}
FRAME_GROUPS = {
    "VCU_Dynamics": {"accel": "accel_long", "steer": "steer_angle",
                     "throttle": "accel_pedal", "brake": "brake_pedal"},
    "BMS_Energy": {"hvac": "hvac_power", "energy": "energy_consumption"},
}
FRAME_RANGES = {
    "accel_long": ACCEL_RANGE, "steer_angle": STEER_RANGE, "accel_pedal": PEDAL_RANGE,
    "brake_pedal": PEDAL_RANGE, "hvac_power": HVAC_RANGE, "energy_consumption": ENERGY_RANGE,
}
# neutral vss path -> neutral key, for the signals that go on CAN-FD via FRAME_GROUPS
CANFD_KEY = {
    E.SIG["accel"][0]: "accel", E.SIG["steer"][0]: "steer", E.SIG["throttle"][0]: "throttle",
    E.SIG["brake"][0]: "brake", E.SIG["hvac"][0]: "hvac", E.SIG["energy"][0]: "energy",
}
VHAL_PROP_FOR = {E.SIG["range"][0]: "RANGE_REMAINING", E.SIG["ambient"][0]: "ENV_OUTSIDE_TEMPERATURE",
                 E.SIG["tyre"][0]: "TIRE_PRESSURE"}
WHEEL_LEFT_FRONT = 1


def _clamp(v: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, float(v)))


def _status_int(status: dict) -> int:
    return sum(bit for name, bit in DTC_STATUS_BITS.items() if status.get(name))


def _trip_number(trip_id: str) -> int:
    m = TRIP_ID.match(str(trip_id))
    if not m:
        raise ValueError(f"trip id {trip_id!r} is not dDD-tN")
    return int(m.group(1)) * 100 + int(m.group(2))


def _map_adas(p: dict, rel: float, emit, unmapped) -> None:
    """Scenario ADAS events (ADAS_DISENGAGE, SENSOR_BLOCKED)."""
    if p.get("event") == "ADAS_DISENGAGE":
        emit(rel, "adas", {"event": "ADAS_DISENGAGE", "feature": str(p.get("feature", "LKA")),
                           "reason": ADAS_REASON[p["reason"]], "speed_kmh": round(float(p["speed_kmh"]), 2)})
    elif p.get("event") == "SENSOR_BLOCKED":
        emit(rel, "adas", {"event": "SENSOR_BLOCKED", "sensor": str(p["sensor"])})
    else:
        unmapped[f"adas event: {p.get('event')}"] += 1


def _map_carla_adas(p: dict, rel: float, emit) -> bool:
    """CARLA bridge events only. Kept apart from the scenario mapping on purpose."""
    if p.get("event") not in CARLA_ADAS:
        return False
    ev, reason = CARLA_ADAS[p["event"]]
    emit(rel, "adas", {"event": ev, "reason": reason, "speed_kmh": round(float(p["speed_kmh"]), 2)})
    return True


def convert(records: list[dict], base_ts: float | None = None) -> tuple[list[dict], dict]:
    """records: neutral timeline records with epoch ts. Returns (ingest records, report).

    The report counts sent records per protocol, clamped values, incomplete frames and every
    neutral key that has no adapter field, so a caller can see exactly what the ingest path
    does not carry.
    """
    base = float(E.BASE_TS if base_ts is None else base_ts)
    out: list[dict] = []
    sent: collections.Counter = collections.Counter()
    clamped: collections.Counter = collections.Counter()
    unmapped: collections.Counter = collections.Counter()

    def emit(rel: float, protocol: str, payload: dict) -> None:
        out.append({"ts": round(rel, 3), "protocol": protocol, "payload": payload})
        sent[protocol] += 1

    # Same-tick groups: BMS_Status (soc, temp), BMS_Energy (energy, hvac), VCU_Dynamics (4 keys).
    groups: dict = collections.defaultdict(lambda: collections.defaultdict(dict))  # msg -> ts -> key -> value
    for r in records:
        p = r["payload"]
        if r["protocol"] == "vhal" and p.get("vss") in (E.SIG["soc"][0], E.SIG["pack_temp"][0]):
            key = "soc" if p["vss"] == E.SIG["soc"][0] else "temp"
            groups["BMS_Status"][r["ts"]][key] = p["value"]
        elif p.get("vss") in CANFD_KEY:
            key = CANFD_KEY[p["vss"]]
            msg = next(m for m, keys in FRAME_GROUPS.items() if key in keys)
            groups[msg][r["ts"]][key] = p["value"]

    # the BatteryManagement and ChassisControl services are up at timeline start
    for svc in ("BatteryManagement", "ChassisControl"):
        emit(0.0, "someip", {"kind": "offer", "service": SOMEIP_SERVICE[svc], "instance": 1,
                             "ttl": SOMEIP_TTL_MAX})

    _emit_frames(groups, base, emit, clamped, unmapped)

    for r in records:
        rel = r["ts"] - base
        p = r["payload"]
        proto = r["protocol"]
        vss = p.get("vss")
        if proto == "canfd" and vss == E.SIG["speed"][0]:
            v = _clamp(p["value"], 0.0, PT_SPEED_MAX)
            if v != p["value"]:
                clamped["PT_Vehicle"] += 1
            emit(rel, "can_fd", {"message": "PT_Vehicle", "signals": {"vehicle_speed": round(v, 2)}})
        elif vss in CANFD_KEY or (proto == "vhal" and vss in (E.SIG["soc"][0], E.SIG["pack_temp"][0])):
            continue   # carried by a frame group above
        elif vss is not None and proto in ("vhal", "canfd"):
            if vss in VHAL_PROP_FOR:
                prop = VHAL_PROP_FOR[vss]
                value = p["value"] * 1000.0 if vss == E.SIG["range"][0] else p["value"]
                emit(rel, "vhal", {"prop": prop, "area": WHEEL_LEFT_FRONT if prop == "TIRE_PRESSURE" else 0,
                                   "value": round(value, 3)})
            else:
                unmapped[f"{proto}: {vss}"] += 1
        elif proto == "vhal" and p.get("event") == "TRIP_START":
            emit(rel, "vhal", {"prop": "VENDOR_TRIP_STATE", "area": _trip_number(p["trip_id"]),
                               "value": TRIP_CLASS_CODE[p["class"]]})
        elif proto == "vhal" and p.get("event") == "TRIP_END":
            emit(rel, "vhal", {"prop": "VENDOR_TRIP_STATE", "area": _trip_number(p["trip_id"]),
                               "value": TRIP_CLASS_CODE["end"]})
        elif proto == "vhal" and p.get("event") == "BATTERY_OVERHEAT_WARN":
            emit(rel, "vhal", {"prop": "VENDOR_BATTERY_OVERHEAT_WARN",
                               "value": round(float(p["battery_temp_c"]), 2)})
        elif proto == "vhal" and p.get("event") == "CHARGE_COMPLETE":
            emit(rel, "vhal", {"prop": "VENDOR_CHARGE_COMPLETE", "value": round(float(p["soc_pct"]), 1)})
        elif proto == "uds" and "dtc" in p:
            entry = {"code": p["dtc"], "status": _status_int(p.get("status", {}))}
            ff = p.get("freeze_frame") or {}
            freeze = {}
            for src, dst in FREEZE_KEYS.items():
                if src in ff:
                    freeze[dst] = round(_clamp(ff[src], *FREEZE_RANGE[dst]), 2)
                    if freeze[dst] != round(float(ff[src]), 2):
                        clamped["uds freeze"] += 1
            if freeze:
                entry["freeze"] = freeze
            emit(rel, "uds", {"dtcs": [entry]})
            for k in ff:
                if k not in FREEZE_KEYS:
                    unmapped[f"uds freeze: {k}"] += 1
        elif proto == "someip":
            svc = p.get("service")
            if svc not in SOMEIP_SERVICE:
                unmapped[f"someip service: {svc}"] += 1
                continue
            if p["state"] == "up":
                emit(rel, "someip", {"kind": "offer", "service": SOMEIP_SERVICE[svc], "instance": 1,
                                     "ttl": SOMEIP_TTL_MAX})
            elif p["state"] == "down":
                emit(rel, "someip", {"kind": "stop_offer", "service": SOMEIP_SERVICE[svc], "instance": 1})
        elif proto == "qnx" and p.get("event") == "slog2_error":
            seq = int(p.get("seq", 0))
            emit(rel, "qnx", {"bufset": str(p.get("source", "ipc")), "sev": "ERR", "pid": 1,
                              "tid": seq % 65536, "message": f"slog2 error seq={seq}"})
        elif proto == "adas" and _map_carla_adas(p, rel, emit):
            pass
        elif proto == "adas":
            _map_adas(p, rel, emit, unmapped)
        elif proto == "camera" and p.get("event") == "lane_lines_lost":
            cam = str(p["camera"])
            digest = hashlib.sha256(f"{cam}|{r['ts']:.3f}".encode()).hexdigest()
            payload = {"camera_id": cam, "trigger": "ADAS_DISENGAGE", "frame_sha256": digest}
            if p.get("confidence") is not None:
                payload["confidence"] = float(p["confidence"])
            emit(rel, "camera", payload)
        else:
            key = p.get("event") or vss or p.get("dtc") or p.get("service") or "?"
            unmapped[f"{proto}: {key}"] += 1

    out.sort(key=lambda x: x["ts"])
    report = {"records_out": len(out), "sent_per_protocol": dict(sent),
              "clamped": dict(clamped), "unmapped": dict(sorted(unmapped.items()))}
    return out, report


def _emit_frames(groups, base, emit, clamped, unmapped) -> None:
    """Send one CAN-FD frame per tick and message, only when every signal of it is present."""
    for msg, by_ts in groups.items():
        if msg == "BMS_Status":
            for ts in sorted(by_ts):
                pair = by_ts[ts]
                if "soc" in pair and "temp" in pair:
                    soc = _clamp(pair["soc"], *BMS_SOC_RANGE)
                    temp = _clamp(pair["temp"], *BMS_TEMP_RANGE)
                    if soc != pair["soc"] or temp != pair["temp"]:
                        clamped["BMS_Status"] += 1
                    emit(ts - base, "can_fd", {"message": "BMS_Status",
                                               "signals": {"pack_soc": round(soc, 2),
                                                           "pack_temp": round(temp, 2)}})
                else:
                    unmapped["vhal: single BMS field without its pair"] += 1
            continue
        keys = FRAME_GROUPS[msg]
        for ts in sorted(by_ts):
            tick = by_ts[ts]
            if set(tick) != set(keys):
                unmapped[f"{msg}: incomplete tick ({', '.join(sorted(tick))})"] += 1
                continue
            signals = {}
            for key, sig in keys.items():
                lo, hi = FRAME_RANGES[sig]
                v = _clamp(tick[key], lo, hi)
                if v != tick[key]:
                    clamped[msg] += 1
                signals[sig] = round(v, 3)
            emit(ts - base, "can_fd", {"message": msg, "signals": signals})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--timeline", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    with open(args.timeline, encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh]
    out, report = convert(records)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for rec in out:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
