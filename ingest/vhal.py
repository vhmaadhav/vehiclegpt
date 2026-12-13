"""Android Automotive VHAL property stream (JSON lines) mapped to VSS.

Wire format, one UTF-8 JSON object per line:
    {"propId": 290521607, "areaId": 0, "timestamp": 1790000000.5, "value": 27.7}

Property IDs and confidence (from AOSP VehicleProperty.aidl knowledge; none of these were
checked against a running AAOS build, so verify on the target before a demo). Each entry
says what I am sure of. ID = group | area | type | index, as AAOS packs them.

  PERF_VEHICLE_SPEED            0x11600207  FLOAT m/s            high
  EV_BATTERY_LEVEL              0x11600309  FLOAT Wh             medium (the ID is the one from the
                                                                  Round 2 brief; unit Wh is AAOS)
  EV_BATTERY_INSTANTANEOUS_CHARGE_RATE
                                0x11600307  FLOAT W              LOW: ID not verified; decoded but
                                                                  not used by any scenario
  RANGE_REMAINING               0x11600308  FLOAT m              MEDIUM-LOW: ID not verified
  ENV_OUTSIDE_TEMPERATURE       0x11600703  FLOAT degC           MEDIUM-LOW: ID not verified
  TIRE_PRESSURE                 0x17600109  FLOAT kPa, per wheel LOW: the WHEEL area bits and unit
                                                                  kPa are believed right; the index
                                                                  0x109 is NOT verified. Wheel area
                                                                  values LEFT_FRONT=1, RIGHT_FRONT=2,
                                                                  LEFT_REAR=4, RIGHT_REAR=8 (medium).
  GEAR_SELECTION                0x11400400  INT32 VehicleGear        medium-high on the ID; enum values
                                                                  NEUTRAL=1 REVERSE=2 PARK=4 DRIVE=8
                                                                  are high confidence.
  HVAC_TEMPERATURE_SET          0x15600503  FLOAT degC, per seat   MEDIUM: SEAT area bits (0x05) and
                                                                  FLOAT type match the AOSP layout;
                                                                  index 0x503 not verified.

Vendor properties (project-local, VENDOR group 0x2xxxxxxx; NOT AAOS IDs). Used only for the three
scenario markers that have no VHAL equivalent. The areaId carries the trip number for trips.
  VENDOR_TRIP_STATE             0x21600F10  INT32  0 end, 1 city start, 2 highway start, 3 mixed start
                                             areaId = trip number (dDD-tN in the scenario -> DD*100+N)
  VENDOR_BATTERY_OVERHEAT_WARN  0x21600F11  FLOAT  pack temperature at the warning (degC)
  VENDOR_CHARGE_COMPLETE        0x21600F12  FLOAT  state of charge at the overnight target (%)

Mapping to VSS 6.1 / project paths:
- PERF_VEHICLE_SPEED -> Vehicle.Speed (km/h, value x 3.6)
- EV_BATTERY_LEVEL -> Vehicle.Powertrain.TractionBattery.StateOfCharge.Current (%) using
  battery_capacity_wh (default 75000, an assumption)
- EV_BATTERY_INSTANTANEOUS_CHARGE_RATE -> Vehicle.Powertrain.TractionBattery.Charging.Rate (kW)
- RANGE_REMAINING -> Vehicle.Powertrain.Range (km, value / 1000)
- ENV_OUTSIDE_TEMPERATURE -> Vehicle.Exterior.AirTemperature (degC)
- TIRE_PRESSURE (area 1 = left front) -> Vehicle.Chassis.Axle.Row1.Wheel.Left.Tire.Pressure (kPa)
- GEAR_SELECTION -> event GEAR_CHANGE (value = gear name)
- HVAC_TEMPERATURE_SET -> Vehicle.Cabin.HVAC.Station.Row1.Driver.Temperature (degC), low confidence
- VENDOR_TRIP_STATE -> events TRIP_START / TRIP_END (value = class, raw_ref = trip number)
- VENDOR_BATTERY_OVERHEAT_WARN -> event BATTERY_OVERHEAT_WARN (value = temperature)
- VENDOR_CHARGE_COMPLETE -> event CHARGE_COMPLETE (value = soc)
Unmapped property IDs are counted in `unmapped` and skipped, not errors.
"""
from __future__ import annotations

import json

from .base import Adapter, IngestError, Normalised

DEFAULT_BATTERY_CAPACITY_WH = 75000.0
GEAR_NAMES = {1: "NEUTRAL", 2: "REVERSE", 4: "PARK", 8: "DRIVE"}
TRIP_CLASSES = {0: "end", 1: "city", 2: "highway", 3: "mixed"}
WHEEL_LEFT_FRONT = 1

PERF_VEHICLE_SPEED = 0x11600207
EV_BATTERY_LEVEL = 0x11600309
EV_BATTERY_INSTANTANEOUS_CHARGE_RATE = 0x11600307   # LOW confidence, see module docstring
RANGE_REMAINING = 0x11600308                          # MEDIUM-LOW confidence
ENV_OUTSIDE_TEMPERATURE = 0x11600703                  # MEDIUM-LOW confidence
TIRE_PRESSURE = 0x17600109                            # LOW confidence on the index
GEAR_SELECTION = 0x11400400
HVAC_TEMPERATURE_SET = 0x15600503                     # MEDIUM confidence
VENDOR_TRIP_STATE = 0x21600F10
VENDOR_BATTERY_OVERHEAT_WARN = 0x21600F11
VENDOR_CHARGE_COMPLETE = 0x21600F12

PROPERTY_NAMES = {
    PERF_VEHICLE_SPEED: "PERF_VEHICLE_SPEED",
    EV_BATTERY_LEVEL: "EV_BATTERY_LEVEL",
    EV_BATTERY_INSTANTANEOUS_CHARGE_RATE: "EV_BATTERY_INSTANTANEOUS_CHARGE_RATE",
    RANGE_REMAINING: "RANGE_REMAINING",
    ENV_OUTSIDE_TEMPERATURE: "ENV_OUTSIDE_TEMPERATURE",
    TIRE_PRESSURE: "TIRE_PRESSURE",
    GEAR_SELECTION: "GEAR_SELECTION",
    HVAC_TEMPERATURE_SET: "HVAC_TEMPERATURE_SET",
    VENDOR_TRIP_STATE: "VENDOR_TRIP_STATE",
    VENDOR_BATTERY_OVERHEAT_WARN: "VENDOR_BATTERY_OVERHEAT_WARN",
    VENDOR_CHARGE_COMPLETE: "VENDOR_CHARGE_COMPLETE",
}
PROPERTY_IDS = {v: k for k, v in PROPERTY_NAMES.items()}


class VhalAdapter(Adapter):
    protocol = "vhal"

    def __init__(self, battery_capacity_wh: float = DEFAULT_BATTERY_CAPACITY_WH):
        self.battery_capacity_wh = battery_capacity_wh
        self.unmapped = 0

    def encode(self, record: dict) -> list[bytes]:
        p = record["payload"]
        prop = p.get("prop")
        if prop not in PROPERTY_IDS:
            raise IngestError(f"unknown VHAL property {prop!r}")
        obj = {"propId": PROPERTY_IDS[prop], "areaId": int(p.get("area", 0)),
               "timestamp": record["ts"], "value": p["value"]}
        return [(json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")]

    def decode(self, raw: bytes, ts: float | None = None) -> list[Normalised]:
        try:
            obj = json.loads(raw.decode("utf-8"))
            prop_id = int(obj["propId"])
            value = obj["value"]
            area = int(obj.get("areaId", 0))
            stamp = float(obj.get("timestamp", ts if ts is not None else 0.0))
        except (ValueError, KeyError, TypeError, UnicodeDecodeError) as exc:
            raise IngestError(f"bad VHAL line: {exc}") from exc
        if ts is not None:
            stamp = ts
        tag = f"0x{prop_id:08X} area={area}"
        if prop_id == PERF_VEHICLE_SPEED:
            kmh = round(float(value) * 3.6, 3)
            return [Normalised(stamp, self.protocol, "Vehicle.Speed", kmh, "km/h", f"{tag} {value} m/s")]
        if prop_id == EV_BATTERY_LEVEL:
            soc = round(100.0 * float(value) / self.battery_capacity_wh, 3)
            return [Normalised(stamp, self.protocol, "Vehicle.Powertrain.TractionBattery.StateOfCharge.Current",
                               soc, "%", f"{tag} {value} Wh")]
        if prop_id == EV_BATTERY_INSTANTANEOUS_CHARGE_RATE:
            return [Normalised(stamp, self.protocol, "Vehicle.Powertrain.TractionBattery.Charging.Rate",
                               round(float(value) / 1000.0, 3), "kW", f"{tag} {value} W")]
        if prop_id == RANGE_REMAINING:
            return [Normalised(stamp, self.protocol, "Vehicle.Powertrain.Range",
                               round(float(value) / 1000.0, 3), "km", f"{tag} {value} m")]
        if prop_id == ENV_OUTSIDE_TEMPERATURE:
            return [Normalised(stamp, self.protocol, "Vehicle.Exterior.AirTemperature",
                               round(float(value), 2), "°C", f"{tag} degC")]
        if prop_id == TIRE_PRESSURE and area == WHEEL_LEFT_FRONT:
            return [Normalised(stamp, self.protocol, "Vehicle.Chassis.Axle.Row1.Wheel.Left.Tire.Pressure",
                               round(float(value), 2), "kPa", f"{tag} kPa")]
        if prop_id == GEAR_SELECTION:
            gear = GEAR_NAMES.get(int(value))
            if gear is None:
                raise IngestError(f"unknown gear enum {value}")
            return [Normalised(stamp, self.protocol, "GEAR_CHANGE", gear, "", f"{tag} {int(value)}")]
        if prop_id == HVAC_TEMPERATURE_SET:
            return [Normalised(stamp, self.protocol, "Vehicle.Cabin.HVAC.Station.Row1.Driver.Temperature",
                               round(float(value), 2), "degC", f"{tag}")]
        if prop_id == VENDOR_TRIP_STATE:
            return self._trip_event(stamp, int(value), area)
        if prop_id == VENDOR_BATTERY_OVERHEAT_WARN:
            return [Normalised(stamp, self.protocol, "BATTERY_OVERHEAT_WARN", round(float(value), 2),
                               "degC", tag)]
        if prop_id == VENDOR_CHARGE_COMPLETE:
            return [Normalised(stamp, self.protocol, "CHARGE_COMPLETE", round(float(value), 1), "%", tag)]
        self.unmapped += 1
        return []

    def _trip_event(self, stamp: float, state: int, trip_no: int) -> list[Normalised]:
        if state not in TRIP_CLASSES:
            raise IngestError(f"unknown trip state {state}")
        number = f"d{trip_no // 100:02d}-t{trip_no % 100}"
        if state == 0:
            return [Normalised(stamp, self.protocol, "TRIP_END", number, "", f"trip={number}")]
        return [Normalised(stamp, self.protocol, "TRIP_START", TRIP_CLASSES[state], "",
                           f"trip={number}")]
