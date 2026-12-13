"""CAN-FD adapter driven by a small FD DBC (ingest/dbc/bms_fd.dbc).

Read-only on the AI side: decode reads frames; encode exists so the test replayer can put
frames on the bus. Only Intel (@1) byte order is implemented; a Motorola (@0) signal makes the
parser fail loudly rather than decode it wrongly. Messages marked BA_ "CANFD_BRS" are sent
with the bit-rate-switch flag.

Timestamp: CAN frames carry no time, so decode takes the receive timestamp.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, replace

from .base import Adapter, IngestError, Normalised
from .socketcan import pack_frame, unpack_frame

DBC_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dbc", "bms_fd.dbc")

# DBC signal -> VSS path. Other DBC signals are decodable but not written to the store.
VSS_MAP = {
    ("BMS_Status", "pack_soc"): ("Vehicle.Powertrain.TractionBattery.StateOfCharge.Current", "%"),
    ("BMS_Status", "pack_temp"): ("Vehicle.Powertrain.TractionBattery.Temperature", "degC"),
    ("PT_Vehicle", "vehicle_speed"): ("Vehicle.Speed", "km/h"),
    ("VCU_Dynamics", "accel_long"): ("Vehicle.Acceleration.Longitudinal", "m/s^2"),
    ("VCU_Dynamics", "steer_angle"): ("Vehicle.Chassis.SteeringWheel.Angle", "deg"),
    ("VCU_Dynamics", "accel_pedal"): ("Vehicle.Driver.AcceleratorPedalPosition", "%"),
    ("VCU_Dynamics", "brake_pedal"): ("Vehicle.Demo.Brake.PedalPosition", "%"),
    ("BMS_Energy", "hvac_power"): ("Vehicle.Demo.Hvac.Power", "W"),
    ("BMS_Energy", "energy_consumption"): ("Vehicle.Demo.Energy.ConsumptionPer100km", "kWh/100 km"),
}

_BO = re.compile(r"^BO_\s+(\d+)\s+(\w+)\s*:\s*(\d+)\s+\w+")
_SG = re.compile(
    r'^\s*SG_\s+(\w+)\s*:\s*(\d+)\|(\d+)@([01])([+-])\s*\(([-\d.eE+]+),([-\d.eE+]+)\)'
    r'\s*\[([-\d.eE+]+)\|([-\d.eE+]+)\]\s*"([^"]*)"')
_BA = re.compile(r'^BA_\s+"CANFD_BRS"\s+BO_\s+(\d+)\s+(\d+)\s*;')


@dataclass(frozen=True)
class SignalDef:
    name: str
    start: int
    length: int
    signed: bool
    scale: float
    offset: float
    minimum: float
    maximum: float
    unit: str


@dataclass
class MessageDef:
    frame_id: int
    name: str
    length: int
    brs: bool = False
    signals: dict = field(default_factory=dict)


def parse_dbc(text: str) -> dict[int, MessageDef]:
    msgs: dict[int, MessageDef] = {}
    cur: MessageDef | None = None
    brs_ids: set[int] = set()
    for line in text.splitlines():
        m = _BO.match(line)
        if m:
            cur = MessageDef(int(m[1]), m[2], int(m[3]))
            msgs[cur.frame_id] = cur
            continue
        m = _SG.match(line)
        if m:
            if cur is None:
                raise IngestError("signal before any message")
            if m[4] != "1":
                raise IngestError(f"{m[1]}: Motorola (@0) byte order is not implemented")
            sig = SignalDef(m[1], int(m[2]), int(m[3]), m[5] == "-", float(m[6]), float(m[7]),
                            float(m[8]), float(m[9]), m[10])
            cur.signals[sig.name] = sig
            continue
        m = _BA.match(line)
        if m:
            brs_ids.add(int(m[1]))
    for fid in brs_ids:
        if fid in msgs:
            msgs[fid] = replace(msgs[fid], brs=True)
    return msgs


def _raw_bounds(sig: SignalDef) -> tuple[int, int]:
    if sig.signed:
        return -(1 << (sig.length - 1)), (1 << (sig.length - 1)) - 1
    return 0, (1 << sig.length) - 1


def encode_message(msg: MessageDef, values: dict[str, float]) -> bytes:
    container = 0
    for name, phys in values.items():
        if name not in msg.signals:
            raise IngestError(f"{msg.name} has no signal {name!r}")
        sig = msg.signals[name]
        if not sig.minimum <= float(phys) <= sig.maximum:
            raise IngestError(f"{name}={phys} is outside the DBC range [{sig.minimum}, {sig.maximum}]")
        raw = round((float(phys) - sig.offset) / sig.scale)
        lo, hi = _raw_bounds(sig)
        if not lo <= raw <= hi:
            raise IngestError(f"{name}={phys} is outside the raw range of {sig.length} bits")
        container |= (raw & ((1 << sig.length) - 1)) << sig.start
    return container.to_bytes(msg.length, "little")


def decode_message(msg: MessageDef, data: bytes) -> dict[str, float]:
    if len(data) != msg.length:
        raise IngestError(f"{msg.name}: DLC {len(data)}, expected {msg.length}")
    container = int.from_bytes(data, "little")
    out = {}
    for sig in msg.signals.values():
        raw = (container >> sig.start) & ((1 << sig.length) - 1)
        if sig.signed and raw >= 1 << (sig.length - 1):
            raw -= 1 << sig.length
        out[sig.name] = raw * sig.scale + sig.offset
    return out


class CanFdAdapter(Adapter):
    protocol = "can_fd"

    def __init__(self, dbc_path: str = DBC_PATH):
        with open(dbc_path, encoding="utf-8") as fh:
            self.messages = parse_dbc(fh.read())
        self.by_name = {m.name: m for m in self.messages.values()}

    def encode(self, record: dict) -> list[bytes]:
        p = record["payload"]
        msg = self.by_name.get(p.get("message"))
        if msg is None:
            raise IngestError(f"unknown CAN-FD message {p.get('message')!r}")
        data = encode_message(msg, p.get("signals", {}))
        return [pack_frame(msg.frame_id, data, fd=True, brs=msg.brs)]

    def decode(self, raw: bytes, ts: float | None = None) -> list[Normalised]:
        if ts is None:
            raise IngestError("CAN-FD decode needs the frame timestamp")
        frame = unpack_frame(raw)
        msg = self.messages.get(frame.can_id)
        if msg is None or not frame.fd:
            return []
        values = decode_message(msg, frame.data)
        out = []
        for sig_name, value in values.items():
            mapped = VSS_MAP.get((msg.name, sig_name))
            if mapped is None:
                continue
            vss, unit = mapped
            out.append(Normalised(ts, self.protocol, vss, round(value, 3), unit,
                                  f"0x{msg.frame_id:03X}/{sig_name}"))
        return out
