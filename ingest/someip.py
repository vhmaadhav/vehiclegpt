"""SOME/IP (AUTOSAR PRS_SOMEIP) with minimal SOME/IP-SD, over UDP.

Header (16 bytes, big-endian): service id (2), method/event id (2), length (4, counts the bytes
after the length field = 8 + payload), client id (2), session id (2), protocol version (1),
interface version (1), message type (1), return code (1).

SD uses service id 0xFFFF, method 0x8100, message type NOTIFICATION (0x02). One OfferService
entry (type 0x01) carries service id, instance id, major version, TTL (3 bytes) and minor
version. TTL 0 is a StopOfferService. Service availability is therefore an event:
SOMEIP_SERVICE_UP on an offer with TTL > 0, SOMEIP_SERVICE_DOWN on a StopOffer or when the
last offer's TTL expires without a refresh (call expire(now) from the reader loop).

Event group: BatteryManagement service 0x4010, event group 0x0001 with two events:
0x8001 state of charge (float32, percent) and 0x8002 pack temperature (float32, degC).

Simplifications, stated honestly:
- SD is sent unicast to 127.0.0.1 (real SD uses multicast 224.244.224.245:30490).
- No SubscribeEventgroup / SubscribeEventgroupAck handshake; notifications are accepted from
  any sender while the service is up. A notification from a service seen as down is dropped.
- Interface version and return code are fixed (1 and 0); no request/response methods.
"""
from __future__ import annotations

import math
import struct

from .base import Adapter, IngestError, Normalised

HDR = struct.Struct(">HHIHHBBBB")
SD_SERVICE = 0xFFFF
SD_METHOD = 0x8100
MSG_REQUEST = 0x00
MSG_NOTIFICATION = 0x02
MSG_ERROR = 0x81
SD_FLAG_REBOOT = 0x80
SD_ENTRY_OFFER = 0x01

SERVICE_BATTERY = 0x4010
# 0x4020 is a project-local assignment for ChassisControl (AUTOSAR service ids are per project).
SERVICE_CHASSIS = 0x4020
SERVICE_NAMES = {SERVICE_BATTERY: "BatteryManagement", SERVICE_CHASSIS: "ChassisControl"}
EVENT_SOC = 0x8001
EVENT_TEMP = 0x8002
EVENT_SIGNALS = {
    EVENT_SOC: ("Vehicle.Powertrain.TractionBattery.StateOfCharge.Current", "%"),
    EVENT_TEMP: ("Vehicle.Powertrain.TractionBattery.Temperature", "degC"),
}
SERVICE_EVENT_SIGNALS = {
    (SERVICE_BATTERY, EVENT_SOC): EVENT_SIGNALS[EVENT_SOC],
    (SERVICE_BATTERY, EVENT_TEMP): EVENT_SIGNALS[EVENT_TEMP],
}
SIGNAL_TO_EVENT = {"soc_pct": EVENT_SOC, "battery_temp_c": EVENT_TEMP}


def build_header(service: int, method: int, payload_len: int, session: int,
                 msg_type: int, client: int = 0, return_code: int = 0) -> bytes:
    return HDR.pack(service, method, 8 + payload_len, client, session, 0x01, 0x01, msg_type, return_code)


def _sd_entry(entry_type: int, service: int, instance: int, major: int, ttl: int, minor: int) -> bytes:
    return (bytes([entry_type, 0, 0, 0x00]) + struct.pack(">HHB", service, instance, major)
            + ttl.to_bytes(3, "big") + struct.pack(">I", minor))


def build_sd(entries: list[bytes], session: int) -> bytes:
    body = bytes([SD_FLAG_REBOOT, 0, 0, 0]) + struct.pack(">I", len(entries) * 16)
    body += b"".join(entries) + struct.pack(">I", 0)
    return build_header(SD_SERVICE, SD_METHOD, len(body), session, MSG_NOTIFICATION) + body


def build_offer(service: int, instance: int, major: int, minor: int, ttl: int, session: int) -> bytes:
    return build_sd([_sd_entry(SD_ENTRY_OFFER, service, instance, major, ttl, minor)], session)


def build_event(service: int, event_id: int, value: float, session: int) -> bytes:
    payload = struct.pack(">f", value)
    return build_header(service, event_id, len(payload), session, MSG_NOTIFICATION) + payload


def _service_name(service: int) -> str:
    return SERVICE_NAMES.get(service, f"0x{service:04X}")


class SomeIpAdapter(Adapter):
    protocol = "someip"

    def __init__(self):
        self._session = 0
        self._up: dict[int, bool] = {}
        self._expiry: dict[int, tuple[float, int, int]] = {}  # service -> (last ts, ttl, instance)

    def _next_session(self) -> int:
        self._session = self._session % 0xFFFF + 1
        return self._session

    def encode(self, record: dict) -> list[bytes]:
        p = record["payload"]
        service = p.get("service", SERVICE_BATTERY)
        if isinstance(service, str):
            service = {v: k for k, v in SERVICE_NAMES.items()}[service]
        kind = p.get("kind")
        if kind in ("offer", "stop_offer"):
            ttl = 0 if kind == "stop_offer" else int(p.get("ttl", 3))
            return [build_offer(service, int(p.get("instance", 1)), 1, 0, ttl, self._next_session())]
        if kind == "event":
            if p.get("signal") not in SIGNAL_TO_EVENT:
                raise IngestError(f"unknown SOME/IP signal {p.get('signal')!r}")
            return [build_event(service, SIGNAL_TO_EVENT[p["signal"]], float(p["value"]),
                                self._next_session())]
        raise IngestError(f"unknown SOME/IP record kind {kind!r}")

    def decode(self, raw: bytes, ts: float | None = None) -> list[Normalised]:
        if ts is None:
            raise IngestError("SOME/IP decode needs the receive timestamp")
        if len(raw) < HDR.size:
            raise IngestError("datagram shorter than the SOME/IP header")
        service, method, length, client, session, proto, iface, msg_type, rc = HDR.unpack_from(raw)
        if length != len(raw) - 8:
            raise IngestError(f"length field {length}, payload {len(raw) - 8}")
        payload = raw[HDR.size:]
        if service == SD_SERVICE:
            return self._decode_sd(payload, ts)
        if msg_type != MSG_NOTIFICATION:
            return []
        if self._up.get(service) is False:
            return []
        if (service, method) not in SERVICE_EVENT_SIGNALS:
            raise IngestError(f"unknown (service, event) ({service:#06x}, {method:#06x})")
        if len(payload) != 4:
            raise IngestError("event payload is not one float32")
        (value,) = struct.unpack(">f", payload)
        if not math.isfinite(value):
            raise IngestError(f"non-finite SOME/IP float32 value {value!r}")
        name, unit = SERVICE_EVENT_SIGNALS[(service, method)]
        return [Normalised(ts, self.protocol, name, round(value, 3), unit,
                           f"{_service_name(service)}/0x{method:04X} session={session}")]

    def _decode_sd(self, payload: bytes, ts: float) -> list[Normalised]:
        if len(payload) < 8:
            raise IngestError("short SD payload")
        (entries_len,) = struct.unpack_from(">I", payload, 4)
        entries = payload[8:8 + entries_len]
        if len(entries) != entries_len or entries_len % 16:
            raise IngestError("bad SD entries length")
        out = []
        for i in range(0, entries_len, 16):
            e = entries[i:i + 16]
            entry_type = e[0]
            service, instance = struct.unpack_from(">HH", e, 4)
            major = e[8]
            ttl = int.from_bytes(e[9:12], "big")
            if entry_type != SD_ENTRY_OFFER:
                continue
            if ttl == 0:
                self._expiry.pop(service, None)
                was_up = self._up.get(service)
                self._up[service] = False
                if was_up:
                    out.append(self._state_event(ts, service, instance, "SOMEIP_SERVICE_DOWN", "StopOfferService"))
                continue
            self._expiry[service] = (ts, ttl, instance)
            if not self._up.get(service):
                self._up[service] = True
                out.append(self._state_event(ts, service, instance, "SOMEIP_SERVICE_UP",
                                             f"OfferService major={major} ttl={ttl}"))
        return out

    def expire(self, now: float) -> list[Normalised]:
        """Services whose last offer's TTL has passed without a refresh go down."""
        out = []
        for service, (last, ttl, instance) in list(self._expiry.items()):
            if now - last > ttl and self._up.get(service):
                self._up[service] = False
                del self._expiry[service]
                out.append(self._state_event(now, service, instance, "SOMEIP_SERVICE_DOWN", "TTL expired"))
        return out

    def _state_event(self, ts: float, service: int, instance: int, name: str, why: str) -> Normalised:
        return Normalised(ts, self.protocol, name, _service_name(service), "",
                          f"0x{service:04X} inst={instance} {why}")

    def is_up(self, service: int = SERVICE_BATTERY) -> bool:
        return bool(self._up.get(service))
