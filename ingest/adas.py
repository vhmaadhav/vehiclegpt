"""ADAS event topic (JSON over UDP): disengagements, takeover requests and AEB activations.

Wire format, one JSON object per datagram:
    {"ts": 1790000000.0, "event": "ADAS_DISENGAGE", "reason": "driver_brake", "speed_kmh": 62.5}

Location-free by design: any key outside the allowlist (latitude, longitude, location, gps,
route, ...) is dropped on decode and counted in `dropped_fields`. The event becomes
ADAS_DISENGAGE, ADAS_TAKEOVER_REQUEST or AEB_ACTIVATION with the reason in value, and the
speed at the event is also written as Vehicle.Speed with source_protocol "adas".
"""
from __future__ import annotations

import json

from .base import Adapter, IngestError, Normalised

ADAS_EVENTS = ("ADAS_DISENGAGE", "ADAS_TAKEOVER_REQUEST", "AEB_ACTIVATION",
               "SENSOR_BLOCKED", "LANE_DEPARTURE_WARNING", "COLLISION")
# speed_kmh is required for the event types that carry a reason; SENSOR_BLOCKED and the
# others below describe a sensor or a location-free condition and may omit it.
SPEED_OPTIONAL = ("SENSOR_BLOCKED",)
ALLOWED_KEYS = {"ts", "event", "reason", "speed_kmh", "feature", "sensor"}
REASONS = ("driver_brake", "driver_steer", "driver_pedal", "driver_override", "system_fault",
           "sensor_degraded", "takeover_timeout", "emergency_brake", "user_button",
           "lane_lines_lost", "lane_departure", "collision", "sensor_blocked")


class AdasAdapter(Adapter):
    protocol = "adas"

    def __init__(self):
        self.dropped_fields = 0

    def encode(self, record: dict) -> list[bytes]:
        p = record["payload"]
        if p.get("event") not in ADAS_EVENTS:
            raise IngestError(f"unknown ADAS event {p.get('event')!r}")
        if p.get("reason") is not None and p["reason"] not in REASONS:
            raise IngestError(f"unknown ADAS reason {p.get('reason')!r}")
        obj = {"ts": record["ts"], "event": p["event"]}
        if p.get("reason") is not None:
            obj["reason"] = p["reason"]
        if p.get("speed_kmh") is not None:
            obj["speed_kmh"] = float(p["speed_kmh"])
        elif p["event"] not in SPEED_OPTIONAL:
            raise IngestError(f"{p['event']} needs speed_kmh")
        for key in ("feature", "sensor"):
            if p.get(key) is not None:
                obj[key] = str(p[key])
        return [json.dumps(obj, separators=(",", ":")).encode("utf-8")]

    def decode(self, raw: bytes, ts: float | None = None) -> list[Normalised]:
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise IngestError(f"bad ADAS datagram: {exc}") from exc
        if not isinstance(obj, dict):
            raise IngestError("ADAS datagram is not an object")
        extra = [k for k in obj if k not in ALLOWED_KEYS]
        self.dropped_fields += len(extra)
        event = obj.get("event")
        if event not in ADAS_EVENTS:
            raise IngestError(f"unknown ADAS event {event!r}")
        try:
            stamp = float(obj["ts"]) if ts is None else ts
            speed = float(obj["speed_kmh"]) if "speed_kmh" in obj else None
        except (KeyError, TypeError, ValueError) as exc:
            raise IngestError(f"ADAS event missing a field: {exc}") from exc
        reason = str(obj.get("reason", obj.get("sensor", "")))
        detail = []
        if speed is not None:
            detail.append(f"speed_kmh={speed}")
        for key in ("feature", "sensor"):
            if key in obj:
                detail.append(f"{key}={obj[key]}")
        out = [Normalised(stamp, self.protocol, event, reason, "", " ".join(detail))]
        if speed is not None:
            out.append(Normalised(stamp, self.protocol, "Vehicle.Speed", round(speed, 3), "km/h",
                                  f"adas/{event}"))
        return out
