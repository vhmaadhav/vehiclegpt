"""Common interface for the multi-protocol ingestion adapters.

Every adapter implements:

    encode(record) -> list[bytes]
        record is one neutral timeline record: {"ts": absolute store-clock seconds,
        "protocol": "<name>", "payload": {...}}. Returns the wire units to transmit
        (CAN frames as SocketCAN struct bytes, SOME/IP or JSON datagrams, text lines).

    decode(raw, ts=None) -> list[Normalised]
        raw is one wire unit as received. ts is the receive timestamp (store-clock
        seconds) for wire formats that carry no time of their own (SOME/IP, CAN).
        Stateful adapters (ISO-TP, SOME/IP service expiry) return [] until a unit
        completes a message.

Normalised = (ts, source_protocol, name, value, unit, raw_ref). `name` is a dotted VSS path
("Vehicle.Speed") for signals and an UPPER_SNAKE event type ("DTC_CONFIRMED") for events.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

PROTOCOLS = ("can_fd", "uds", "someip", "vhal", "qnx", "adas", "camera")


class IngestError(ValueError):
    """A wire unit that cannot be encoded or decoded. Counted and skipped by the pipeline."""


@dataclass(frozen=True)
class Normalised:
    ts: float
    source_protocol: str
    name: str
    value: Any
    unit: str = ""
    raw_ref: str = ""

    @property
    def is_signal(self) -> bool:
        return self.name.startswith("Vehicle.")

    def as_tuple(self) -> tuple:
        return (self.ts, self.source_protocol, self.name, self.value, self.unit, self.raw_ref)


class Adapter:
    """Base class. Subclasses set `protocol` and implement encode and decode."""

    protocol: str = ""

    def encode(self, record: dict) -> list[bytes]:
        raise NotImplementedError

    def decode(self, raw: bytes, ts: float | None = None) -> list[Normalised]:
        raise NotImplementedError
