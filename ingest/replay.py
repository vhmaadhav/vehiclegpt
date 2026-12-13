"""Timeline replay: encode -> transport -> decode -> store, at real time, N x speed, or max rate.

Timeline file: JSON lines, one record per line, sorted by ts:
    {"ts": 12.5, "protocol": "uds", "payload": {...}}
- ts: seconds from the start of the timeline (float). Absolute store time is
  demo.catalogue.BASE_TS + ts.
- protocol: one of can_fd, uds, someip, vhal, qnx, adas, camera.
- payload: the adapter-specific dict (see each adapter module for its keys).

Transports (all carry the CAN channel as "can" and classify frames by CAN id on receive):
- VcanLink: SocketCAN vcan0. The replayer transmits with VcanTx; the ingest side reads with
  VcanRx (read-only). Used when vcan0 exists.
- UdpLink: one loopback UDP socket pair per channel (127.0.0.1, ephemeral ports). Each
  datagram is an 8-byte big-endian store timestamp followed by the wire bytes. Used when
  vcan0 is missing (no sudo is ever run to create it) and for SOME/IP, ADAS, camera, QNX and VHAL.
- InProcessLink: a deque. Used by the tests.

Run:
    python3 -m ingest.replay --write-sample ingest/data/sample_timeline_30s.jsonl --duration 30
    python3 -m ingest.replay --timeline ingest/data/sample_timeline_30s.jsonl --speed 1 --db run.sqlite
    python3 -m ingest.replay --timeline ... --speed max --duration 120 --loop --max-temp 78
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import math
import os
import random
import resource
import socket
import sqlite3
import struct
import sys
import time

from demo.catalogue import BASE_TS
from privacy import db as _priv_db

from .adas import AdasAdapter
from .base import PROTOCOLS, Adapter
from .camera import CameraAdapter
from .can_fd import CanFdAdapter
from .qnx import QnxAdapter
from .router import WriteStats, ensure_schema, register_sources, write
from .someip import SomeIpAdapter
from .uds import UdsAdapter
from .vhal import VhalAdapter
from .socketcan import VcanRx, VcanTx, vcan_available

CAN_CHANNEL = "can"
CAN_ROUTE = {0x300: "can_fd", 0x310: "can_fd", 0x320: "can_fd", 0x330: "can_fd",
             0x7E8: "uds"}   # BMS_Status, PT_Vehicle, VCU_Dynamics, BMS_Energy, UDS response
DEFAULT_SAMPLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "sample_timeline_30s.jsonl")


def make_adapters() -> dict[str, Adapter]:
    return {"can_fd": CanFdAdapter(), "uds": UdsAdapter(), "someip": SomeIpAdapter(),
            "vhal": VhalAdapter(), "qnx": QnxAdapter(), "adas": AdasAdapter(),
            "camera": CameraAdapter()}


# ---------- transports ------------------------------------------------------------------

class InProcessLink:
    def __init__(self):
        self._q: collections.deque = collections.deque()

    def send(self, channel: str, ts: float, wire: bytes) -> None:
        self._q.append((channel, ts, bytes(wire)))

    def poll(self) -> list[tuple[str, float, bytes]]:
        out = list(self._q)
        self._q.clear()
        return out

    def close(self) -> None:
        pass


class UdpLink:
    def __init__(self, channels: list[str], rcvbuf: int = 4 << 20):
        self._rx: dict[str, socket.socket] = {}
        self._tx: dict[str, socket.socket] = {}
        self.send_drops: collections.Counter = collections.Counter()
        for ch in channels:
            rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            rx.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)
            rx.bind(("127.0.0.1", 0))
            rx.setblocking(False)
            tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            tx.connect(rx.getsockname())
            tx.setblocking(False)
            self._rx[ch] = rx
            self._tx[ch] = tx

    def send(self, channel: str, ts: float, wire: bytes) -> None:
        try:
            self._tx[channel].send(struct.pack(">d", ts) + bytes(wire))
        except BlockingIOError:
            self.send_drops[channel] += 1

    def poll(self) -> list[tuple[str, float, bytes]]:
        out = []
        for ch, rx in self._rx.items():
            while True:
                try:
                    data = rx.recv(65535)
                except BlockingIOError:
                    break
                if len(data) >= 8:
                    out.append((ch, struct.unpack(">d", data[:8])[0], data[8:]))
        return out

    def close(self) -> None:
        for s in list(self._rx.values()) + list(self._tx.values()):
            s.close()


class VcanLink:
    """CAN over SocketCAN. Frames carry no time, so the timeline stamps are kept in a FIFO
    (vcan is loopback and in order). A dropped frame shifts the FIFO; counted by the pipeline."""

    def __init__(self, iface: str = "vcan0"):
        self.rx = VcanRx(iface)
        self.tx = VcanTx(iface)
        self._stamps: collections.deque = collections.deque()

    def send(self, channel: str, ts: float, wire: bytes) -> None:
        self._stamps.append(ts)
        self.tx.send_raw(bytes(wire))

    def poll(self) -> list[tuple[str, float, bytes]]:
        out = []
        while True:
            raw = self.rx.recv_raw()
            if raw is None:
                break
            ts = self._stamps.popleft() if self._stamps else 0.0
            out.append((CAN_CHANNEL, ts, raw))
        return out

    def close(self) -> None:
        self.rx.close()
        self.tx.close()


class CombinedLink:
    """CAN via vcan when available, otherwise via loopback UDP; everything else via UDP."""

    def __init__(self, can_mode: str = "auto", iface: str = "vcan0"):
        # The UDP side always has a CAN channel too, for the no-vcan fallback.
        self.udp = UdpLink([c for c in PROTOCOLS if c not in ("can_fd", "uds")] + [CAN_CHANNEL])
        use_vcan = can_mode == "vcan" or (can_mode == "auto" and vcan_available(iface))
        if can_mode == "vcan" and not use_vcan:
            raise RuntimeError(f"{iface} is not available")
        self.vcan = VcanLink(iface) if use_vcan else None
        self.transport = "vcan" if use_vcan else "udp-loopback"

    def send(self, channel: str, ts: float, wire: bytes) -> None:
        if channel == CAN_CHANNEL and self.vcan is not None:
            self.vcan.send(channel, ts, wire)
        else:
            self.udp.send(channel, ts, wire)

    def poll(self):
        out = self.udp.poll()
        if self.vcan is not None:
            out += self.vcan.poll()
        return out

    def close(self) -> None:
        self.udp.close()
        if self.vcan is not None:
            self.vcan.close()


# ---------- pipeline --------------------------------------------------------------------

class Pipeline:
    def __init__(self, link, adapters: dict[str, Adapter], *, conn: sqlite3.Connection | None = None,
                 batch_size: int = 500):
        self.link = link
        self.adapters = adapters
        self.conn = conn
        self.batch_size = batch_size
        self.sent: collections.Counter = collections.Counter()
        self.received: collections.Counter = collections.Counter()
        self.normalised: collections.Counter = collections.Counter()
        self.decode_errors: collections.Counter = collections.Counter()
        self.unrouted = 0
        self.write_stats = WriteStats()
        self.clock = BASE_TS
        self._pending: list = []

    def emit(self, record: dict) -> None:
        """record has absolute ts. Encodes and transmits every wire unit."""
        proto = record["protocol"]
        adapter = self.adapters[proto]
        self.clock = max(self.clock, record["ts"])
        for wire in adapter.encode(record):
            channel = CAN_CHANNEL if proto in ("can_fd", "uds") else proto
            self.link.send(channel, record["ts"], wire)
            self.sent[proto] += 1

    def _classify(self, channel: str, wire: bytes) -> str | None:
        if channel != CAN_CHANNEL:
            return channel
        if len(wire) < 4:
            return None
        can_id = struct.unpack_from("=I", wire)[0] & 0x1FFFFFFF
        return CAN_ROUTE.get(can_id)

    def drain(self) -> None:
        for channel, ts, wire in self.link.poll():
            proto = self._classify(channel, wire)
            if proto is None:
                self.unrouted += 1
                continue
            self.received[proto] += 1
            try:
                items = self.adapters[proto].decode(wire, ts)
            except (ValueError, TypeError, KeyError, IndexError, struct.error):
                self.decode_errors[proto] += 1
                continue
            for item in items:
                self.normalised[proto] += 1
                self._pending.append(item)
        for proto in ("someip",):
            if proto in self.adapters:
                for item in self.adapters[proto].expire(self.clock):
                    self.normalised[proto] += 1
                    self._pending.append(item)
        if self.conn is not None and len(self._pending) >= self.batch_size:
            self.flush()

    def flush(self) -> None:
        if self.conn is not None and self._pending:
            self.write_stats.add(write(self.conn, self._pending))
        self._pending = []

    def finish(self, quiet_s: float = 0.5) -> None:
        """Drain until nothing arrives for quiet_s, then flush."""
        last = time.monotonic()
        while time.monotonic() - last < quiet_s:
            before = sum(self.received.values())
            self.drain()
            if sum(self.received.values()) != before:
                last = time.monotonic()
            else:
                time.sleep(0.01)
        self.flush()


# ---------- timeline --------------------------------------------------------------------

def read_timeline(path: str) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if set(rec) != {"ts", "protocol", "payload"}:
                raise ValueError(f"line {n}: a record has exactly ts, protocol, payload")
            if rec["protocol"] not in PROTOCOLS:
                raise ValueError(f"line {n}: unknown protocol {rec['protocol']!r}")
            records.append(rec)
    records.sort(key=lambda r: r["ts"])
    return records


def build_sample_timeline(duration_s: float = 30.0, seed: int = 20261129) -> list[dict]:
    """A deterministic timeline that exercises all seven protocols."""
    rng = random.Random(seed)
    recs: list[dict] = []

    def add(t: float, proto: str, payload: dict) -> None:
        recs.append({"ts": round(t, 3), "protocol": proto, "payload": payload})

    def speed_at(t: float) -> float:
        return max(0.0, 40.0 + 30.0 * math.sin(t / 8.0))

    def soc_at(t: float) -> float:
        return 80.0 - 0.02 * t

    def temp_at(t: float) -> float:
        return 28.0 + 6.0 * math.sin(t / 20.0)

    for k in range(int(duration_s * 10)):                       # BMS_Status at 10 Hz
        t = k * 0.1
        signals = {"pack_soc": round(soc_at(t), 2), "pack_temp": round(temp_at(t), 2),
                   "pack_voltage": 390.2, "pack_current": -12.5}
        for i in range(1, 17):
            signals[f"cell_temp_{i:02d}"] = round(temp_at(t) + rng.uniform(-1.0, 1.0), 1)
        add(t, "can_fd", {"message": "BMS_Status", "signals": signals})
    for k in range(int(duration_s * 20)):                       # PT_Vehicle at 20 Hz
        t = k * 0.05
        add(t, "can_fd", {"message": "PT_Vehicle",
                          "signals": {"vehicle_speed": round(speed_at(t), 2), "motor_torque": 45.0}})

    if duration_s >= 12:                                         # DTC reports with freeze frames
        add(12.0, "uds", {"dtcs": [{"code": "P0113", "status": 0x09,
                                    "freeze": {"temp_c": round(temp_at(12.0), 1),
                                               "soc_pct": round(soc_at(12.0), 1)}}]})
    if duration_s >= 20:
        add(20.0, "uds", {"dtcs": [{"code": "U0100", "status": 0x08}]})

    down_from, down_to = 15.0, 18.0                              # SOME/IP offer, stop, re-offer
    for k in range(int(duration_s)):
        t = float(k)
        if not down_from <= t < down_to:
            add(t, "someip", {"kind": "offer", "service": 0x4010, "instance": 1, "ttl": 3})
            add(t + 0.25, "someip", {"kind": "event", "service": 0x4010, "signal": "soc_pct",
                                     "value": round(soc_at(t), 2)})
            add(t + 0.5, "someip", {"kind": "event", "service": 0x4010, "signal": "battery_temp_c",
                                    "value": round(temp_at(t), 2)})
    add(down_from, "someip", {"kind": "stop_offer", "service": 0x4010, "instance": 1})

    for k in range(int(duration_s * 5)):                         # VHAL speed at 5 Hz, m/s
        t = k * 0.2
        add(t, "vhal", {"prop": "PERF_VEHICLE_SPEED", "area": 0, "value": round(speed_at(t) / 3.6, 3)})
    for k in range(int(duration_s)):                             # VHAL battery level at 1 Hz, Wh
        add(float(k), "vhal", {"prop": "EV_BATTERY_LEVEL", "area": 0,
                               "value": round(soc_at(float(k)) * 750.0, 1)})
    add(0.0, "vhal", {"prop": "GEAR_SELECTION", "area": 0, "value": 8})
    add(5.0, "vhal", {"prop": "HVAC_TEMPERATURE_SET", "area": 0, "value": 21.5})
    if duration_s > 25:
        add(25.0, "vhal", {"prop": "GEAR_SELECTION", "area": 0, "value": 4})

    bufsets = ["io-pkt", "dev-hid", "procnto", "dev-gps", "devb-sdmmc"]
    for k in range(int(duration_s / 2.5)):                       # QNX log lines
        t = k * 2.5 + 0.1
        roll = rng.random()
        sev = "INFO" if roll < 0.7 else ("WARN" if roll < 0.9 else "ERR")
        msg = {"INFO": "heartbeat ok", "WARN": "retry after timeout", "ERR": "device not responding"}[sev]
        add(t, "qnx", {"bufset": rng.choice(bufsets), "sev": sev, "pid": rng.randint(200, 4000),
                       "tid": rng.randint(1, 8), "message": msg})

    events = [(11.0, "ADAS_TAKEOVER_REQUEST", "system_fault", 55.0),
              (11.5, "ADAS_DISENGAGE", "driver_brake", 62.5),
              (22.0, "AEB_ACTIVATION", "emergency_brake", 48.0)]
    for t, ev, reason, kmh in events:
        if t >= duration_s:
            continue
        add(t, "adas", {"event": ev, "reason": reason, "speed_kmh": kmh})
        if ev != "ADAS_TAKEOVER_REQUEST":
            add(t, "camera", {"camera_id": "front_wide", "trigger": ev,
                              "frame_sha256": hashlib.sha256(f"frame-{t}-{ev}".encode()).hexdigest()})

    recs.sort(key=lambda r: r["ts"])
    return recs


# ---------- run -------------------------------------------------------------------------

def cpu_temp_c() -> float | None:
    """Hottest thermal zone in degrees Celsius, or None if no zone is readable."""
    temps = []
    for path in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            with open(path, encoding="utf-8") as fh:
                temps.append(int(fh.read().strip()) / 1000.0)
        except (OSError, ValueError):
            continue
    return max(temps) if temps else None


def run_replay(records: list[dict], pipeline: Pipeline, *, speed: float | None = 1.0,
               duration_s: float | None = None, loop: bool = False, max_temp_c: float | None = None,
               temp_every_s: float = 5.0) -> dict:
    """speed=None runs at the maximum rate. Returns a report dict."""
    if not records:
        raise ValueError("empty timeline")
    period = records[-1]["ts"] + 1e-3
    usage0 = resource.getrusage(resource.RUSAGE_SELF)
    wall0 = time.monotonic()
    temps: list[float] = []
    next_temp = wall0
    stop = "timeline finished"
    loop_index = 0
    while True:
        for rec in records:
            rel = rec["ts"] + loop_index * period
            now = time.monotonic()
            if duration_s is not None and now - wall0 >= duration_s:
                stop = "duration reached"
                break
            if max_temp_c is not None and now >= next_temp:
                t = cpu_temp_c()
                if t is not None:
                    temps.append(t)
                    if t >= max_temp_c:
                        stop = f"temperature {t:.1f} C reached the {max_temp_c:.0f} C limit"
                        break
                next_temp = now + temp_every_s
            if speed:
                due = wall0 + rel / speed
                timed_out = False
                while True:
                    remaining = due - time.monotonic()
                    if remaining <= 0:
                        break
                    if duration_s is not None and time.monotonic() - wall0 >= duration_s:
                        timed_out = True
                        break
                    pipeline.drain()
                    time.sleep(min(remaining, 0.02))
                if timed_out:
                    stop = "duration reached"
                    break
            pipeline.emit(dict(rec, ts=BASE_TS + rel))
            pipeline.drain()
        else:
            if loop:
                loop_index += 1
                continue
        break
    pipeline.finish()
    wall = time.monotonic() - wall0
    usage1 = resource.getrusage(resource.RUSAGE_SELF)
    cpu_s = (usage1.ru_utime - usage0.ru_utime) + (usage1.ru_stime - usage0.ru_stime)
    sent = sum(pipeline.sent.values())
    received = sum(pipeline.received.values())
    per = {}
    for proto in sorted(set(pipeline.sent) | set(pipeline.received)):
        s, r = pipeline.sent[proto], pipeline.received[proto]
        per[proto] = {"sent": s, "received": r, "dropped": s - r,
                      "normalised": pipeline.normalised[proto],
                      "decode_errors": pipeline.decode_errors[proto]}
    return {
        "stop": stop,
        "loops": loop_index + 1,
        "speed": speed if speed else "max",
        "wall_s": round(wall, 2),
        "frames_or_units_sent": sent,
        "frames_or_units_received": received,
        "units_per_s": round(received / wall, 1) if wall else 0.0,
        "normalised_total": sum(pipeline.normalised.values()),
        "normalised_per_s": round(sum(pipeline.normalised.values()) / wall, 1) if wall else 0.0,
        "dropped_total": sent - received,
        "unrouted": pipeline.unrouted,
        "cpu_percent": round(100.0 * cpu_s / wall, 1) if wall else 0.0,
        "maxrss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        "temp_c_min": min(temps) if temps else None,
        "temp_c_max": max(temps) if temps else None,
        "store_write": pipeline.write_stats.__dict__ if pipeline.conn is not None else None,
        "per_protocol": per,
    }


def create_empty_store(path: str, *, device_key: bytes | None = None) -> None:
    """Create the base store schema (no data) if the file does not exist yet."""
    from demo import store as demo_store

    conn = _priv_db.connect(path, device_key=device_key)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(demo_store.SCHEMA)
    finally:
        conn.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Replay a timeline through the ingest adapters.")
    ap.add_argument("--timeline", default=DEFAULT_SAMPLE)
    ap.add_argument("--write-sample", metavar="PATH", help="write the built-in sample timeline and exit")
    ap.add_argument("--duration", type=float, default=None, help="wall-clock seconds to run")
    ap.add_argument("--speed", default="1", help="multiplier, or 'max'")
    ap.add_argument("--loop", action="store_true", help="repeat the timeline until --duration")
    ap.add_argument("--db", help="store to write into (created with the base schema if missing)")
    ap.add_argument("--can", choices=("auto", "vcan", "udp"), default="auto")
    ap.add_argument("--max-temp", type=float, default=None, help="stop if the hottest zone reaches this C")
    ap.add_argument("--json-out", help="write the report to this path as well")
    args = ap.parse_args(argv)

    if args.write_sample:
        recs = build_sample_timeline(args.duration or 30.0)
        with open(args.write_sample, "w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, separators=(",", ":")) + "\n")
        print(f"wrote {len(recs)} records to {args.write_sample}")
        return 0

    records = read_timeline(args.timeline)
    speed = None if args.speed == "max" else float(args.speed)
    conn = None
    if args.db:
        if not os.path.exists(args.db):
            create_empty_store(args.db)
        conn = _priv_db.connect(args.db)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        ensure_schema(conn)
        register_sources(conn, PROTOCOLS)
    link = CombinedLink(args.can)
    pipeline = Pipeline(link, make_adapters(), conn=conn)
    report = run_replay(records, pipeline, speed=speed, duration_s=args.duration,
                        loop=args.loop, max_temp_c=args.max_temp)
    report["transport_can"] = link.transport
    report["timeline"] = args.timeline
    link.close()
    if conn is not None:
        conn.close()
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
