"""Receive-only SocketCAN capture helper for production vehicle bus taps.

Unlike ingest/replay.py (which embeds a VcanTx simulator to replay test timelines on vcan0),
this module contains ZERO transmit calls (no send/sendto/sendall/sendmsg) and applies a kernel
CAN_RAW_FILTER on the receive socket.

Security boundary (honest scope):
  - The capture code has no transmit path, and systemd seccomp in vehiclegpt-ingest-rx.service
    blocks sendto/sendmsg/sendmmsg (EPERM).
  - Seccomp does NOT block write()/writev() on a SocketCAN fd, because SQLite needs write().
  - Kernel-enforced one-way isolation requires a root-configured one-way can-gw (cangw) rule
    forwarding can0 -> vcan_ro into an isolated network namespace (see safety/setup_oneway_can_gw.sh),
    paired on physical CAN hardware with:
      ip link set can0 type can bitrate 500000 listen-only on
"""
from __future__ import annotations

import argparse
import json
import signal
import socket
import sqlite3
import struct
import sys
import time
from typing import Iterable, Iterator

from demo import store as store_mod
from . import can_fd, router
from .base import IngestError

CAN_RAW = 1
SOL_CAN_RAW = 101
CAN_RAW_FILTER = 1
CAN_RAW_FD_FRAMES = 5
CAN_EFF_MASK = 0x1FFFFFFF
CAN_SFF_MASK = 0x000007FF


def open_rx_socket(iface: str, allowed_ids: Iterable[int] | None = None,
                   can_fd_en: bool = True, timeout_s: float = 0.5) -> socket.socket:
    """Open a SocketCAN receive socket with an optional kernel CAN_RAW_FILTER allow-list."""
    sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, CAN_RAW)
    if can_fd_en:
        try:
            sock.setsockopt(SOL_CAN_RAW, CAN_RAW_FD_FRAMES, 1)
        except OSError:
            pass
    if allowed_ids is not None:
        packed = b"".join(
            struct.pack("=II", cid & CAN_EFF_MASK, CAN_EFF_MASK if cid > CAN_SFF_MASK else CAN_SFF_MASK)
            for cid in allowed_ids
        )
        if packed:
            sock.setsockopt(SOL_CAN_RAW, CAN_RAW_FILTER, packed)
    sock.settimeout(timeout_s)
    sock.bind((iface,))
    return sock


def iter_frames(sock: socket.socket, max_frames: int | None = None) -> Iterator[bytes]:
    """Yield raw CAN / CAN-FD frames from an already-bound receive socket (never transmits)."""
    count = 0
    while max_frames is None or count < max_frames:
        try:
            frame = sock.recv(72)
        except TimeoutError:
            break
        if not frame:
            break
        yield frame
        count += 1


def ingest_frames_to_store(
    frames: Iterable[bytes],
    conn: sqlite3.Connection,
    adapter: can_fd.CanFdAdapter | None = None,
    *,
    now_fn=time.time,
) -> dict:
    """Decode raw CAN/CAN-FD receive frames and write normalised rows to SQLite (RX-only)."""
    ad = adapter or can_fd.CanFdAdapter()
    router.ensure_schema(conn)
    router.register_sources(conn, [ad.protocol])
    rx_frames = 0
    decode_errors = 0
    written = 0
    batch = []
    for raw in frames:
        rx_frames += 1
        try:
            batch.extend(ad.decode(raw, now_fn()))
        except (IngestError, ValueError):
            decode_errors += 1
        if len(batch) >= 64:
            st = router.write(conn, batch)
            written += st.signals
            batch.clear()
    if batch:
        st = router.write(conn, batch)
        written += st.signals
    return {"rx_frames": rx_frames, "signals_written": written, "decode_errors": decode_errors}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Receive-only SocketCAN -> SQLite ingest daemon (zero TX path)")
    ap.add_argument("--iface", default="can0", help="SocketCAN interface (e.g. can0 or vcan0)")
    ap.add_argument("--db", required=True, help="SQLite store path")
    ap.add_argument("--duration", type=float, default=0.0, help="Seconds to run (0 = until SIGTERM/SIGINT)")
    ap.add_argument("--timeout", type=float, default=0.5, help="Socket recv timeout in seconds")
    args = ap.parse_args(argv)

    stop = {"flag": False}

    def _on_sig(_signum, _frame):
        stop["flag"] = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    ad = can_fd.CanFdAdapter()
    conn = sqlite3.connect(args.db, timeout=30.0)
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA busy_timeout = 15000")
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='sources'").fetchone() is None:
        conn.executescript(store_mod.SCHEMA)
    sock = open_rx_socket(args.iface, allowed_ids=ad.messages.keys(), timeout_s=args.timeout)
    t_end = (time.monotonic() + args.duration) if args.duration > 0 else None

    def _stream():
        while not stop["flag"]:
            if t_end is not None and time.monotonic() >= t_end:
                break
            try:
                frame = sock.recv(72)
            except TimeoutError:
                continue
            if frame:
                yield frame

    try:
        summary = ingest_frames_to_store(_stream(), conn, ad)
    finally:
        sock.close()
        conn.close()
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
