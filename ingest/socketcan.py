"""SocketCAN frame bytes (the kernel's struct can_frame / canfd_frame) and vcan sockets.

Frames are plain bytes so the adapters stay pure Python and testable without a kernel
interface. Only VcanRx and VcanTx touch the kernel, and only on Linux with a vcan interface.

VcanRx has no send method on purpose: the AI side is receive-only. VcanTx is used only by the
test replayer (ingest/replay.py) to put frames on the bus.
"""
from __future__ import annotations

import socket
import struct
from typing import NamedTuple

CAN_EFF_FLAG = 0x80000000
CAN_EFF_MASK = 0x1FFFFFFF
CANFD_BRS = 0x01
CANFD_FDF = 0x04
SOL_CAN_RAW = getattr(socket, "SOL_CAN_RAW", 101)
CAN_RAW_FD_FRAMES = getattr(socket, "CAN_RAW_FD_FRAMES", 5)

CLASSIC = struct.Struct("=IB3x8s")     # struct can_frame: 16 bytes
FD = struct.Struct("=IBB2x64s")        # struct canfd_frame: 72 bytes
FD_LENGTHS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 32, 48, 64)


class CanFrame(NamedTuple):
    can_id: int
    data: bytes
    fd: bool
    brs: bool


def pack_frame(can_id: int, data: bytes, *, fd: bool = False, brs: bool = False) -> bytes:
    """Encode one standard or extended CAN frame as SocketCAN struct bytes."""
    if not 0 <= can_id <= CAN_EFF_MASK:
        raise ValueError(f"CAN id out of range: {can_id:#x}")
    data = bytes(data)
    if fd:
        if len(data) not in FD_LENGTHS:
            raise ValueError(f"{len(data)} is not a valid CAN-FD length")
        flags = CANFD_FDF | (CANFD_BRS if brs else 0)
        return FD.pack(can_id, len(data), flags, data.ljust(64, b"\0"))
    if len(data) > 8:
        raise ValueError("classic CAN payload is at most 8 bytes")
    return CLASSIC.pack(can_id, len(data), data.ljust(8, b"\0"))


def unpack_frame(raw: bytes) -> CanFrame:
    """Decode SocketCAN struct bytes (16 for classic, 72 for FD)."""
    if len(raw) == CLASSIC.size:
        can_id, dlc, data = CLASSIC.unpack(raw)
        return CanFrame(can_id & CAN_EFF_MASK, data[:dlc], False, False)
    if len(raw) == FD.size:
        can_id, length, flags, data = FD.unpack(raw)
        if length not in FD_LENGTHS:
            raise ValueError(f"invalid CAN-FD length {length}")
        return CanFrame(can_id & CAN_EFF_MASK, data[:length], True, bool(flags & CANFD_BRS))
    raise ValueError(f"not a SocketCAN frame: {len(raw)} bytes")


def _open(iface: str) -> socket.socket:
    sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    sock.setsockopt(SOL_CAN_RAW, CAN_RAW_FD_FRAMES, 1)
    sock.bind((iface,))
    return sock


class VcanRx:
    """Receive-only SocketCAN socket (CAN-FD frames enabled). Deliberately has no send()."""

    def __init__(self, iface: str = "vcan0"):
        self._sock = _open(iface)
        self._sock.setblocking(False)

    def fileno(self) -> int:
        return self._sock.fileno()

    def recv_raw(self) -> bytes | None:
        try:
            return self._sock.recv(FD.size)
        except BlockingIOError:
            return None

    def close(self) -> None:
        self._sock.close()


class VcanTx:
    """Transmit socket for the test replayer only. Not used by the ingest path."""

    def __init__(self, iface: str = "vcan0"):
        self._sock = _open(iface)

    def send_raw(self, raw: bytes) -> None:
        self._sock.send(raw)

    def close(self) -> None:
        self._sock.close()


def vcan_available(iface: str = "vcan0") -> bool:
    """True if a SocketCAN interface can be opened for receive. Never runs sudo."""
    if not hasattr(socket, "AF_CAN"):
        return False
    try:
        VcanRx(iface).close()
        return True
    except OSError:
        return False
