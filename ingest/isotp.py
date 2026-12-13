"""ISO 15765-2 (ISO-TP) segmentation and reassembly, pure Python.

Implemented: single frame (SF), first frame (FF), consecutive frame (CF), flow control (FC)
frame generation by the receiver. Classic CAN (8-byte payload, 12-bit length) and CAN-FD
(64-byte payload, escaped SF length and 32-bit FF length) are both covered.

Simplifications, stated honestly:
- The sender (segment) assumes the receiver answers with ContinueToSend, BlockSize 0 and
  STmin 0. It does not pause for flow-control frames; the replay is a bus simulator, not a
  real tester. The receiver generates FC frames with the values it is told to use.
- No N_As/N_Bs/N_Cr timers. A stalled multi-frame message is dropped on the next SF/FF.
- Padding uses 0xAA, a common choice; the length field is authoritative.
"""
from __future__ import annotations

PAD = 0xAA
PCI_SF, PCI_FF, PCI_CF, PCI_FC = 0x0, 0x1, 0x2, 0x3


class IsoTpError(ValueError):
    pass


def segment(data: bytes, dl: int = 8) -> list[bytes]:
    """Split one message into ISO-TP frames whose payloads are dl bytes (8 classic, 64 FD)."""
    if dl not in (8, 64):
        raise ValueError("dl must be 8 (classic) or 64 (CAN-FD)")
    data = bytes(data)
    n = len(data)
    if n == 0:
        raise IsoTpError("empty ISO-TP message")
    sf_cap = dl - 1 if dl == 8 else dl - 2
    if n <= sf_cap:
        head = bytes([n]) if dl == 8 else bytes([0x00, n])
        return [(head + data).ljust(dl, bytes([PAD]))]
    if dl == 8:
        if n > 4095:
            raise IsoTpError("classic ISO-TP length is at most 4095 bytes")
        ff = bytes([0x10 | (n >> 8), n & 0xFF])
        ff_cap = dl - 2
    elif n <= 4095:
        ff = bytes([0x10 | (n >> 8), n & 0xFF])
        ff_cap = dl - 2
    else:
        ff = bytes([0x10, 0x00]) + n.to_bytes(4, "big")
        ff_cap = dl - 6
    frames = [(ff + data[:ff_cap]).ljust(dl, bytes([PAD]))]
    rest = data[ff_cap:]
    sn = 1
    cf_cap = dl - 1
    for i in range(0, len(rest), cf_cap):
        frames.append((bytes([0x20 | (sn & 0xF)]) + rest[i:i + cf_cap]).ljust(dl, bytes([PAD])))
        sn = (sn + 1) & 0xF
    return frames


def flow_control(block_size: int = 0, st_min: int = 0, status: int = 0) -> bytes:
    """A flow-control frame payload: 0x30|status, BlockSize, STmin. 0 = ContinueToSend."""
    return bytes([0x30 | (status & 0x0F), block_size & 0xFF, st_min & 0xFF])


class IsoTpReassembler:
    """Feed one CAN payload at a time; returns the complete message when it is finished."""

    def __init__(self, dl: int = 8):
        if dl not in (8, 64):
            raise ValueError("dl must be 8 or 64")
        self.dl = dl
        self.flow_control_out: bytes | None = None
        self._reset()

    def _reset(self) -> None:
        self._buf: bytearray | None = None
        self._expected = 0
        self._sn = 0

    def feed(self, frame: bytes) -> bytes | None:
        frame = bytes(frame)
        if not frame:
            raise IsoTpError("empty frame")
        pci = frame[0] >> 4
        if pci == PCI_SF:
            if self.dl == 8:
                n, off = frame[0] & 0x0F, 1
            else:
                n, off = (frame[0] & 0x0F, 1) if frame[0] & 0x0F else (frame[1], 2)
            if n == 0 or off + n > len(frame):
                raise IsoTpError("bad single-frame length")
            self._reset()
            return frame[off:off + n]
        if pci == PCI_FF:
            n = ((frame[0] & 0x0F) << 8) | frame[1]
            off = 2
            if n == 0:
                n = int.from_bytes(frame[2:6], "big")
                off = 6
            self._reset()
            self._buf = bytearray(frame[off:])
            self._expected = n
            self._sn = 1
            self.flow_control_out = flow_control()
            if len(self._buf) >= n:
                msg = bytes(self._buf[:n])
                self._reset()
                return msg
            return None
        if pci == PCI_CF:
            if self._buf is None:
                raise IsoTpError("consecutive frame without a first frame")
            sn = frame[0] & 0x0F
            if sn != self._sn:
                self._reset()
                raise IsoTpError(f"sequence number {sn}, expected {self._sn}")
            self._buf += frame[1:]
            self._sn = (self._sn + 1) & 0xF
            if len(self._buf) >= self._expected:
                msg = bytes(self._buf[:self._expected])
                self._reset()
                return msg
            return None
        if pci == PCI_FC:
            return None  # the peer's flow control; the replay sender does not block on it
        raise IsoTpError(f"unknown PCI type {pci:#x}")
