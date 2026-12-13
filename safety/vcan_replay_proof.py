"""Proof 2: replay a CAN frame set on a virtual bus and capture it with a receive-only socket.

Outer mode: writes a deterministic synthetic candump-format log (seeded), then runs the inner
step inside `unshare -rn` (private user and network namespace, so no root is needed and the
only interface is loopback plus the vcan0 this script creates).

Inner mode: creates vcan0, replays every frame from the log on a sending socket, captures on a
separate receive-only socket (the receiver never writes), and compares the captured frames
with the replayed ones in order (id, extended flag, DLC, data bytes).

If the kernel refuses to create vcan0 in that namespace, the proof is BLOCKED (exit 2), not
faked. The commands Maadhav can run in the host namespace are printed in that case.

Run:  python3 -B safety/vcan_replay_proof.py
Output saved to: results/safety/vcan_replay_proof.txt
"""
from __future__ import annotations

import hashlib
import os
import random
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import BLOCKED, FAIL, PASS, Report  # noqa: E402

NAME = "vcan_replay_proof"
CMD = "python3 -B safety/vcan_replay_proof.py"
SEED = 20261122
N_FRAMES = 500
EFF = 0x80000000          # CAN_EFF_FLAG: extended (29-bit) identifier
FRAME_FMT = "=IB3x8s"     # struct can_frame: id, dlc, 3 pad bytes, 8 data bytes
EXIT_NO_VCAN = 3          # inner-mode code: vcan0 could not be created


def synthetic_candump(path: str) -> int:
    """Write a deterministic candump-format log. Returns the number of frames written."""
    rng = random.Random(SEED)
    lines = []
    for i in range(N_FRAMES):
        ext = rng.random() < 0.1
        dlc = rng.randrange(0, 9)
        data = bytes(rng.randrange(256) for _ in range(dlc)).hex().upper()
        ts = 1700000000.0 + i * 0.01
        if ext:
            cid = f"{rng.randrange(0, 0x20000000):08X}"
        else:
            cid = f"{rng.randrange(0, 0x800):03X}"
        lines.append(f"({ts:.6f}) vcan0 {cid}#{data}")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return len(lines)


def parse_candump(path: str) -> list[tuple[int, bool, int, bytes]]:
    frames = []
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            tok = raw.split()[-1]
            cid_hex, data_hex = tok.split("#")
            ext = len(cid_hex) == 8
            data = bytes.fromhex(data_hex)
            frames.append((int(cid_hex, 16), ext, len(data), data))
    return frames


def inner(log_path: str) -> int:
    """Runs inside the private namespace."""
    import json
    import socket
    import struct
    import subprocess as sp

    made = sp.run(["ip", "link", "add", "dev", "vcan0", "type", "vcan"],
                  capture_output=True, text=True)
    if made.returncode != 0:
        print("vcan0 could not be created in the private namespace: " + made.stderr.strip())
        return EXIT_NO_VCAN
    sp.run(["ip", "link", "set", "up", "vcan0"], check=True)
    print("ip -details link show vcan0:")
    print(sp.run(["ip", "-details", "link", "show", "vcan0"], capture_output=True,
                 text=True).stdout.rstrip())
    lo = sp.run(["ip", "link", "set", "vcan0", "type", "can", "listen-only", "on"],
                capture_output=True, text=True)
    print("listen-only on vcan0 (kernel link flag): rc=%d %s" % (
        lo.returncode, (lo.stderr.strip() or "accepted")))
    print("listen-only is therefore enforced by the capture socket: it only calls recv().")
    print("")

    sent = parse_candump(log_path)
    tx = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    tx.bind(("vcan0",))
    rx = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    rx.bind(("vcan0",))
    rx.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 22)
    rx.settimeout(2.0)

    for cid, ext, dlc, data in sent:
        frame_id = cid | (EFF if ext else 0)
        tx.send(struct.pack(FRAME_FMT, frame_id, dlc, data.ljust(8, b"\0")))

    got: list[tuple[int, bool, int, bytes]] = []
    timed_out = False
    while len(got) < len(sent):
        try:
            raw = rx.recv(16)
        except socket.timeout:
            timed_out = True
            break
        frame_id, dlc, data = struct.unpack(FRAME_FMT, raw)
        ext = bool(frame_id & EFF)
        cid = frame_id & (0x1FFFFFFF if ext else 0x7FF)
        got.append((cid, ext, dlc, data[:dlc]))
    rx.settimeout(0.5)
    extra = 0
    try:
        while True:
            rx.recv(16)
            extra += 1
    except socket.timeout:
        pass

    mism = [i for i in range(max(len(sent), len(got)))
            if i >= len(sent) or i >= len(got) or sent[i] != got[i]]

    def digest(rows):
        return hashlib.sha256("\n".join(repr(r) for r in rows).encode()).hexdigest()

    print("first frames replayed (id, ext, dlc, data):")
    for row in sent[:5]:
        print("  sent     %s" % (row,))
    print("first frames captured:")
    for row in got[:5]:
        print("  captured %s" % (row,))
    if mism:
        print("first mismatching positions: %s" % mism[:10])
    print("sha256 of replayed set: " + digest(sent))
    print("sha256 of captured set: " + digest(got))
    print("COMPARE sent=%d captured=%d mismatches=%d extra_after=%d timed_out=%s" % (
        len(sent), len(got), len(mism), extra, timed_out))
    sp.run(["ip", "link", "del", "dev", "vcan0"], capture_output=True, text=True)
    ok = not mism and extra == 0 and not timed_out and len(got) == len(sent)
    return 0 if ok else 1


def outer() -> int:
    rep = Report(NAME, "Proof 2: vcan replay with a receive-only capture", CMD)
    for tool in ("unshare", "ip"):
        if not shutil.which(tool):
            rep.line(f"BLOCKED: {tool} is not installed.")
            return rep.finish(BLOCKED, f"{tool} missing")

    workdir = os.environ.get("SAFETY_WORKDIR") or tempfile.mkdtemp(prefix="safety-")
    os.makedirs(workdir, exist_ok=True)
    log_path = os.path.join(workdir, "vcan_replay_synthetic.log")
    n = synthetic_candump(log_path)
    with open(log_path, "rb") as fh:
        log_sha = hashlib.sha256(fh.read()).hexdigest()
    rep.line(f"frame set: synthetic, seed {SEED}, {n} frames (about 10% extended IDs)")
    rep.line(f"replay log: {log_path}")
    rep.line(f"replay log sha256: {log_sha}")
    rep.line("")
    rep.line("== inner run inside unshare -rn (private namespace; only lo and vcan0) ==")

    run = subprocess.run(
        ["unshare", "-rn", "python3", "-I", "-B", os.path.abspath(__file__), "--inner", log_path],
        capture_output=True, text=True, timeout=600)
    rep.block(run.stdout.rstrip())
    if run.stderr.strip():
        rep.line("stderr:")
        rep.block(run.stderr.rstrip())
    rep.line("")

    if run.returncode == EXIT_NO_VCAN:
        rep.line("BLOCKED: this kernel would not create vcan0 for an unprivileged namespace.")
        rep.line("The host-namespace commands Maadhav can run instead (needs sudo password):")
        rep.line("  sudo modprobe vcan")
        rep.line("  sudo ip link add dev vcan0 type vcan")
        rep.line("  sudo ip link set up vcan0")
        rep.line("then re-run: python3 -B safety/vcan_replay_proof.py")
        return rep.finish(BLOCKED, "vcan0 unavailable (module or privilege)")
    if run.returncode == 0 and "mismatches=0" in run.stdout and "captured=%d" % n in run.stdout:
        return rep.finish(PASS, f"{n} replayed frames captured on vcan0 in order, identical "
                                f"id/ext/dlc/data, nothing extra, receiver never transmits")
    return rep.finish(FAIL, "captured frames differ from the replayed frames (see COMPARE line)")


def main() -> int:
    if "--inner" in sys.argv:
        return inner(sys.argv[sys.argv.index("--inner") + 1])
    return outer()


if __name__ == "__main__":
    sys.exit(main())
