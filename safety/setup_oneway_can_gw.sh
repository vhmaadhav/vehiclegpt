#!/usr/bin/env bash
# Kernel-enforced one-way CAN gateway (cangw + isolated network namespace).
#
# Architecture:
#   - Root namespace holds the real/upstream bus (can0 in listen-only mode, or vcan_bus in test).
#   - A single cangw rule forwards frames strictly upstream -> vcan_ro (NO reverse rule exists).
#   - vcan_ro is moved into a dedicated network namespace `vgpt_rx` where vehiclegpt-ingest-rx runs.
#   - Because `vgpt_rx` sees ONLY `vcan_ro` and no cangw rule forwards vcan_ro -> upstream, even a
#     compromised capture process calling os.write() / writev() on its CAN socket cannot inject a
#     single frame onto the vehicle bus.
#
# Requires root (sudo) and kernel modules `vcan` + `can-gw` + `can-utils` (`cangw`).
# Status: Audited script + acceptance self-test; requires interactive root privileges on target host.
set -euo pipefail

UPSTREAM="${1:-vcan_bus}"
RX_IFACE="${2:-vcan_ro}"
RX_NS="${3:-vgpt_rx}"

usage() {
  echo "Usage: sudo $0 [upstream_iface=vcan_bus] [rx_iface=vcan_ro] [rx_netns=vgpt_rx]"
  echo "       sudo $0 --test   # sets up vcan_bus -> vcan_ro (netns vgpt_rx), runs TX/RX proof, cleans up"
}

setup_oneway() {
  modprobe vcan
  modprobe can-gw
  if [[ "$UPSTREAM" == vcan* ]]; then
    ip link show "$UPSTREAM" >/dev/null 2>&1 || ip link add dev "$UPSTREAM" type vcan
    ip link set up "$UPSTREAM"
  else
    # Physical CAN controller: enforce hardware listen-only mode as defense-in-depth
    ip link set "$UPSTREAM" down || true
    ip link set "$UPSTREAM" type can bitrate 500000 listen-only on
    ip link set "$UPSTREAM" up
  fi

  ip netns list | grep -qw "$RX_NS" || ip netns add "$RX_NS"
  ip link show "$RX_IFACE" >/dev/null 2>&1 || ip link add dev "$RX_IFACE" type vcan
  ip link set up "$RX_IFACE"

  # Flush any previous rules for RX_IFACE, then add strictly ONE-WAY upstream -> RX_IFACE
  cangw -D -s "$UPSTREAM" -d "$RX_IFACE" 2>/dev/null || true
  cangw -A -s "$UPSTREAM" -d "$RX_IFACE" -e

  # Move RX_IFACE into the isolated namespace so the capture daemon cannot see UPSTREAM
  ip link set "$RX_IFACE" netns "$RX_NS"
  ip -n "$RX_NS" link set up "$RX_IFACE"
  echo "OK: one-way cangw $UPSTREAM -> $RX_IFACE (netns=$RX_NS) active"
}

run_self_test() {
  UPSTREAM="vcan_bus_test"
  RX_IFACE="vcan_ro_test"
  RX_NS="vgpt_rx_test"
  cleanup() {
    cangw -D -s "$UPSTREAM" -d "$RX_IFACE" 2>/dev/null || true
    ip netns del "$RX_NS" 2>/dev/null || true
    ip link del "$UPSTREAM" 2>/dev/null || true
  }
  trap cleanup EXIT
  setup_oneway

  python3 - "$UPSTREAM" "$RX_IFACE" "$RX_NS" <<'PY'
import os, socket, struct, subprocess, sys, time

up, rx, ns = sys.argv[1:4]
frame_fwd = struct.pack("=IB3x8s", 0x123, 8, b"\x01\x02\x03\x04\x05\x06\x07\x08")
frame_rev = struct.pack("=IB3x8s", 0x456, 8, b"\xde\xad\xbe\xef\x00\x00\x00\x00")

# 1. Verify upstream -> netns vcan_ro forwarding works
rx_proc = subprocess.Popen(
    ["ip", "netns", "exec", ns, "python3", "-c",
     f"import socket; s=socket.socket(socket.AF_CAN,socket.SOCK_RAW,1); s.settimeout(2.0); s.bind(({rx!r},)); print(s.recv(16).hex())"],
    stdout=subprocess.PIPE, text=True,
)
time.sleep(0.2)
s_up = socket.socket(socket.AF_CAN, socket.SOCK_RAW, 1)
s_up.bind((up,))
os.write(s_up.fileno(), frame_fwd)
out, _ = rx_proc.communicate(timeout=4)
assert out.strip() == frame_fwd.hex(), f"Forward failed: got {out!r}"
print("PASS: forward upstream -> vcan_ro (netns) received frame 0x123")

# 2. Verify os.write() from inside netns vcan_ro NEVER leaks back to upstream
s_up.settimeout(0.8)
subprocess.check_call([
    "ip", "netns", "exec", ns, "python3", "-c",
    f"import os,socket; s=socket.socket(socket.AF_CAN,socket.SOCK_RAW,1); s.bind(({rx!r},)); os.write(s.fileno(), bytes.fromhex({frame_rev.hex()!r}))"
])
try:
    leaked = s_up.recv(16)
    raise SystemExit(f"FAIL: reverse frame leaked to upstream: {leaked.hex()}")
except TimeoutError:
    print("PASS: os.write() on vcan_ro inside netns did NOT reach upstream bus (0 frames leaked)")
finally:
    s_up.close()
PY
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
elif [[ "${1:-}" == "--test" ]]; then
  run_self_test
else
  setup_oneway
fi
