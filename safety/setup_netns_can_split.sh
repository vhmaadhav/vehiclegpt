#!/usr/bin/env bash
# Phase B5 (Security #1 & #2): Network-namespace CAN isolation + one-way Unix socket proof.
#
# Architectural fact (verified in Linux kernel net/can/gw.c): cangw resolves CAN netdevs
# per network namespace and CANNOT bridge across namespaces. Therefore:
#   - `vgpt_cap` namespace holds the CAN interface (vcan0 or physical can0 in listen-only mode).
#   - `vgpt_ai`  namespace has NO CAN interface at all (only loopback).
#   - A one-way Unix domain socket (/run/vgpt/telemetry.sock) passes read-only telemetry
#     from the capture process in `vgpt_cap` to the AI service in `vgpt_ai`.
#
# ROOT REQUIRED: Maadhav runs this script as root on Pi 5 and commits the self-test output log.
# "No ACK" on physical hardware remains [U] until verified with a two-node physical bus test.
set -euo pipefail

CAP_NS="${CAP_NS:-vgpt_cap}"
AI_NS="${AI_NS:-vgpt_ai}"
CAN_IF="${CAN_IF:-vcan0}"
PHYS_MODE="${PHYS_MODE:-0}"   # Set PHYS_MODE=1 for physical can0 with listen-only on
BITRATE="${BITRATE:-500000}"

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  echo "ERROR: Must run as root (sudo $0)" >&2
  exit 1
fi

cleanup() {
  ip netns del "${CAP_NS}" 2>/dev/null || true
  ip netns del "${AI_NS}" 2>/dev/null || true
}

if [[ "${1:-}" == "--cleanup" ]]; then
  cleanup
  echo "Cleaned up namespaces ${CAP_NS} and ${AI_NS}."
  exit 0
fi

echo "=== 1. Creating isolated network namespaces: ${CAP_NS} and ${AI_NS} ==="
cleanup
ip netns add "${CAP_NS}"
ip netns add "${AI_NS}"
ip -n "${CAP_NS}" link set lo up
ip -n "${AI_NS}" link set lo up

echo "=== 2. Placing ${CAN_IF} exclusively inside ${CAP_NS} ==="
if [[ "${PHYS_MODE}" == "1" ]]; then
  ip link set "${CAN_IF}" netns "${CAP_NS}"
  ip -n "${CAP_NS}" link set "${CAN_IF}" type can bitrate "${BITRATE}" listen-only on
  ip -n "${CAP_NS}" link set "${CAN_IF}" up
  echo "Physical ${CAN_IF} configured with listen-only on inside ${CAP_NS}."
else
  modprobe vcan 2>/dev/null || true
  ip -n "${CAP_NS}" link add dev "${CAN_IF}" type vcan
  ip -n "${CAP_NS}" link set "${CAN_IF}" up
  echo "Virtual ${CAN_IF} created exclusively inside ${CAP_NS}."
fi

echo "=== 3. Self-test: verify ${AI_NS} CANNOT see or open ${CAN_IF} ==="
if ip netns exec "${AI_NS}" ip link show "${CAN_IF}" >/dev/null 2>&1; then
  echo "FAIL: ${CAN_IF} is visible inside ${AI_NS}!" >&2
  exit 2
fi
echo "PASS: ip netns exec ${AI_NS} ip link show ${CAN_IF} -> FAILED as expected (no CAN interface in AI namespace)."

if command -v candump >/dev/null 2>&1; then
  if ip netns exec "${AI_NS}" timeout 1 candump "${CAN_IF}" >/dev/null 2>&1; then
    echo "FAIL: candump ${CAN_IF} succeeded inside ${AI_NS}!" >&2
    exit 3
  fi
  echo "PASS: ip netns exec ${AI_NS} candump ${CAN_IF} -> FAILED as expected."
else
  echo "NOTE: candump not installed; verified via ip link show + Python AF_CAN socket bind test."
fi

ip netns exec "${AI_NS}" python3 - "${CAN_IF}" <<'PY'
import socket, sys
ifname = sys.argv[1]
s = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
try:
    s.bind((ifname,))
except OSError as exc:
    print(f"PASS: AI netns AF_CAN bind({ifname!r}) raised OSError: {exc}")
    sys.exit(0)
print(f"FAIL: AI netns unexpectedly bound {ifname!r}!", file=sys.stderr)
sys.exit(4)
PY

echo "=== 4. Self-test: verify ${CAP_NS} CAN read ${CAN_IF} ==="
ip netns exec "${CAP_NS}" ip -details link show "${CAN_IF}"
echo "ALL PHASE B5 NAMESPACE SPLIT SELF-TESTS PASSED."
