#!/usr/bin/env bash
# Phase C4 (Security #8): File-backed LUKS2 encrypted telemetry volume setup & self-test.
#
# ROOT REQUIRED: Maadhav runs this script as root on Pi 5 and commits the self-test output log.
# NOTE: Never enables Pi 5 OTP secure boot fuses. Uses a file-backed LUKS2 container + keyfile
# (on production hardware, keyfile is derived from OTP-provisioned secret; note Pi 5 OTP is
# software-protected, NOT a hardware-bound HSM against a physical attacker).
set -euo pipefail

IMG_PATH="${IMG_PATH:-/tmp/vgpt_luks2_test.img}"
KEY_PATH="${KEY_PATH:-/tmp/vgpt_luks2_test.key}"
MAPPER_NAME="${MAPPER_NAME:-vgpt_telemetry_enc}"
MNT_DIR="${MNT_DIR:-/tmp/vgpt_luks2_mnt}"
SIZE_MB="${SIZE_MB:-64}"

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  echo "ERROR: Must run as root (sudo $0)" >&2
  exit 1
fi

cleanup() {
  umount "${MNT_DIR}" 2>/dev/null || true
  cryptsetup close "${MAPPER_NAME}" 2>/dev/null || true
  rm -rf "${MNT_DIR}" "${IMG_PATH}" "${KEY_PATH}"
}
trap cleanup EXIT

echo "=== 1. Creating ${SIZE_MB} MiB LUKS2 container (AES-XTS-256) ==="
dd if=/dev/zero of="${IMG_PATH}" bs=1M count="${SIZE_MB}" status=none
head -c 32 /dev/urandom > "${KEY_PATH}"
chmod 600 "${KEY_PATH}"
cryptsetup luksFormat --type luks2 --cipher aes-xts-plain64 --key-size 512 --batch-mode "${IMG_PATH}" "${KEY_PATH}"
cryptsetup open --key-file "${KEY_PATH}" "${IMG_PATH}" "${MAPPER_NAME}"
mkfs.ext4 -q "/dev/mapper/${MAPPER_NAME}"
mkdir -p "${MNT_DIR}"
mount "/dev/mapper/${MAPPER_NAME}" "${MNT_DIR}"

echo "=== 2. Marker grep proof (plaintext marker MUST NOT appear in raw image) ==="
MARKER="VGPT_SECRET_TELEMETRY_MARKER_2026"
echo "${MARKER}" > "${MNT_DIR}/telemetry_test.txt"
sync
if grep -a -q "${MARKER}" "${IMG_PATH}"; then
  echo "FAIL: Plaintext marker found in encrypted LUKS2 backing image!" >&2
  exit 2
fi
echo "PASS: Plaintext marker absent from raw LUKS2 backing image."

echo "=== 3. cryptsetup benchmark (AES-XTS-256) & 4 KB random write check ==="
cryptsetup benchmark --cipher aes-xts --key-size 512 || true
dd if=/dev/urandom of="${MNT_DIR}/io4k.bin" bs=4K count=1024 oflag=dsync 2>&1 | tail -n 2
echo "ALL PHASE C4 LUKS2 SELF-TESTS PASSED."
