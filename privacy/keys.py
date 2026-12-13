"""Device key: 32 random bytes in a file readable only by its owner (mode 0600).

Path: the `path` argument, else $VEHICLEGPT_DEVICE_KEY, else ~/.vehiclegpt/device.key.
This is a software key on the Pi's filesystem. A production unit would keep the key in a TPM,
an HSM or a TEE so that it cannot be read off the disk; nothing in this code does that.
"""
from __future__ import annotations

import os
import secrets
import stat

DEFAULT_KEY_PATH = os.path.join(os.path.expanduser("~"), ".vehiclegpt", "device.key")
KEY_BYTES = 32


def key_path(path: str | None = None) -> str:
    return path or os.environ.get("VEHICLEGPT_DEVICE_KEY") or DEFAULT_KEY_PATH


def load_or_create(path: str | None = None) -> bytes:
    """Return the device key, creating it (0600, O_EXCL) on first use. Refuses a loose-mode file."""
    p = key_path(path)
    if os.path.exists(p):
        mode = stat.S_IMODE(os.stat(p).st_mode)
        if mode & 0o077:
            raise PermissionError(f"device key {p} has mode {mode:o}; it must be 0600")
        with open(p, "rb") as fh:
            key = fh.read()
        if len(key) != KEY_BYTES:
            raise ValueError(f"device key {p} must hold {KEY_BYTES} bytes")
        return key
    os.makedirs(os.path.dirname(p) or ".", mode=0o700, exist_ok=True)
    key = secrets.token_bytes(KEY_BYTES)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(key)
    return key


def subkey(device_key: bytes, purpose: str) -> bytes:
    """Purpose-separated 32-byte subkey (HMAC-based derivation, one step)."""
    import hmac
    import hashlib

    return hmac.new(device_key, b"vehiclegpt-subkey-v1|" + purpose.encode("utf-8"), hashlib.sha256).digest()
