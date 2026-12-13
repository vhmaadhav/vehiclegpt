"""AES-256-GCM for files that leave the store (exports) and for archived segments.

Format: MAGIC (8 bytes) | nonce (12 bytes) | ciphertext+tag. The purpose string is bound as
associated data, so a file encrypted for "export" cannot be decrypted as "archive".
Key: subkey(device key, purpose). Requires the `cryptography` package.

Scope: this protects the files it writes. Hot SQLite is NOT covered by this module; on the
target it is protected by the filesystem (LUKS/dm-crypt), or by SQLCipher when enabled (db.py).
"""
from __future__ import annotations

import os

from . import keys

MAGIC = b"VGPTENC1"
NONCE_BYTES = 12


def _aesgcm(device_key: bytes, purpose: str):
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError as exc:
        raise RuntimeError("the cryptography package is required for file encryption") from exc
    return AESGCM(keys.subkey(device_key, purpose)), purpose.encode("utf-8")


def encrypt_bytes(data: bytes, device_key: bytes, purpose: str) -> bytes:
    aead, aad = _aesgcm(device_key, purpose)
    nonce = os.urandom(NONCE_BYTES)
    return MAGIC + nonce + aead.encrypt(nonce, data, MAGIC + aad)


def decrypt_bytes(blob: bytes, device_key: bytes, purpose: str) -> bytes:
    if not blob.startswith(MAGIC):
        raise ValueError("not a VehicleGPT encrypted file")
    aead, aad = _aesgcm(device_key, purpose)
    nonce = blob[len(MAGIC):len(MAGIC) + NONCE_BYTES]
    return aead.decrypt(nonce, blob[len(MAGIC) + NONCE_BYTES:], MAGIC + aad)


def encrypt_file(src: str, dst: str, device_key: bytes, purpose: str = "export") -> None:
    with open(src, "rb") as fh:
        blob = encrypt_bytes(fh.read(), device_key, purpose)
    tmp = dst + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(blob)
    os.replace(tmp, dst)


def decrypt_file(src: str, dst: str, device_key: bytes, purpose: str = "export") -> None:
    with open(src, "rb") as fh:
        data = decrypt_bytes(fh.read(), device_key, purpose)
    fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
