"""VIN pseudonymisation. vehicle_id = "VEH-" + first 16 hex of HMAC-SHA256(device key, VIN).

The raw VIN is never stored. HMAC with a device-held key means the pseudonym cannot be reversed
by hashing the VIN alphabet (the VIN space is small enough that an unkeyed hash would be), and
the same VIN maps to a different id on a different device.
"""
from __future__ import annotations

import hashlib
import hmac
import re

# ISO 3779 VIN: 17 characters, no I, O or Q.
VIN_CHARS = r"[A-HJ-NPR-Z0-9]"
VIN_RE = re.compile(rf"(?<![A-Za-z0-9]){VIN_CHARS}{{17}}(?![A-Za-z0-9])", re.IGNORECASE)
PSEUDONYM_PREFIX = "VEH-"


def is_vin(value: str) -> bool:
    return re.fullmatch(VIN_CHARS + "{17}", value.strip().upper()) is not None


def pseudonymise_vin(vin: str, device_key: bytes) -> str:
    v = vin.strip().upper()
    if not is_vin(v):
        raise ValueError("not a 17-character VIN")
    digest = hmac.new(device_key, v.encode("ascii"), hashlib.sha256).hexdigest()
    return PSEUDONYM_PREFIX + digest[:16].upper()


def scrub_text(text: str, device_key: bytes) -> str:
    """Replace every VIN-shaped token in text by its pseudonym."""
    return VIN_RE.sub(lambda m: pseudonymise_vin(m.group(0), device_key), text)
