"""Phase C4 (Security #9): TUF/Uptane-style signed release manifest with version floor.

Protects against:
  1. Payload tampering (SHA-256 mismatch)
  2. Forged / invalid signature (HMAC-SHA256 / key-bound signature check)
  3. Rollback attacks (version < installed version_floor rejected)
  4. Expired metadata (expires_utc < now_utc rejected)
"""
from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
from typing import Any


def _canonical_payload(manifest: dict[str, Any]) -> bytes:
    body = {k: v for k, v in manifest.items() if k != "signature"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sign_release_manifest(
    *,
    version: int,
    artifact_name: str,
    artifact_bytes: bytes,
    signing_key: bytes,
    expires_utc: str = "2027-12-31T23:59:59+00:00",
    key_id: str = "vgpt-release-key-v1",
) -> dict[str, Any]:
    """Create a signed release manifest for an artifact (GGUF, adapter, or bundle)."""
    manifest: dict[str, Any] = {
        "schema": "vehiclegpt.signed_release.v1",
        "version": int(version),
        "key_id": key_id,
        "artifact_name": artifact_name,
        "artifact_bytes": len(artifact_bytes),
        "artifact_sha256": hashlib.sha256(artifact_bytes).hexdigest(),
        "expires_utc": expires_utc,
    }
    sig = hmac.new(signing_key, _canonical_payload(manifest), hashlib.sha256).hexdigest()
    manifest["signature"] = sig
    return manifest


def verify_release_manifest(
    manifest: dict[str, Any],
    artifact_bytes: bytes,
    *,
    signing_key: bytes,
    version_floor: int,
    now_utc: dt.datetime | None = None,
) -> tuple[bool, str]:
    """Verify signature, expiry, version floor (rollback protection), and artifact SHA-256."""
    now = now_utc or dt.datetime.now(dt.timezone.utc)
    expected_sig = hmac.new(signing_key, _canonical_payload(manifest), hashlib.sha256).hexdigest()
    got_sig = str(manifest.get("signature") or "")
    if not hmac.compare_digest(expected_sig, got_sig):
        return False, "REJECT: invalid signature"

    try:
        exp = dt.datetime.fromisoformat(str(manifest["expires_utc"]))
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=dt.timezone.utc)
    except Exception:
        return False, "REJECT: invalid expires_utc"
    if now > exp:
        return False, f"REJECT: manifest expired ({manifest['expires_utc']})"

    ver = int(manifest.get("version") or 0)
    if ver < int(version_floor):
        return False, f"REJECT: rollback blocked (version {ver} < floor {version_floor})"

    actual_sha = hashlib.sha256(artifact_bytes).hexdigest()
    if actual_sha != manifest.get("artifact_sha256"):
        return False, f"REJECT: artifact sha256 mismatch (expected {manifest.get('artifact_sha256')}, got {actual_sha})"

    return True, f"ACCEPT: version {ver} verified (sha256={actual_sha[:12]})"
