"""Atomic on-disk baseline persistence with SHA-256 verification and rollback (WP8).

Guarantees:
  - Writes to a sibling temporary file -> flush() -> os.fsync() -> os.replace().
  - Stores whole-payload SHA-256 integrity checksum verified on reload.
  - A corrupted or failed save never overwrites or destroys an existing valid calibration file.
  - Baseline revisions survive process restarts cleanly on Raspberry Pi 5.

Pure Python stdlib (zero external dependencies).
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .hierarchical import HierarchicalBaselineManager


class BaselinePersistenceError(RuntimeError):
    """Raised when persisted baseline JSON or SHA-256 checksum fails verification."""


class PersistentBaselineStore:
    """Atomic, checksummed JSON persistence wrapper around HierarchicalBaselineManager."""

    FORMAT_VERSION = "eavr-adapt-store-v1"

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def save(self, manager: HierarchicalBaselineManager) -> str:
        """Atomically persist all vehicle profiles & history to disk. Returns SHA-256 checksum."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        state = manager.export_state()
        raw_state = json.dumps(state, sort_keys=True, ensure_ascii=False).encode("utf-8")
        checksum = hashlib.sha256(raw_state).hexdigest()
        envelope = {
            "format_version": self.FORMAT_VERSION,
            "sha256": checksum,
            "state": state,
        }
        data = (json.dumps(envelope, indent=2, ensure_ascii=False) + "\n").encode("utf-8")

        fd, tmp_name = tempfile.mkstemp(prefix=".tmp_baseline_", suffix=".json", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return checksum

    def load_into(self, manager: HierarchicalBaselineManager) -> str:
        """Verify SHA-256 checksum and load persisted vehicle profiles into `manager`."""
        if not self.path.exists():
            raise FileNotFoundError(f"Persisted baseline file not found: {self.path}")
        try:
            envelope = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise BaselinePersistenceError(f"Failed to parse baseline file {self.path}: {exc}") from exc

        if envelope.get("format_version") != self.FORMAT_VERSION:
            raise BaselinePersistenceError(f"Unsupported format version: {envelope.get('format_version')!r}")
        state = envelope.get("state")
        expected_sha = envelope.get("sha256")
        actual_sha = hashlib.sha256(
            json.dumps(state, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        if actual_sha != expected_sha:
            raise BaselinePersistenceError(
                f"Checksum mismatch on {self.path}: expected {expected_sha}, got {actual_sha}"
            )
        manager.load_state(state)
        return actual_sha

    def inspect(self) -> dict[str, Any]:
        envelope = json.loads(self.path.read_text(encoding="utf-8"))
        state = envelope.get("state", {})
        profiles = state.get("profiles", {})
        return {
            "format_version": envelope.get("format_version"),
            "sha256": envelope.get("sha256"),
            "vehicles": {
                vid: {
                    "revision": p.get("revision"),
                    "calibration_state": p.get("calibration_state"),
                    "poison_attempts": p.get("poison_attempts", 0),
                }
                for vid, p in sorted(profiles.items())
            },
        }
