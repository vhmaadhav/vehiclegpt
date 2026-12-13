"""Tamper-evident SHA-256 hash-chained audit log (Phase A6 / Security #7).

Every record links to `prev_hash` (genesis = 64 zeros) and computes:
    entry_hash = sha256(f"{seq}|{ts_utc}|{event_type}|{actor}|{canonical_payload}|{prev_hash}")
Editing, deleting, inserting, or reordering ANY single record breaks the chain and is detected
by `verify_chain()`.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

GENESIS_HASH = "0" * 64


def _compute_entry_hash(
    seq: int,
    ts_utc: str,
    event_type: str,
    actor: str,
    payload: dict[str, Any],
    prev_hash: str,
) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    material = f"{seq}|{ts_utc}|{event_type}|{actor}|{canonical}|{prev_hash}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()


class HashChainedAuditLog:
    """Append-only JSONL hash-chained audit log."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seq = 0
        self._last_hash = GENESIS_HASH
        if self.path.is_file() and self.path.stat().st_size > 0:
            last_line = ""
            with self.path.open("r", encoding="utf-8") as fh:
                for ln in fh:
                    if ln.strip():
                        last_line = ln
            if last_line:
                rec = json.loads(last_line)
                self._seq = int(rec["seq"])
                self._last_hash = str(rec["entry_hash"])

    def append(
        self,
        event_type: str,
        actor: str,
        payload: dict[str, Any],
        *,
        ts_utc: str | None = None,
    ) -> dict[str, Any]:
        self._seq += 1
        ts = ts_utc or dt.datetime.now(dt.timezone.utc).isoformat()
        prev = self._last_hash
        ehash = _compute_entry_hash(self._seq, ts, event_type, actor, payload, prev)
        rec = {
            "seq": self._seq,
            "ts_utc": ts,
            "event_type": event_type,
            "actor": actor,
            "payload": payload,
            "prev_hash": prev,
            "entry_hash": ehash,
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")
        self._last_hash = ehash
        return rec


def verify_chain(path: str | Path) -> tuple[bool, int | None, str]:
    """Verify the entire audit log chain. Returns `(ok, first_bad_seq, message)`."""
    p = Path(path)
    if not p.is_file():
        return False, None, "audit log file not found"

    expected_seq = 1
    expected_prev = GENESIS_HASH
    count = 0
    with p.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError as exc:
                return False, expected_seq, f"corrupt JSON at line {line_no}: {exc}"
            seq = rec.get("seq")
            if seq != expected_seq:
                return False, expected_seq, f"sequence gap/reorder at line {line_no}: expected {expected_seq}, got {seq}"
            if rec.get("prev_hash") != expected_prev:
                return False, seq, f"prev_hash mismatch at seq {seq}"
            recomputed = _compute_entry_hash(
                int(seq),
                str(rec.get("ts_utc") or ""),
                str(rec.get("event_type") or ""),
                str(rec.get("actor") or ""),
                dict(rec.get("payload") or {}),
                str(rec.get("prev_hash") or ""),
            )
            if rec.get("entry_hash") != recomputed:
                return False, seq, f"entry_hash tamper detected at seq {seq}"
            expected_prev = recomputed
            expected_seq += 1
            count += 1
    return True, None, f"OK ({count} records verified)"
