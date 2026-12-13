"""Core immutable data types, epistemic levels, and verdict schemas for CANsec.

Pure Python stdlib (zero external dependencies).

Strict epistemic separation:
  Passive monitoring of legacy unsigned CAN frames can raise STATISTICAL_SUSPICION
  or PROTOCOL_VIOLATION, or honestly admit FRESHNESS_UNVERIFIABLE — it MUST NEVER
  claim CRYPTOGRAPHIC_FRESHNESS_VERIFIED or silently upgrade an unverified
  suspicion into a confirmed cryptographic failure.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

CANSEC_VERSION = "cansec-v1.4"
GENESIS_CHAIN_HASH = "0" * 64

# Rolling-counter discovery outcomes (M7 WP1.5 RC-1)
COUNTER_STATUS_VERIFIED = "VERIFIED_COUNTER"
COUNTER_STATUS_AMBIGUOUS = "AMBIGUOUS_COUNTER"
COUNTER_STATUS_NONE = "NO_COUNTER"

# Explicit attack lifecycle states (M7 WP1.5 RC-4)
ATTACK_STATE_NORMAL = "NORMAL"
ATTACK_STATE_ONGOING = "ONGOING_ATTACK"
ATTACK_STATE_RESIDUAL = "RESIDUAL_EVIDENCE"
ATTACK_STATE_RECOVERY = "ATTACK_RECOVERY"


def bus_scoped_key(bus: str, can_id: int) -> tuple[str, int]:
    """Always scope CAN arbitration IDs by physical bus interface `(bus, can_id)`."""
    return (str(bus or BUS_UNKNOWN), int(can_id))

# Synchronized vehicle CAN buses (AutoHack VehicleSec '26 3-bus taxonomy)
BUS_C_CAN = "C-CAN"  # Chassis / Control CAN (safety-critical, periodic)
BUS_P_CAN = "P-CAN"  # Powertrain CAN (engine/traction/inverter, periodic + DoS-sensitive)
BUS_B_CAN = "B-CAN"  # Body CAN (aperiodic/event-driven comfort + UDS diagnostic gateway)
BUS_UNKNOWN = "UNKNOWN"
ALL_BUSES = (BUS_C_CAN, BUS_P_CAN, BUS_B_CAN)

# Freshness verification statuses (WP7)
FRESHNESS_CRYPTO_VERIFIED = "CRYPTOGRAPHIC_FRESHNESS_VERIFIED"
FRESHNESS_FAILED = "FRESHNESS_FAILED"
FRESHNESS_STATISTICAL_REPLAY_SUSPECTED = "STATISTICAL_REPLAY_SUSPECTED"
FRESHNESS_UNVERIFIABLE = "FRESHNESS_UNVERIFIABLE"

# Epistemic certainty taxonomy (never conflate passive inference with crypto proof)
EPISTEMIC_UNVERIFIABLE = "UNVERIFIABLE_LEGACY_CAN"
EPISTEMIC_STATISTICAL_SUSPICION = "STATISTICAL_SUSPICION"
EPISTEMIC_PROTOCOL_VIOLATION = "PROTOCOL_VIOLATION"
EPISTEMIC_CRYPTO_VERIFIED = "CRYPTOGRAPHIC_VERIFIED"
EPISTEMIC_CRYPTO_FAILED = "CRYPTOGRAPHIC_FAILED"

# Dominant security verdicts across monitors + freshness verifier
VERDICT_BENIGN = "BENIGN"
VERDICT_SUSPECTED_DOS = "SUSPECTED_DOS"
VERDICT_SUSPECTED_FUZZING = "SUSPECTED_FUZZING"
VERDICT_SUSPECTED_SPOOFING = "SUSPECTED_SPOOFING"
VERDICT_SUSPECTED_REPLAY = "SUSPECTED_REPLAY"
VERDICT_SUSPECTED_UDS_SPOOFING = "SUSPECTED_UDS_SPOOFING"
VERDICT_SUSPECTED_SUSPENSION = "SUSPECTED_SUSPENSION"
VERDICT_SUSPECTED_MASQUERADE = "SUSPECTED_MASQUERADE"
VERDICT_CRYPTO_FRESHNESS_FAILED = "CRYPTO_FRESHNESS_FAILED"


def canonical_sha256(payload: Any) -> str:
    """Deterministic SHA-256 hex digest over canonical JSON representation."""
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class CANFrame:
    """Single normalized CAN frame across C-CAN, P-CAN, or B-CAN."""

    timestamp: float
    bus: str
    can_id: int
    dlc: int
    data: bytes
    label: str | None = None
    mac_hex: str | None = None
    freshness_counter: int | None = None

    @property
    def can_id_hex(self) -> str:
        return f"0x{self.can_id:03X}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": round(float(self.timestamp), 6),
            "bus": self.bus,
            "can_id": self.can_id_hex,
            "dlc": self.dlc,
            "data_hex": self.data.hex().upper(),
            "has_mac": self.mac_hex is not None,
            "freshness_counter": self.freshness_counter,
        }


@dataclass(frozen=True)
class BusMonitorFinding:
    """Deterministic finding emitted by a single bus monitor (C-CAN, P-CAN, or B-CAN)."""

    bus: str
    detector: str
    verdict: str
    score: float
    cues: tuple[str, ...]
    can_ids: tuple[str, ...]
    timestamp_start: float
    timestamp_end: float
    frame_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "bus": self.bus,
            "detector": self.detector,
            "verdict": self.verdict,
            "score": round(float(self.score), 4),
            "cues": list(self.cues),
            "can_ids": list(self.can_ids),
            "timestamp_start": round(float(self.timestamp_start), 6),
            "timestamp_end": round(float(self.timestamp_end), 6),
            "frame_count": int(self.frame_count),
        }


@dataclass(frozen=True)
class FreshnessAssessment:
    """Explicit freshness audit result separating crypto verification from statistical cues."""

    status: str
    epistemic_level: str
    score: float
    cues: tuple[str, ...]
    crypto_checked: bool
    replay_cues_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "epistemic_level": self.epistemic_level,
            "score": round(float(self.score), 4),
            "cues": list(self.cues),
            "crypto_checked": bool(self.crypto_checked),
            "replay_cues_count": int(self.replay_cues_count),
        }


@dataclass(frozen=True)
class SecurityEvent:
    """Fused multi-bus CAN integrity + freshness verdict consumed by EAVR / CEL."""

    version: str
    verdict: str
    freshness_status: str
    epistemic_level: str
    blocks_telemetry_trust: bool
    trust_cap: float
    confidence: float
    affected_buses: tuple[str, ...]
    affected_can_ids: tuple[str, ...]
    findings: tuple[BusMonitorFinding, ...]
    freshness: FreshnessAssessment
    evidence_summary: tuple[str, ...]
    chain_index: int = 0
    prev_event_sha256: str = GENESIS_CHAIN_HASH
    provenance_sha256: str = ""
    attack_state: str = ATTACK_STATE_NORMAL

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "verdict": self.verdict,
            "freshness_status": self.freshness_status,
            "epistemic_level": self.epistemic_level,
            "blocks_telemetry_trust": bool(self.blocks_telemetry_trust),
            "trust_cap": round(float(self.trust_cap), 4),
            "confidence": round(float(self.confidence), 4),
            "affected_buses": list(self.affected_buses),
            "affected_can_ids": list(self.affected_can_ids),
            "findings": [f.to_dict() for f in self.findings],
            "freshness": self.freshness.to_dict(),
            "evidence_summary": list(self.evidence_summary),
            "attack_state": self.attack_state,
            "chain_index": int(self.chain_index),
            "prev_event_sha256": self.prev_event_sha256,
            "provenance_sha256": self.provenance_sha256,
        }
