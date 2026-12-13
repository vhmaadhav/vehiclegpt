"""Multi-bus cyber-physical CAN evidence fusion (WP2–WP7).

Combines C-CAN, P-CAN, and B-CAN monitors with FreshnessVerifier into a single
`SecurityEvent` consumable by Dual-Axis Q-SIG, CEL, and EAVR.

Event hash chain: each event carries an UNKEYED SHA-256 link to the previous event.
This detects accidental corruption and truncation/reordering mistakes only. It is NOT
tamper-evidence against an adversary who can recompute hashes: anyone can rewrite the
whole chain. Use the external `SecurityCheckpointAnchor` (or a keyed MAC / signature
held outside the attacker's reach) for tamper resistance.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

from .bus_monitors import BCANMonitor, BusProfile, CCANMonitor, PCANMonitor
from .freshness import FreshnessVerifier
from .residual import ResidualMasqueradeMonitor
from .types import (
    ATTACK_STATE_NORMAL,
    ATTACK_STATE_ONGOING,
    ATTACK_STATE_RECOVERY,
    ATTACK_STATE_RESIDUAL,
    BUS_B_CAN,
    BUS_C_CAN,
    BUS_P_CAN,
    CANSEC_VERSION,
    EPISTEMIC_CRYPTO_FAILED,
    EPISTEMIC_CRYPTO_VERIFIED,
    EPISTEMIC_PROTOCOL_VIOLATION,
    EPISTEMIC_STATISTICAL_SUSPICION,
    FRESHNESS_FAILED,
    FRESHNESS_STATISTICAL_REPLAY_SUSPECTED,
    GENESIS_CHAIN_HASH,
    VERDICT_BENIGN,
    VERDICT_CRYPTO_FRESHNESS_FAILED,
    VERDICT_SUSPECTED_DOS,
    VERDICT_SUSPECTED_FUZZING,
    VERDICT_SUSPECTED_MASQUERADE,
    VERDICT_SUSPECTED_REPLAY,
    VERDICT_SUSPECTED_SPOOFING,
    VERDICT_SUSPECTED_SUSPENSION,
    VERDICT_SUSPECTED_UDS_SPOOFING,
    BusMonitorFinding,
    CANFrame,
    SecurityEvent,
    canonical_sha256,
)
from .watchdog import PeriodicAbsenceWatchdog

_VERDICT_PRIORITY = {
    VERDICT_CRYPTO_FRESHNESS_FAILED: 9,
    VERDICT_SUSPECTED_DOS: 8,
    VERDICT_SUSPECTED_UDS_SPOOFING: 7,
    VERDICT_SUSPECTED_FUZZING: 6,
    VERDICT_SUSPECTED_REPLAY: 5,
    VERDICT_SUSPECTED_SPOOFING: 4,
    VERDICT_SUSPECTED_MASQUERADE: 3,
    VERDICT_SUSPECTED_SUSPENSION: 2,
    VERDICT_BENIGN: 0,
}


class MultiBusCANMonitor:
    """Orchestrates C-CAN, P-CAN, B-CAN monitors, PeriodicAbsenceWatchdog, and FreshnessVerifier."""

    def __init__(
        self,
        profiles: dict[str, BusProfile] | None = None,
        *,
        secret_key: bytes | None = None,
        initial_prev_hash: str = GENESIS_CHAIN_HASH,
        initial_chain_index: int = 0,
        enable_watchdog: bool = True,
        enable_residual: bool = True,
    ) -> None:
        self.profiles = profiles or {}
        self.c_monitor = CCANMonitor(self.profiles.get(BUS_C_CAN))
        self.p_monitor = PCANMonitor(self.profiles.get(BUS_P_CAN))
        self.b_monitor = BCANMonitor(self.profiles.get(BUS_B_CAN))
        self.watchdog = PeriodicAbsenceWatchdog(self.profiles) if enable_watchdog else None
        res_profiles = {
            bus: prof.residual_profile
            for bus, prof in self.profiles.items()
            if prof is not None and prof.residual_profile is not None
        }
        self.residual_monitor = (
            ResidualMasqueradeMonitor(res_profiles) if (enable_residual and res_profiles) else None
        )
        self.freshness_verifier = FreshnessVerifier(self.profiles, secret_key=secret_key)
        self._other_bus_monitors: dict[str, PCANMonitor] = {}
        self._prev_event_sha256 = str(initial_prev_hash)
        self._chain_index = int(initial_chain_index)
        # M7 WP1.5 RC-4: Explicit attack lifecycle & recovery state tracker
        self._last_attack_ts: float | None = None
        self._last_eval_ts: float | None = None
        self._clean_streak: int = 0

    @property
    def chain_head_sha256(self) -> str:
        return self._prev_event_sha256

    def evaluate_window(self, frames: Iterable[CANFrame]) -> SecurityEvent:
        frame_list = list(frames)
        by_bus: dict[str, list[CANFrame]] = {}
        for fr in frame_list:
            by_bus.setdefault(fr.bus, []).append(fr)

        findings: list[BusMonitorFinding] = []
        if BUS_C_CAN in by_bus:
            findings.append(self.c_monitor.evaluate(by_bus[BUS_C_CAN]))
        if BUS_P_CAN in by_bus:
            findings.append(self.p_monitor.evaluate(by_bus[BUS_P_CAN]))
        if BUS_B_CAN in by_bus:
            findings.append(self.b_monitor.evaluate(by_bus[BUS_B_CAN]))
        # Handle single-bus / UNKNOWN fallback frames through persistent PCANMonitor (preserves UDS state)
        for other_bus, bframes in by_bus.items():
            if other_bus not in (BUS_C_CAN, BUS_P_CAN, BUS_B_CAN):
                mon = self._other_bus_monitors.get(other_bus)
                if mon is None:
                    mon = PCANMonitor(self.profiles.get(other_bus))
                    self._other_bus_monitors[other_bus] = mon
                f = mon.evaluate(bframes)
                findings.append(
                    BusMonitorFinding(
                        bus=other_bus,
                        detector=f.detector,
                        verdict=f.verdict,
                        score=f.score,
                        cues=f.cues,
                        can_ids=f.can_ids,
                        timestamp_start=f.timestamp_start,
                        timestamp_end=f.timestamp_end,
                        frame_count=f.frame_count,
                    )
                )

        if self.watchdog is not None:
            for bus_name, bframes in by_bus.items():
                wd_f = self.watchdog.evaluate_bus(bus_name, bframes)
                if wd_f.verdict != VERDICT_BENIGN or wd_f.cues:
                    findings.append(wd_f)

        if self.residual_monitor is not None:
            for bus_name, bframes in by_bus.items():
                res_f = self.residual_monitor.evaluate_bus(bus_name, bframes)
                if res_f.verdict != VERDICT_BENIGN or res_f.cues:
                    findings.append(res_f)

        freshness = self.freshness_verifier.evaluate(frame_list)

        # Determine fused verdict while respecting cryptographic vs statistical boundaries
        dominant_verdict = VERDICT_BENIGN
        best_score = 0.0
        affected_buses: list[str] = []
        affected_ids: list[str] = []
        summary: list[str] = []

        if freshness.status == FRESHNESS_FAILED:
            dominant_verdict = VERDICT_CRYPTO_FRESHNESS_FAILED
            best_score = 1.0
            summary.extend(freshness.cues)
            affected_buses = sorted(by_bus.keys())
        else:
            non_benign = [f for f in findings if f.verdict != VERDICT_BENIGN]
            for f in non_benign:
                if f.bus not in affected_buses:
                    affected_buses.append(f.bus)
                for cid in f.can_ids:
                    if cid not in affected_ids:
                        affected_ids.append(cid)
                summary.extend(f.cues)

            # Distinguish Replay vs Forged-Payload Spoofing cleanly:
            # Verbatim sequence replay or timestamp regression -> SUSPECTED_REPLAY.
            # Beat collision / counter jump WITH large forged Hamming payload spikes (and no verbatim seq replay) -> SUSPECTED_SPOOFING.
            if freshness.status == FRESHNESS_STATISTICAL_REPLAY_SUSPECTED:
                summary.extend(freshness.cues)
                has_higher_structural = any(
                    f.verdict in (VERDICT_SUSPECTED_DOS, VERDICT_SUSPECTED_FUZZING, VERDICT_SUSPECTED_UDS_SPOOFING)
                    for f in non_benign
                )
                has_verbatim_or_ts_replay = any(
                    "verbatim" in c or "timestamp regression" in c or "cross-bus capture start skew" in c
                    for c in freshness.cues
                )
                has_payload_forgery = any(
                    f.verdict == VERDICT_SUSPECTED_SPOOFING and any("Hamming spike" in c for c in f.cues)
                    for f in non_benign
                )
                if has_higher_structural:
                    top_f = max(non_benign, key=lambda x: (_VERDICT_PRIORITY.get(x.verdict, 0), x.score))
                    dominant_verdict = top_f.verdict
                    best_score = max(top_f.score, freshness.score)
                elif has_payload_forgery and not has_verbatim_or_ts_replay:
                    top_f = max(non_benign, key=lambda x: (_VERDICT_PRIORITY.get(x.verdict, 0), x.score))
                    dominant_verdict = top_f.verdict
                    best_score = max(top_f.score, freshness.score)
                else:
                    dominant_verdict = VERDICT_SUSPECTED_REPLAY
                    best_score = max([freshness.score] + [f.score for f in non_benign])
                if not affected_buses:
                    affected_buses = sorted(by_bus.keys())
            elif non_benign:
                top_f = max(non_benign, key=lambda x: (_VERDICT_PRIORITY.get(x.verdict, 0), x.score))
                dominant_verdict = top_f.verdict
                best_score = top_f.score
            else:
                for f in findings:
                    if f.cues:
                        summary.extend(f.cues)
                summary.extend(freshness.cues)

        # Epistemic level & trust cap calibration
        if freshness.epistemic_level == EPISTEMIC_CRYPTO_FAILED:
            epistemic = EPISTEMIC_CRYPTO_FAILED
            trust_cap = 0.15
            blocks = True
        elif dominant_verdict in (VERDICT_SUSPECTED_FUZZING, VERDICT_SUSPECTED_UDS_SPOOFING, VERDICT_SUSPECTED_DOS):
            epistemic = EPISTEMIC_PROTOCOL_VIOLATION
            trust_cap = 0.35
            blocks = True
        elif dominant_verdict in (VERDICT_SUSPECTED_REPLAY, VERDICT_SUSPECTED_SPOOFING):
            epistemic = EPISTEMIC_STATISTICAL_SUSPICION
            blocks = True
            trust_cap = 0.35 if (freshness.replay_cues_count >= 2 or best_score >= 0.75) else 0.55
        elif dominant_verdict == VERDICT_SUSPECTED_MASQUERADE:
            epistemic = EPISTEMIC_STATISTICAL_SUSPICION
            blocks = True
            trust_cap = 0.35 if best_score >= 0.80 else 0.45
        elif dominant_verdict == VERDICT_SUSPECTED_SUSPENSION:
            epistemic = EPISTEMIC_STATISTICAL_SUSPICION
            blocks = True
            trust_cap = 0.45
        elif freshness.epistemic_level == EPISTEMIC_CRYPTO_VERIFIED:
            epistemic = EPISTEMIC_CRYPTO_VERIFIED
            trust_cap = 1.0
            blocks = False
        else:
            epistemic = freshness.epistemic_level
            trust_cap = 1.0
            blocks = False

        # M7 WP1.5 RC-4: Explicit attack lifecycle & recovery state
        win_t0 = min((f.timestamp for f in frame_list), default=0.0)
        win_t1 = max((f.timestamp for f in frame_list), default=0.0)
        if self._last_eval_ts is not None and ((win_t0 - self._last_eval_ts) > 2.0 or win_t1 < self._last_eval_ts - 0.1):
            self._last_attack_ts = None
            self._clean_streak = 0
        self._last_eval_ts = win_t1

        has_structural_attack = dominant_verdict in (
            VERDICT_CRYPTO_FRESHNESS_FAILED,
            VERDICT_SUSPECTED_DOS,
            VERDICT_SUSPECTED_FUZZING,
            VERDICT_SUSPECTED_UDS_SPOOFING,
            VERDICT_SUSPECTED_SPOOFING,
            VERDICT_SUSPECTED_MASQUERADE,
        )
        if blocks:
            if (
                not has_structural_attack
                and self._last_attack_ts is not None
                and 0.0 <= (win_t0 - self._last_attack_ts) <= 0.50
                and self._clean_streak > 0
            ):
                attack_state = ATTACK_STATE_RESIDUAL
            else:
                attack_state = ATTACK_STATE_ONGOING
            self._last_attack_ts = win_t1
            self._clean_streak = 0
        elif (
            self._last_attack_ts is not None
            and 0.0 <= (win_t0 - self._last_attack_ts) <= 1.0
            and self._clean_streak < 2
        ):
            attack_state = ATTACK_STATE_RECOVERY
            self._clean_streak += 1
        else:
            attack_state = ATTACK_STATE_NORMAL
            self._clean_streak += 1

        chain_idx = self._chain_index
        prev_hash = self._prev_event_sha256
        core = {
            "version": CANSEC_VERSION,
            "verdict": dominant_verdict,
            "freshness_status": freshness.status,
            "epistemic_level": epistemic,
            "blocks_telemetry_trust": blocks,
            "trust_cap": round(trust_cap, 4),
            "confidence": round(best_score, 4),
            "affected_buses": affected_buses,
            "affected_can_ids": affected_ids[:12],
            "findings": [f.to_dict() for f in findings],
            "freshness": freshness.to_dict(),
            "evidence_summary": summary[:8],
            "attack_state": attack_state,
            "chain_index": chain_idx,
            "prev_event_sha256": prev_hash,
        }
        digest = canonical_sha256(core)
        self._prev_event_sha256 = digest
        self._chain_index += 1
        return SecurityEvent(
            version=CANSEC_VERSION,
            verdict=dominant_verdict,
            freshness_status=freshness.status,
            epistemic_level=epistemic,
            blocks_telemetry_trust=blocks,
            trust_cap=round(trust_cap, 4),
            confidence=round(best_score, 4),
            affected_buses=tuple(affected_buses),
            affected_can_ids=tuple(affected_ids[:12]),
            findings=tuple(findings),
            freshness=freshness,
            evidence_summary=tuple(summary[:8]),
            chain_index=chain_idx,
            prev_event_sha256=prev_hash,
            provenance_sha256=digest,
            attack_state=attack_state,
        )


def _event_dict_digest(d: dict) -> str:
    core = {k: v for k, v in d.items() if k != "provenance_sha256"}
    return canonical_sha256(core)


def verify_event_chain(events: Iterable[SecurityEvent | dict]) -> tuple[bool, str]:
    """Verify monotonic hash-chain linkage and per-event SHA-256 integrity.

    Corruption detection only: the chain is unkeyed, so an adversary who rewrites
    events can recompute every hash and still pass. Not tamper-proof.
    """
    expected_prev = GENESIS_CHAIN_HASH
    expected_idx = 0
    count = 0
    for item in events:
        d = item.to_dict() if hasattr(item, "to_dict") else dict(item)
        if int(d.get("chain_index", -1)) != expected_idx:
            return False, f"chain_index gap at position {expected_idx}: got {d.get('chain_index')}"
        if str(d.get("prev_event_sha256", "")) != expected_prev:
            return False, f"prev_event_sha256 mismatch at chain_index={expected_idx}"
        computed = _event_dict_digest(d)
        if str(d.get("provenance_sha256", "")) != computed:
            return False, f"provenance_sha256 tampered at chain_index={expected_idx}"
        expected_prev = computed
        expected_idx += 1
        count += 1
    return True, f"verified {count} hash-chained SecurityEvent(s)"


class SecurityCheckpointAnchor:
    """Append-only fsynced external JSONL checkpoint anchor for SecurityEvent hash chains."""

    def __init__(self, checkpoint_path: str | Path) -> None:
        self.path = Path(checkpoint_path)

    def append(self, event: SecurityEvent) -> str:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event.to_dict(), sort_keys=True, ensure_ascii=False) + "\n"
        fd = os.open(str(self.path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line.encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        return event.provenance_sha256

    def verify(self) -> tuple[bool, str]:
        if not self.path.exists():
            return False, f"checkpoint file missing: {self.path}"
        records = []
        with self.path.open("r", encoding="utf-8") as fh:
            for raw in fh:
                raw = raw.strip()
                if raw:
                    records.append(json.loads(raw))
        return verify_event_chain(records)
