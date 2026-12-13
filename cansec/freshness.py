"""Explicit Freshness & Replay Verification Layer (WP7).

Strict epistemic separation between:
  1. Cryptographic freshness verification (`CRYPTOGRAPHIC_FRESHNESS_VERIFIED` or
     `FRESHNESS_FAILED`) when signed ECU/gateway MAC + monotonic counter metadata exists.
  2. Passive statistical replay detection on legacy unsigned CAN (`STATISTICAL_REPLAY_SUSPECTED`
     with epistemic level `STATISTICAL_SUSPICION`, or honest `FRESHNESS_UNVERIFIABLE`
     when no anomaly cue is triggered).

Pure Python stdlib (zero external dependencies).
"""
from __future__ import annotations

import hashlib
import hmac
from typing import Iterable

from .bus_monitors import BusProfile
from .types import (
    EPISTEMIC_CRYPTO_FAILED,
    EPISTEMIC_CRYPTO_VERIFIED,
    EPISTEMIC_STATISTICAL_SUSPICION,
    EPISTEMIC_UNVERIFIABLE,
    FRESHNESS_CRYPTO_VERIFIED,
    FRESHNESS_FAILED,
    FRESHNESS_STATISTICAL_REPLAY_SUSPECTED,
    FRESHNESS_UNVERIFIABLE,
    CANFrame,
    FreshnessAssessment,
)


def sign_frame_mac(
    secret_key: bytes,
    bus: str,
    can_id: int,
    dlc: int,
    data: bytes,
    freshness_counter: int,
) -> str:
    """Compute truncated 64-bit (16-hex) SecOC-style HMAC-SHA256 freshness tag.

    The bus name is part of the MAC input (length-prefixed), so a frame signed for
    one bus (e.g. C-CAN) does not verify when replayed onto another (e.g. P-CAN).
    """
    bus_b = str(bus).encode("utf-8")
    msg = (
        len(bus_b).to_bytes(2, "big")
        + bus_b
        + can_id.to_bytes(4, "big")
        + bytes([dlc & 0xFF])
        + data
        + int(freshness_counter).to_bytes(8, "big", signed=False)
    )
    return hmac.new(secret_key, msg, hashlib.sha256).hexdigest()[:16]


class FreshnessVerifier:
    """Evaluates cryptographic MAC/counters when present, else multi-cue replay heuristics."""

    def __init__(
        self,
        profiles: dict[str, BusProfile] | None = None,
        *,
        secret_key: bytes | None = None,
        ngram_len: int = 5,
    ) -> None:
        self.profiles = profiles or {}
        self.secret_key = secret_key
        self.ngram_len = max(4, int(ngram_len))
        # Highest MAC-verified freshness counter accepted so far, per (bus, can_id).
        # Persists across evaluate() calls so a signed frame replayed in a later
        # window is rejected as a counter repeat/rollback.
        self._last_accepted_ctr: dict[tuple[str, int], int] = {}
        # (bus, can_id) keys ever MAC-verified; unsigned frames on these stay in fail-closed scope.
        self._signed_keys: set[tuple[str, int]] = set()

    def evaluate(self, frames: Iterable[CANFrame]) -> FreshnessAssessment:
        frame_list = list(frames)
        if not frame_list:
            return FreshnessAssessment(
                status=FRESHNESS_UNVERIFIABLE,
                epistemic_level=EPISTEMIC_UNVERIFIABLE,
                score=0.0,
                cues=("no CAN frames supplied for freshness audit",),
                crypto_checked=False,
                replay_cues_count=0,
            )

        # Path A: Cryptographic MAC + freshness counter verification when metadata is present
        signed_frames = [
            f for f in frame_list if f.mac_hex is not None or f.freshness_counter is not None
        ]
        unsigned_frames = [f for f in frame_list if f.mac_hex is None and f.freshness_counter is None]
        # Unsigned frames are in scope for fail-closed only if their bus carries signed frames
        # in this window, or their (bus, can_id) was ever MAC-verified (persistent set), so an
        # attacker cannot dodge by sending an unsigned-only window for a signed ID later.
        signed_buses = {f.bus for f in signed_frames}
        scoped_unsigned = [
            f for f in unsigned_frames
            if f.bus in signed_buses or (f.bus, f.can_id) in self._signed_keys
        ]
        if signed_frames or scoped_unsigned:
            if self.secret_key is None:
                return FreshnessAssessment(
                    status=FRESHNESS_FAILED,
                    epistemic_level=EPISTEMIC_CRYPTO_FAILED,
                    score=1.0,
                    cues=("signed CAN freshness metadata present but verifier secret key unavailable",),
                    crypto_checked=True,
                    replay_cues_count=1,
                )
            bad_mac = 0
            counter_rollback = 0
            for fr in signed_frames:
                if fr.mac_hex is None or fr.freshness_counter is None:
                    bad_mac += 1
                    continue
                expected = sign_frame_mac(
                    self.secret_key, fr.bus, fr.can_id, fr.dlc, fr.data, fr.freshness_counter
                )
                if not hmac.compare_digest(expected.lower(), fr.mac_hex.lower()):
                    bad_mac += 1
                    continue
                # Only MAC-verified frames may advance persistent state.
                key = (fr.bus, fr.can_id)
                self._signed_keys.add(key)
                prev_c = self._last_accepted_ctr.get(key)
                if prev_c is not None and fr.freshness_counter <= prev_c:
                    counter_rollback += 1
                    continue
                self._last_accepted_ctr[key] = fr.freshness_counter

            # Fail-closed for in-scope unsigned frames (see scoping above). Legacy unsigned
            # buses with no signed history stay out of scope.
            unsigned_in_scope = len(scoped_unsigned)

            if bad_mac > 0 or counter_rollback > 0 or unsigned_in_scope > 0:
                cues = []
                if bad_mac:
                    cues.append(f"cryptographic MAC verification failed on {bad_mac} frame(s)")
                if counter_rollback:
                    cues.append(
                        f"monotonic freshness counter rollback/repeat (incl. cross-window replay) on {counter_rollback} frame(s)"
                    )
                if unsigned_in_scope:
                    cues.append(
                        f"{unsigned_in_scope} unsigned frame(s) on signed bus/ID scope (fail-closed)"
                    )
                return FreshnessAssessment(
                    status=FRESHNESS_FAILED,
                    epistemic_level=EPISTEMIC_CRYPTO_FAILED,
                    score=1.0,
                    cues=tuple(cues),
                    crypto_checked=True,
                    replay_cues_count=bad_mac + counter_rollback + unsigned_in_scope,
                )

            return FreshnessAssessment(
                status=FRESHNESS_CRYPTO_VERIFIED,
                epistemic_level=EPISTEMIC_CRYPTO_VERIFIED,
                score=0.0,
                cues=(f"HMAC-SHA256 + monotonic counter verified across {len(signed_frames)} frame(s)",),
                crypto_checked=True,
                replay_cues_count=0,
            )

        # Path B: Passive legacy unsigned CAN (no signed frames at all) — NEVER claim CRYPTOGRAPHIC_FRESHNESS_VERIFIED!
        replay_cues: list[str] = []

        # Cue 1: Timestamp regression or cross-bus window skew
        last_ts_bus: dict[str, float] = {}
        bus_span: dict[str, tuple[float, float]] = {}
        ts_regressions = 0
        for fr in frame_list:
            pts = last_ts_bus.get(fr.bus)
            if pts is not None and fr.timestamp < pts - 1e-4:
                ts_regressions += 1
            last_ts_bus[fr.bus] = fr.timestamp
            b0, b1 = bus_span.get(fr.bus, (fr.timestamp, fr.timestamp))
            bus_span[fr.bus] = (min(b0, fr.timestamp), max(b1, fr.timestamp))

        if ts_regressions > 0:
            replay_cues.append(f"timestamp regression detected ({ts_regressions} out-of-order jumps)")

        if len(bus_span) >= 2:
            starts = [v[0] for v in bus_span.values()]
            if (max(starts) - min(starts)) > 2.0:
                replay_cues.append(
                    f"cross-bus capture start skew ({max(starts) - min(starts):.2f}s > 2.0s)"
                )

        by_bus: dict[str, list[CANFrame]] = {}
        for fr in frame_list:
            by_bus.setdefault(fr.bus, []).append(fr)
        k = self.ngram_len

        # Cue 3: Beat-frequency / double-injection collision on periodic IDs (strictly bus-scoped)
        beat_hits = 0
        periodic_frames = 0
        anomalous_keys: set[tuple[str, int]] = set()
        for bus, bframes in by_bus.items():
            prof_bus = self.profiles.get(bus)
            if prof_bus is None:
                continue
            last_id_ts: dict[tuple[str, int], float] = {}
            for fr in bframes:
                key = (bus, fr.can_id)
                prof = prof_bus.id_profiles.get(fr.can_id)
                if prof is None or not prof.is_periodic or prof.dt_p50 <= 1e-4:
                    continue
                periodic_frames += 1
                pts = last_id_ts.get(key)
                if pts is not None:
                    dt = fr.timestamp - pts
                    if 0.0 <= dt < max(0.0004, prof.dt_p50 * 0.40):
                        beat_hits += 1
                        anomalous_keys.add(key)
                last_id_ts[key] = fr.timestamp
        min_beat = max(2, int(0.015 * periodic_frames))
        if beat_hits >= min_beat:
            replay_cues.append(
                f"periodic timing beat collision ({beat_hits} double-interval hits vs ECU cadence)"
            )

        # Cue 4: Rolling counter rollback/jump across VERIFIED counter nibbles (strictly bus-scoped)
        ctr_anomalies = 0
        ctr_checked = 0
        for bus, bframes in by_bus.items():
            prof_bus = self.profiles.get(bus)
            if prof_bus is None:
                continue
            last_id_data: dict[tuple[str, int], bytes] = {}
            for fr in bframes:
                key = (bus, fr.can_id)
                prof = prof_bus.id_profiles.get(fr.can_id)
                if prof is not None and prof.counter_nibbles:
                    pdata = last_id_data.get(key)
                    if pdata is not None:
                        for bidx, mode, _ in prof.counter_nibbles:
                            if bidx < len(pdata) and bidx < len(fr.data):
                                ctr_checked += 1
                                pb, cb = pdata[bidx], fr.data[bidx]
                                ok = (
                                    (((pb + 1) & 0xFF) == cb)
                                    if mode == "byte"
                                    else ((((pb + 1) & 0x0F) == (cb & 0x0F)) if mode == "low" else ((((pb >> 4) + 1) & 0x0F) == ((cb >> 4) & 0x0F)))
                                )
                                if not ok:
                                    ctr_anomalies += 1
                                    anomalous_keys.add(key)
                last_id_data[key] = fr.data
        min_ctr = max(2, int(0.015 * ctr_checked))
        if ctr_anomalies >= min_ctr:
            replay_cues.append(
                f"rolling counter rollback/discontinuity ({ctr_anomalies} steps)"
            )

        # Scope Cue 2 (per-ID verbatim n-gram replay) strictly to IDs that also exhibited
        # beat collision, counter discontinuity, or timestamp regression (M7 WP1.5 RC-1)
        scoped_seq_repeats = 0
        if beat_hits >= min_beat or ctr_anomalies >= min_ctr or ts_regressions > 0:
            for bus, bframes in by_bus.items():
                by_id_check: dict[tuple[str, int], list[bytes]] = {}
                for f in bframes:
                    key = (bus, f.can_id)
                    if ts_regressions > 0 or key in anomalous_keys:
                        by_id_check.setdefault(key, []).append(f.data)
                for _, dlist in by_id_check.items():
                    if len(dlist) < 2 * k:
                        continue
                    seen_id_ng: dict[tuple[bytes, ...], int] = {}
                    for idx in range(0, len(dlist) - k + 1):
                        ng_d = tuple(dlist[idx : idx + k])
                        if len(set(ng_d)) < min(4, k):
                            continue
                        prev_idx = seen_id_ng.get(ng_d)
                        if prev_idx is not None and (idx - prev_idx) >= k:
                            scoped_seq_repeats += 1
                            break
                        seen_id_ng[ng_d] = idx
                    if scoped_seq_repeats:
                        break
                if scoped_seq_repeats:
                    break

        if scoped_seq_repeats > 0:
            replay_cues.append(
                f"verbatim non-constant {k}-frame per-ID CAN payload sequence replayed"
            )

        n_cues = len(replay_cues)
        if n_cues >= 1:
            score = min(0.95, 0.55 + 0.15 * n_cues)
            return FreshnessAssessment(
                status=FRESHNESS_STATISTICAL_REPLAY_SUSPECTED,
                epistemic_level=EPISTEMIC_STATISTICAL_SUSPICION,
                score=round(score, 4),
                cues=tuple(replay_cues),
                crypto_checked=False,
                replay_cues_count=n_cues,
            )

        return FreshnessAssessment(
            status=FRESHNESS_UNVERIFIABLE,
            epistemic_level=EPISTEMIC_UNVERIFIABLE,
            score=0.0,
            cues=("passive legacy unsigned CAN: no statistical replay cue observed, but cryptographic origin cannot be proven",),
            crypto_checked=False,
            replay_cues_count=0,
        )
