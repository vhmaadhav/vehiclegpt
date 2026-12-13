"""Context-Aware Periodic-ID Absence / Timeout Watchdog (Milestone 6.2).

Detects sustained suppression (suspension / bus-off silencing) of safety-relevant
periodic ECUs while preserving low false alarms under jitter, variable periods,
ECU sleep, ignition-off, and capture boundaries.

Design guarantees (pure Python stdlib, zero external dependencies):
  1. Per-`(bus, can_id)` periodicity learning:
     Only monitors IDs proven strictly periodic during benign calibration
     (`is_periodic`, `frame_count >= min_cal_frames`, `0.002 <= dt_p50 <= 1.25 s`,
     `dt_p99 / dt_p50 <= 2.5`, and bounded `dt_max` so intermittent/sleeping IDs
     are never falsely armed).
  2. Live establishment & sustained timeout:
     Requires each ID to be observed live (`>= min_seen_to_arm` frames) in the
     current session before arming, applies a jitter-aware adaptive timeout
     (`max(3.5 * max(dt_p99, dt_p50), 1.5 * dt_max, 0.45 s)`), and requires
     `>= min_consecutive_misses` consecutive silent windows before alerting.
  3. Operating-context awareness:
     Suppresses alerts only when the WHOLE bus is quiet: active bus frame rate below
     25% of nominal, or near-all armed IDs silent (`active/armed < whole_bus_quiet_peer_ratio`).
     Partial silence of armed IDs (e.g. 40% of periodic ECUs suppressed) is NOT
     suppressed and is reported as `SUSPECTED_SUSPENSION` after
     `min_consecutive_misses` windows. Resets cleanly across capture gaps (`> 2.0 s`).
     Whole-bus quiet (sleep / ignition-off / bus-off) emits `BUS_INACTIVE_OR_SLEEP`
     context without raising a false suspension attack.

Known limitation (M6.2): IDs that are absent from the whole capture session cannot be
armed from observation alone, so silencing an ID from capture start is not detected.
An optional `expected_ids` per-bus list (e.g. from a DBC) pre-arms those IDs: their
silence is measured from the session start. Without it, this is a documented gap.
  4. Epistemic honesty:
     Emits `SUSPECTED_SUSPENSION` (statistical suspicion, NEVER silently upgraded
     to cryptographic proof), capping Q-SIG trust conservatively while preserving
     indeterminate outcomes when operating context is insufficient.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .bus_monitors import BusProfile, CANIdProfile
from .types import (
    VERDICT_BENIGN,
    VERDICT_SUSPECTED_SUSPENSION,
    BusMonitorFinding,
    CANFrame,
)

CONTEXT_ACTIVE = "BUS_ACTIVE"
CONTEXT_WARMUP = "WATCHDOG_WARMUP"
CONTEXT_BUS_QUIET = "BUS_INACTIVE_OR_SLEEP"
CONTEXT_CAPTURE_GAP = "CAPTURE_GAP_RESET"


@dataclass(frozen=True)
class WatchdogIdSpec:
    """Learned monitoring specification for one continuously active periodic `(bus, can_id)`."""

    bus: str
    can_id: int
    dt_p50: float
    dt_p99: float
    dt_max: float
    timeout_s: float


def _is_watchdog_eligible(prof: CANIdProfile, *, min_cal_frames: int = 100) -> bool:
    if not prof.is_periodic:
        return False
    if prof.frame_count < min_cal_frames:
        return False
    if prof.dt_p50 < 0.002 or prof.dt_p50 > 1.25:
        return False
    if prof.dt_p99 <= 0.0 or (prof.dt_p99 / max(prof.dt_p50, 1e-6)) > 2.5:
        return False
    # Exclude intermittent ECUs that naturally went silent for >max(4*p99, p99+1.0s) in benign training
    if prof.dt_max > 0.0 and prof.dt_max > max(4.0 * prof.dt_p99, prof.dt_p99 + 1.0):
        return False
    return True


class PeriodicAbsenceWatchdog:
    """Stateful per-(bus, can_id) periodic-message timeout watchdog."""

    detector_name = "periodic_id_absence_watchdog"

    def __init__(
        self,
        profiles: dict[str, BusProfile] | None = None,
        *,
        min_cal_frames: int = 100,
        min_seen_to_arm: int = 5,
        min_consecutive_misses: int = 2,
        min_active_peers: int = 4,
        whole_bus_quiet_peer_ratio: float = 0.25,
        capture_gap_reset_s: float = 2.0,
        expected_ids: dict[str, Iterable[int]] | None = None,
    ) -> None:
        self.profiles = profiles or {}
        self.min_cal_frames = int(min_cal_frames)
        self.min_seen_to_arm = int(min_seen_to_arm)
        self.min_consecutive_misses = max(1, int(min_consecutive_misses))
        self.min_active_peers = int(min_active_peers)
        # Only near-all silence (active/armed below this) counts as whole-bus quiet.
        self.whole_bus_quiet_peer_ratio = float(whole_bus_quiet_peer_ratio)
        self.capture_gap_reset_s = float(capture_gap_reset_s)
        # Optional per-bus expected periodic IDs (e.g. from a DBC). Expected IDs are armed
        # from the session start, so total silence from capture start is detected.
        self._expected: dict[str, frozenset[int]] = {
            bus: frozenset(int(c) for c in ids) for bus, ids in (expected_ids or {}).items()
        }
        self._session_t0: dict[str, float] = {}

        # Build bus-scoped WatchdogIdSpec table strictly from benign BusProfiles
        self.specs: dict[str, dict[int, WatchdogIdSpec]] = {}
        for bus, prof in self.profiles.items():
            bus_specs: dict[int, WatchdogIdSpec] = {}
            for cid, ip in prof.id_profiles.items():
                if not _is_watchdog_eligible(ip, min_cal_frames=self.min_cal_frames):
                    continue
                nominal = max(ip.dt_p99, ip.dt_p50)
                timeout_s = max(
                    3.5 * nominal,
                    (1.5 * ip.dt_max) if ip.dt_max > 0.0 else 0.0,
                    0.45,
                )
                bus_specs[cid] = WatchdogIdSpec(
                    bus=bus,
                    can_id=cid,
                    dt_p50=ip.dt_p50,
                    dt_p99=ip.dt_p99,
                    dt_max=ip.dt_max,
                    timeout_s=timeout_s,
                )
            self.specs[bus] = bus_specs

        # Live session state keyed strictly by (bus, can_id)
        self._seen_count: dict[tuple[str, int], int] = {}
        self._last_seen_ts: dict[tuple[str, int], float] = {}
        self._miss_streak: dict[tuple[str, int], int] = {}
        self._last_bus_ts: dict[str, float] = {}
        self.last_context_by_bus: dict[str, str] = {}

    def reset_bus(self, bus: str) -> None:
        """Reset live session timers for a bus (e.g., after ignition cycle or capture gap)."""
        for k in [k for k in self._seen_count if k[0] == bus]:
            del self._seen_count[k]
        for k in [k for k in self._last_seen_ts if k[0] == bus]:
            del self._last_seen_ts[k]
        for k in [k for k in self._miss_streak if k[0] == bus]:
            del self._miss_streak[k]
        self._last_bus_ts.pop(bus, None)
        self._session_t0.pop(bus, None)

    def evaluate_bus(self, bus: str, frames: Iterable[CANFrame]) -> BusMonitorFinding:
        frame_list = list(frames)
        bus_specs = self.specs.get(bus, {})
        if not frame_list or not bus_specs:
            self.last_context_by_bus[bus] = CONTEXT_WARMUP
            return BusMonitorFinding(bus, self.detector_name, VERDICT_BENIGN, 0.0, (), (), 0.0, 0.0, len(frame_list))

        t0 = min(f.timestamp for f in frame_list)
        t1 = max(f.timestamp for f in frame_list)
        dur = max(0.05, t1 - t0)
        fps = len(frame_list) / dur

        # Handle capture boundary gaps or timestamp regressions cleanly without false alerts
        prev_bus_t = self._last_bus_ts.get(bus)
        if prev_bus_t is not None and ((t0 - prev_bus_t) > self.capture_gap_reset_s or t1 < prev_bus_t - 0.1):
            self.reset_bus(bus)
            self.last_context_by_bus[bus] = CONTEXT_CAPTURE_GAP
        self._last_bus_ts[bus] = t1

        # Session start for this bus (reset on capture gap / reset_bus); anchors expected IDs.
        session_t0 = self._session_t0.setdefault(bus, t0)
        expected = self._expected.get(bus, frozenset())

        # Update live observation state for all eligible IDs seen in this window
        seen_this_win: set[int] = set()
        for fr in frame_list:
            if fr.can_id in bus_specs:
                key = (bus, fr.can_id)
                self._seen_count[key] = self._seen_count.get(key, 0) + 1
                self._last_seen_ts[key] = max(self._last_seen_ts.get(key, fr.timestamp), fr.timestamp)
                self._miss_streak[key] = 0
                seen_this_win.add(fr.can_id)
        for cid in expected:
            if cid in bus_specs:
                # Expected but never observed: silence is measured from the session start.
                self._last_seen_ts.setdefault((bus, cid), session_t0)

        # Identify armed periodic IDs on this bus (observed live, or declared expected)
        armed_ids = [
            cid for cid in bus_specs
            if self._seen_count.get((bus, cid), 0) >= self.min_seen_to_arm or cid in expected
        ]
        if len(armed_ids) < self.min_active_peers:
            self.last_context_by_bus[bus] = CONTEXT_WARMUP
            return BusMonitorFinding(bus, self.detector_name, VERDICT_BENIGN, 0.0, (), (), t0, t1, len(frame_list))

        # Check active peer ratio & bus rate to separate targeted suppression from ECU sleep / bus inactivity
        active_peers = 0
        timed_out_candidates: list[tuple[int, float, WatchdogIdSpec]] = []
        for cid in armed_ids:
            spec = bus_specs[cid]
            last_t = self._last_seen_ts.get((bus, cid), t1)
            gap_s = max(0.0, t1 - last_t)
            if gap_s <= spec.timeout_s:
                active_peers += 1
            else:
                timed_out_candidates.append((cid, gap_s, spec))

        peer_ratio = active_peers / float(len(armed_ids))
        prof_bus = self.profiles.get(bus)
        min_active_fps = (0.25 * prof_bus.bus_rate_p50_fps) if (prof_bus and prof_bus.bus_rate_p50_fps > 0) else 10.0

        # Whole-bus quiet only (rate collapsed, or near-all armed IDs silent): sleep / ignition-off /
        # bus-off. Partial silence of armed IDs is NOT suppressed here; it falls through to the
        # confirmation logic below and is reported as SUSPECTED_SUSPENSION.
        whole_bus_quiet = peer_ratio < self.whole_bus_quiet_peer_ratio or fps < min_active_fps
        if whole_bus_quiet:
            self.last_context_by_bus[bus] = CONTEXT_BUS_QUIET
            for cid, _, _ in timed_out_candidates:
                self._miss_streak[(bus, cid)] = 0
            return BusMonitorFinding(
                bus=bus,
                detector=self.detector_name,
                verdict=VERDICT_BENIGN,
                score=0.0,
                cues=(
                    f"{bus} operating context quiet/sleep (active peers {active_peers}/{len(armed_ids)}, "
                    f"{fps:.1f} fps): watchdog suppressed to preserve indeterminate context",
                ),
                can_ids=(),
                timestamp_start=t0,
                timestamp_end=t1,
                frame_count=len(frame_list),
            )

        self.last_context_by_bus[bus] = CONTEXT_ACTIVE
        confirmed: list[tuple[int, float, WatchdogIdSpec, int]] = []
        for cid, gap_s, spec in timed_out_candidates:
            key = (bus, cid)
            streak = self._miss_streak.get(key, 0) + 1
            self._miss_streak[key] = streak
            if streak >= self.min_consecutive_misses:
                confirmed.append((cid, gap_s, spec, streak))

        if not confirmed:
            return BusMonitorFinding(bus, self.detector_name, VERDICT_BENIGN, 0.0, (), (), t0, t1, len(frame_list))

        cues = []
        hit_ids = []
        max_ratio = 0.0
        for cid, gap_s, spec, streak in confirmed[:6]:
            id_hex = f"0x{cid:03X}"
            hit_ids.append(id_hex)
            ratio = gap_s / max(spec.timeout_s, 1e-6)
            if ratio > max_ratio:
                max_ratio = ratio
            cues.append(
                f"{bus}:{id_hex} periodic timeout ({gap_s:.2f}s silent > {spec.timeout_s:.2f}s limit, "
                f"{streak} missed windows while {active_peers}/{len(armed_ids)} peers active)"
            )
        score = min(0.92, 0.72 + 0.05 * min(4.0, max_ratio))
        return BusMonitorFinding(
            bus=bus,
            detector=self.detector_name,
            verdict=VERDICT_SUSPECTED_SUSPENSION,
            score=round(score, 4),
            cues=tuple(cues),
            can_ids=tuple(hit_ids),
            timestamp_start=t0,
            timestamp_end=t1,
            frame_count=len(frame_list),
        )
