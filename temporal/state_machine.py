"""Auditable temporal diagnostic state machine for progressive fault tracking (WP4).

Implements deterministic transition dynamics:
  S_t = f(S_{t-1}, r_t, q_t, o_t, corroborated, prerequisites_ok, physics_violation)

States:
  - NORMAL
  - WATCH
  - INVESTIGATE
  - SUSPECTED_FAULT
  - CONFIRMED_EVIDENCE
  - INDETERMINATE

Safety guarantee:
  Never jumps to CONFIRMED_EVIDENCE solely on a transient spike or uncorroborated
  score; requires sustained positive CUSUM/EWMA evidence + valid prerequisites +
  trust >= trust_floor + corroboration.

Pure Python stdlib (zero external dependencies).
"""
from __future__ import annotations

from dataclasses import dataclass

STATE_NORMAL = "NORMAL"
STATE_WATCH = "WATCH"
STATE_INVESTIGATE = "INVESTIGATE"
STATE_SUSPECTED_FAULT = "SUSPECTED_FAULT"
STATE_CONFIRMED_EVIDENCE = "CONFIRMED_EVIDENCE"
STATE_INDETERMINATE = "INDETERMINATE"

TEMPORAL_STATES = (
    STATE_NORMAL,
    STATE_WATCH,
    STATE_INVESTIGATE,
    STATE_SUSPECTED_FAULT,
    STATE_CONFIRMED_EVIDENCE,
    STATE_INDETERMINATE,
)


@dataclass(frozen=True)
class TemporalStateSnapshot:
    step_idx: int
    timestamp_s: int
    state: str
    prev_state: str
    operating_state: str
    residual_score: float
    measurement_trust: float
    ewma_residual: float
    cusum_stat: float
    persistence_streak: int
    corroborated: bool
    prerequisites_ok: bool
    physics_violation: bool
    transition_reason: str

    def to_dict(self) -> dict:
        return {
            "step_idx": self.step_idx,
            "timestamp_s": self.timestamp_s,
            "state": self.state,
            "prev_state": self.prev_state,
            "operating_state": self.operating_state,
            "residual_score": round(self.residual_score, 4),
            "measurement_trust": round(self.measurement_trust, 4),
            "ewma_residual": round(self.ewma_residual, 4),
            "cusum_stat": round(self.cusum_stat, 4),
            "persistence_streak": self.persistence_streak,
            "corroborated": self.corroborated,
            "prerequisites_ok": self.prerequisites_ok,
            "physics_violation": self.physics_violation,
            "transition_reason": self.transition_reason,
        }


class TemporalDiagnosticTracker:
    """Tracks evolving residual/trust observations to detect deteriorating faults early without transient false alarms."""

    def __init__(
        self,
        *,
        alpha: float = 0.35,
        cusum_drift_k: float = 0.28,
        trust_floor: float = 0.70,
        watch_cusum: float = 0.25,
        investigate_cusum: float = 0.70,
        suspected_cusum: float = 1.35,
        confirmed_cusum: float = 1.90,
        confirmed_min_streak: int = 3,
    ):
        self.alpha = float(alpha)
        self.cusum_drift_k = float(cusum_drift_k)
        self.trust_floor = float(trust_floor)
        self.watch_cusum = float(watch_cusum)
        self.investigate_cusum = float(investigate_cusum)
        self.suspected_cusum = float(suspected_cusum)
        self.confirmed_cusum = float(confirmed_cusum)
        self.confirmed_min_streak = int(confirmed_min_streak)

        self.state: str = STATE_NORMAL
        self.ewma: float = 0.0
        self.cusum: float = 0.0
        self.streak: int = 0
        self.low_trust_streak: int = 0
        self.history: list[TemporalStateSnapshot] = []

    def step(
        self,
        timestamp_s: int,
        residual_score: float,
        measurement_trust: float,
        operating_state: str = "DRIVING",
        *,
        corroborated: bool = False,
        prerequisites_ok: bool = True,
        physics_violation: bool = False,
    ) -> TemporalStateSnapshot:
        """Advance temporal state machine by one window/observation."""
        r = max(0.0, float(residual_score))
        q = max(0.0, min(1.0, float(measurement_trust)))
        prev = self.state
        idx = len(self.history)

        if not prerequisites_ok or q < self.trust_floor or physics_violation:
            self.low_trust_streak += 1
            self.streak = 0
            new_state = STATE_INDETERMINATE
            reason = (
                "missing prerequisites" if not prerequisites_ok else
                ("physics measurement violation" if physics_violation else f"low measurement trust ({q:.2f} < {self.trust_floor:.2f})")
            )
        else:
            self.low_trust_streak = 0
            self.ewma = self.alpha * r + (1.0 - self.alpha) * self.ewma
            self.cusum = max(0.0, self.cusum + (r - self.cusum_drift_k))
            if r >= self.cusum_drift_k:
                self.streak += 1
            else:
                self.streak = max(0, self.streak - 1)
                if r < 0.20:
                    self.cusum = max(0.0, self.cusum * 0.65)

            if self.cusum >= self.confirmed_cusum and self.streak >= self.confirmed_min_streak and corroborated:
                new_state = STATE_CONFIRMED_EVIDENCE
                reason = f"sustained cusum={self.cusum:.2f} (streak={self.streak}) + multi-signal/physics corroboration in {operating_state}"
            elif self.cusum >= self.suspected_cusum and self.streak >= 2:
                new_state = STATE_SUSPECTED_FAULT
                reason = f"persistent deviation (cusum={self.cusum:.2f}, ewma={self.ewma:.2f}, streak={self.streak})"
            elif self.cusum >= self.investigate_cusum or (self.ewma >= 0.45 and self.streak >= 2):
                new_state = STATE_INVESTIGATE
                reason = f"developing trend (cusum={self.cusum:.2f}, ewma={self.ewma:.2f})"
            elif self.cusum >= self.watch_cusum or r >= 0.45:
                new_state = STATE_WATCH
                reason = f"initial residual elevation (r={r:.2f}, cusum={self.cusum:.2f})"
            else:
                new_state = STATE_NORMAL
                reason = f"within normal envelope (ewma={self.ewma:.2f}, cusum={self.cusum:.2f})"

        self.state = new_state
        snap = TemporalStateSnapshot(
            step_idx=idx,
            timestamp_s=int(timestamp_s),
            state=new_state,
            prev_state=prev,
            operating_state=operating_state,
            residual_score=r,
            measurement_trust=q,
            ewma_residual=self.ewma,
            cusum_stat=self.cusum,
            persistence_streak=self.streak,
            corroborated=corroborated,
            prerequisites_ok=prerequisites_ok,
            physics_violation=physics_violation,
            transition_reason=reason,
        )
        self.history.append(snap)
        return snap
