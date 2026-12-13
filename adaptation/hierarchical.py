"""Cross-Vehicle Generalisation & Hierarchical Adaptive Baselines (WP2 & WP3).

Implements and compares 5 explicit baseline strategies:
  - A_global:               Fleet-wide shared healthy baseline
  - B_vehicle:              Vehicle-specific statistical envelope [median, Q05, Q25, Q50, Q75, Q95, MAD]
  - C_op_state:             Vehicle + Operating-State conditioned baseline (DRIVING/FAST_CHARGING/SLOW_CHARGING/PARKED)
  - D_trust_gated_adaptive: Trust-gated adaptive updates (FREEZE / QUARANTINE / UPDATE_WITH_RATE_LIMIT)
  - E_hybrid_hierarchical:  Fleet-wide prior + empirical Bayes shrinkage personalization +
                            operating-state conditioning + conformal/MAD calibration + trust-gated adaptation

Reuses `physics/baselines.py` quantile/bucket primitives and `physics/applicability.py` unit & cadence
validation rather than duplicating logic. Zero third-party dependencies (pure Python stdlib).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import statistics
from dataclasses import dataclass
from typing import Any

from physics.applicability import estimate_signal_cadence_s, validate_signal_units
from physics.baselines import (
    BASELINE_SCHEMA_VERSION,
    _MIN_ROBUST_SCALE,
    _quantile,
)
from qsig.dual_axis import HIGH_TRUST_NORMAL, DualAxisReport, infer_operating_state

# Explicit per-vehicle calibration lifecycle stages
CALIBRATION_COLD_START = "COLD_START"
CALIBRATION_PROVISIONAL = "PROVISIONAL"
CALIBRATION_CALIBRATED = "CALIBRATED"
CALIBRATION_SUSPENDED = "SUSPENDED"

# Explicit adaptive gate actions
ACTION_UPDATE = "UPDATE_WITH_RATE_LIMIT"
ACTION_FREEZE = "FREEZE"
ACTION_QUARANTINE = "QUARANTINE"

STRATEGIES = (
    "A_global",
    "B_vehicle",
    "C_op_state",
    "D_trust_gated_adaptive",
    "E_hybrid_hierarchical",
)


@dataclass(frozen=True)
class RobustEnvelopeStats:
    """Distribution summary with full empirical quantiles & MAD."""
    signal_id: str
    scope: str
    sample_count: int
    q05: float
    q25: float
    median: float
    q75: float
    q95: float
    iqr: float
    mad: float
    robust_scale: float
    median_cadence_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal_id": self.signal_id,
            "scope": self.scope,
            "sample_count": self.sample_count,
            "q05": round(self.q05, 4),
            "q25": round(self.q25, 4),
            "median": round(self.median, 4),
            "q75": round(self.q75, 4),
            "q95": round(self.q95, 4),
            "iqr": round(self.iqr, 4),
            "mad": round(self.mad, 4),
            "robust_scale": round(self.robust_scale, 4),
            "median_cadence_s": round(self.median_cadence_s, 3),
        }


def compute_robust_envelope(signal_id: str, vals: list[float], scope: str, cadence_s: float = 0.0) -> RobustEnvelopeStats:
    s = sorted(float(v) for v in vals)
    q05 = _quantile(s, 0.05)
    q25 = _quantile(s, 0.25)
    med = _quantile(s, 0.50)
    q75 = _quantile(s, 0.75)
    q95 = _quantile(s, 0.95)
    iqr = q75 - q25
    mad = statistics.median(abs(v - med) for v in s)
    floor = _MIN_ROBUST_SCALE.get(signal_id, 1.0)
    scale = max(1.4826 * mad, iqr / 1.349, floor)
    return RobustEnvelopeStats(
        signal_id=signal_id,
        scope=scope,
        sample_count=len(s),
        q05=q05,
        q25=q25,
        median=med,
        q75=q75,
        q95=q95,
        iqr=iqr,
        mad=mad,
        robust_scale=scale,
        median_cadence_s=cadence_s,
    )


class GlobalFleetPrior:
    """Fleet-wide healthy statistical prior keyed by `(signal_id, operating_state)` and `ALL`."""

    def __init__(self, *, min_samples: int = 12):
        self.min_samples = min_samples
        self.source_vehicles: set[str] = set()
        self._buckets: dict[tuple[str, str], list[float]] = {}
        self._cadences: dict[str, list[float]] = {}

    def fit(
        self,
        fleet_sessions: list[tuple[str, dict[str, list[tuple[int, float]]]]],
        *,
        excluded_vehicles: set[str] | frozenset[str] = frozenset(),
    ) -> None:
        """Fit fleet prior strictly from allowed healthy calibration vehicles (zero LOOCV leakage)."""
        for vid, series in fleet_sessions:
            if vid in excluded_vehicles:
                continue
            op = infer_operating_state(series).state
            self.source_vehicles.add(vid)
            for sid, pts in series.items():
                if not pts:
                    continue
                ur = validate_signal_units(sid, pts)
                if not ur.ok:
                    continue
                s_pts = sorted(((int(t), float(v)) for t, v in pts), key=lambda x: x[0])
                vals = [v for _, v in s_pts]
                cad = estimate_signal_cadence_s(s_pts)
                if cad > 0:
                    self._cadences.setdefault(sid, []).append(cad)
                for key_op in dict.fromkeys((op, "ALL")):
                    buf = self._buckets.setdefault((sid, key_op), [])
                    buf.extend(vals)
                    if len(buf) > 10_000:
                        del buf[: len(buf) - 10_000]

    def get_prior(self, signal_id: str, operating_state: str = "ALL") -> RobustEnvelopeStats | None:
        for key_op in dict.fromkeys((operating_state, "ALL")):
            vals = self._buckets.get((signal_id, key_op))
            if vals and len(vals) >= self.min_samples:
                cad = statistics.median(self._cadences.get(signal_id, [])) if self._cadences.get(signal_id) else 0.0
                return compute_robust_envelope(signal_id, vals, f"fleet:{key_op}", cadence_s=cad)
        return None


@dataclass(frozen=True)
class ConformalCalibrationResult:
    signal_id: str
    alpha: float
    calibration_n: int
    threshold_nonconformity: float
    exchangeability_assumption_holds: bool
    caveat: str


class ConformalCalibrator:
    """Empirical conformal nonconformity calibrator a(x) = |x - median(B)| / (MAD(B) + eps)."""

    def __init__(self, *, alpha: float = 0.05, eps: float = 1e-3):
        self.alpha = max(0.005, min(0.5, float(alpha)))
        self.eps = float(eps)
        self._scores: dict[str, list[float]] = {}

    def score(self, value: float, envelope: RobustEnvelopeStats) -> float:
        denom = max(envelope.mad, envelope.robust_scale / 1.4826, self.eps)
        return abs(float(value) - envelope.median) / denom

    def fit_residuals(self, signal_id: str, values: list[float], envelope: RobustEnvelopeStats) -> ConformalCalibrationResult:
        scores = sorted(self.score(v, envelope) for v in values)
        self._scores[signal_id] = scores
        if not scores:
            return ConformalCalibrationResult(
                signal_id=signal_id,
                alpha=self.alpha,
                calibration_n=0,
                threshold_nonconformity=3.5,
                exchangeability_assumption_holds=False,
                caveat="No calibration residuals; using fallback threshold 3.5. Correlated vehicle telemetry violates iid exchangeability.",
            )
        n = len(scores)
        q_idx = min(n - 1, max(0, math.ceil((1.0 - self.alpha) * (n + 1)) - 1))
        thr = max(2.8, scores[q_idx])
        return ConformalCalibrationResult(
            signal_id=signal_id,
            alpha=self.alpha,
            calibration_n=n,
            threshold_nonconformity=round(thr, 4),
            exchangeability_assumption_holds=False,
            caveat=(
                "Empirical quantile over correlated windows within vehicles; finite-sample exchangeable "
                "conformal coverage guarantees do not hold strictly under temporal & vehicle grouping."
            ),
        )

    def get_threshold(self, signal_id: str) -> float:
        scores = self._scores.get(signal_id)
        if not scores:
            return 3.5
        n = len(scores)
        q_idx = min(n - 1, max(0, math.ceil((1.0 - self.alpha) * (n + 1)) - 1))
        return max(2.8, scores[q_idx])


@dataclass(frozen=True)
class AdaptiveUpdateDecision:
    vehicle_id: str
    action: str                      # UPDATE_WITH_RATE_LIMIT | FREEZE | QUARANTINE
    calibration_state: str           # COLD_START | PROVISIONAL | CALIBRATED | SUSPENDED
    revision: int
    reason: str
    signals_updated: tuple[str, ...]
    rate_clamped_signals: tuple[str, ...]
    quarantined_signals: tuple[str, ...]
    provenance_sha256: str


@dataclass(frozen=True)
class HierarchicalBaselineEstimate:
    vehicle_id: str
    signal_id: str
    strategy: str
    calibration_state: str
    shrinkage_weight: float          # 0.0 = pure fleet prior, 1.0 = pure vehicle envelope
    envelope: RobustEnvelopeStats | None
    observed_median: float | None
    observed_p90: float | None
    nonconformity_a: float | None
    threshold_a: float
    is_anomalous: bool
    abnormality_score: float
    explanation: str


class HierarchicalBaselineManager:
    """Unified cross-vehicle baseline manager supporting Strategies A..E, quarantine, & rollback."""

    MAX_HISTORY_SNAPSHOTS = 12
    MAX_BUCKET_VALUES = 1500

    def __init__(
        self,
        fleet_prior: GlobalFleetPrior | None = None,
        *,
        min_provisional: int = 12,
        min_calibrated: int = 30,
        shrinkage_n0: float = 6.0,
        trust_floor: float = 0.78,
        max_step_fraction: float = 0.25,
    ):
        self.fleet_prior = fleet_prior or GlobalFleetPrior()
        self.min_provisional = int(min_provisional)
        self.min_calibrated = int(min_calibrated)
        self.shrinkage_n0 = float(shrinkage_n0)
        self.trust_floor = float(trust_floor)
        self.max_step_fraction = float(max_step_fraction)
        self.conformal = ConformalCalibrator(alpha=0.05)

        # vehicle_id -> state dict
        self._profiles: dict[str, dict[str, Any]] = {}

    def _ensure_vehicle(self, vehicle_id: str) -> dict[str, Any]:
        if vehicle_id not in self._profiles:
            self._profiles[vehicle_id] = {
                "vehicle_id": vehicle_id,
                "revision": 0,
                "calibration_state": CALIBRATION_COLD_START,
                "suspended": False,
                "accepted_sessions": [],
                "quarantine": [],
                "poison_attempts": 0,
                # keyed by "sig||op_state" -> list[float]
                "buckets": {},
                "cadences": {},
                "history": [],
            }
        return self._profiles[vehicle_id]

    def _total_samples_for_vehicle(self, prof: dict[str, Any], signal_id: str | None = None) -> int:
        total = 0
        for k, vals in prof["buckets"].items():
            sid, op = k.split("||", 1)
            if op == "ALL" and (signal_id is None or sid == signal_id):
                total = max(total, len(vals))
        return total

    def get_calibration_state(self, vehicle_id: str, signal_id: str | None = None) -> str:
        prof = self._profiles.get(vehicle_id)
        if prof is None:
            return CALIBRATION_COLD_START
        if prof.get("suspended"):
            return CALIBRATION_SUSPENDED
        n = self._total_samples_for_vehicle(prof, signal_id)
        if n >= self.min_calibrated:
            return CALIBRATION_CALIBRATED
        if n >= self.min_provisional:
            return CALIBRATION_PROVISIONAL
        return CALIBRATION_COLD_START

    def provenance_sha256(self, vehicle_id: str) -> str:
        prof = self._profiles.get(vehicle_id)
        if prof is None:
            return ""
        payload = {
            "schema": BASELINE_SCHEMA_VERSION,
            "vehicle_id": vehicle_id,
            "revision": prof["revision"],
            "calibration_state": prof["calibration_state"],
            "bucket_counts": {k: len(v) for k, v in sorted(prof["buckets"].items())},
            "bucket_medians": {k: round(statistics.median(v), 4) for k, v in sorted(prof["buckets"].items()) if v},
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    def _snapshot(self, prof: dict[str, Any]) -> dict[str, Any]:
        snap = {
            "revision": prof["revision"],
            "calibration_state": prof["calibration_state"],
            "suspended": prof["suspended"],
            "accepted_sessions": list(prof["accepted_sessions"]),
            "buckets": {k: list(v) for k, v in prof["buckets"].items()},
            "cadences": {k: list(v) for k, v in prof["cadences"].items()},
        }
        return snap

    def rollback(self, vehicle_id: str, to_revision: int | None = None) -> tuple[bool, int, str]:
        """Atomically roll back a vehicle profile to an earlier trusted revision."""
        prof = self._profiles.get(vehicle_id)
        if prof is None or not prof["history"]:
            return False, 0, ""
        target_idx = -1
        if to_revision is not None:
            for i, snap in enumerate(prof["history"]):
                if snap["revision"] == to_revision:
                    target_idx = i
                    break
        snap = prof["history"][target_idx]
        del prof["history"][target_idx:]
        prof["revision"] = snap["revision"]
        prof["calibration_state"] = snap["calibration_state"]
        prof["suspended"] = snap["suspended"]
        prof["accepted_sessions"] = list(snap["accepted_sessions"])
        prof["buckets"] = {k: list(v) for k, v in snap["buckets"].items()}
        prof["cadences"] = {k: list(v) for k, v in snap["cadences"].items()}
        return True, prof["revision"], self.provenance_sha256(vehicle_id)

    def get_envelope(
        self,
        vehicle_id: str,
        signal_id: str,
        operating_state: str,
        *,
        strategy: str = "E_hybrid_hierarchical",
    ) -> tuple[RobustEnvelopeStats | None, float]:
        """Return (envelope, shrinkage_weight) for Strategy A..E."""
        if strategy == "A_global":
            return self.fleet_prior.get_prior(signal_id, operating_state), 0.0

        prof = self._profiles.get(vehicle_id)
        veh_vals: list[float] | None = None
        veh_cad = 0.0
        scope_op = operating_state
        if prof is not None:
            cads = prof["cadences"].get(signal_id, [])
            veh_cad = statistics.median(cads) if cads else 0.0
            if strategy == "B_vehicle":
                vals = prof["buckets"].get(f"{signal_id}||ALL")
                if vals and len(vals) >= self.min_provisional:
                    veh_vals = vals
                    scope_op = "ALL"
            else:
                # Try op-state first, fallback to ALL on the same vehicle
                vals = prof["buckets"].get(f"{signal_id}||{operating_state}")
                if vals and len(vals) >= self.min_provisional:
                    veh_vals = vals
                else:
                    vals_all = prof["buckets"].get(f"{signal_id}||ALL")
                    if vals_all and len(vals_all) >= self.min_provisional:
                        veh_vals = vals_all
                        scope_op = "ALL"

        if strategy in ("B_vehicle", "C_op_state"):
            if veh_vals is None:
                return None, 0.0
            return compute_robust_envelope(signal_id, veh_vals, f"{vehicle_id}:{scope_op}", cadence_s=veh_cad), 1.0

        # Strategies D_trust_gated_adaptive & E_hybrid_hierarchical:
        # Shrink smoothly from GlobalFleetPrior toward vehicle-specific op-state envelope
        prior = self.fleet_prior.get_prior(signal_id, operating_state)
        if veh_vals is None:
            return prior, 0.0
        veh_env = compute_robust_envelope(signal_id, veh_vals, f"{vehicle_id}:{scope_op}", cadence_s=veh_cad)
        if prior is None or strategy == "D_trust_gated_adaptive":
            return veh_env, 1.0

        # Empirical Bayes shrinkage: location converges smoothly via w = n_v / (n_v + shrinkage_n0),
        # while dispersion converges faster via w_scale = n_v / (n_v + 2.0) once n_v >= min_provisional
        # so cross-OEM fleet variance never masks a calibrated vehicle's personalized fault excursion.
        n_v = len(veh_vals)
        w = n_v / (n_v + self.shrinkage_n0)
        w_scale = n_v / (n_v + 2.0)
        floor = _MIN_ROBUST_SCALE.get(signal_id, 1.0)
        blended = RobustEnvelopeStats(
            signal_id=signal_id,
            scope=f"hybrid({vehicle_id}:{scope_op},w={w:.2f})",
            sample_count=n_v,
            q05=w * veh_env.q05 + (1.0 - w) * prior.q05,
            q25=w * veh_env.q25 + (1.0 - w) * prior.q25,
            median=w * veh_env.median + (1.0 - w) * prior.median,
            q75=w * veh_env.q75 + (1.0 - w) * prior.q75,
            q95=w * veh_env.q95 + (1.0 - w) * prior.q95,
            iqr=w_scale * veh_env.iqr + (1.0 - w_scale) * prior.iqr,
            mad=w_scale * veh_env.mad + (1.0 - w_scale) * prior.mad,
            robust_scale=max(floor, w_scale * veh_env.robust_scale + (1.0 - w_scale) * prior.robust_scale),
            median_cadence_s=veh_cad or prior.median_cadence_s,
        )
        return blended, round(w, 4)

    def update_adaptive(
        self,
        vehicle_id: str,
        all_series: dict[str, list[tuple[int, float]]],
        *,
        dual_axis: DualAxisReport | None = None,
        physics_report: Any | None = None,
        active_fault_hypothesis: bool = False,
        session_id: str = "",
        allow_bootstrap: bool = False,
    ) -> AdaptiveUpdateDecision:
        """Trust-gated, quarantined, rate-limited update (never adapts during anomalies or shifts)."""
        prof = self._ensure_vehicle(vehicle_id)

        def _finish(action: str, reason: str, upd=(), clamped=(), quar=()) -> AdaptiveUpdateDecision:
            prof["calibration_state"] = self.get_calibration_state(vehicle_id)
            return AdaptiveUpdateDecision(
                vehicle_id=vehicle_id,
                action=action,
                calibration_state=prof["calibration_state"],
                revision=prof["revision"],
                reason=reason,
                signals_updated=tuple(upd),
                rate_clamped_signals=tuple(clamped),
                quarantined_signals=tuple(quar),
                provenance_sha256=self.provenance_sha256(vehicle_id),
            )

        # Gate 1: Unit & timestamp validity
        for sid, pts in all_series.items():
            if not pts:
                continue
            ur = validate_signal_units(sid, pts)
            if not ur.ok:
                prof["poison_attempts"] += 1
                prof["suspended"] = True
                return _finish(ACTION_FREEZE, f"FREEZE: unit validation failed on {sid} ({ur.issue})")
            ts = [t for t, _ in pts]
            if any(ts[i] < ts[i - 1] for i in range(1, len(ts))):
                prof["poison_attempts"] += 1
                return _finish(ACTION_FREEZE, f"FREEZE: non-monotonic timestamps on {sid}")

        # Gate 2: Active fault hypothesis or physics violation -> FREEZE
        if active_fault_hypothesis:
            prof["suspended"] = True
            return _finish(ACTION_FREEZE, "FREEZE: active fault hypothesis under investigation")
        if physics_report is not None:
            if getattr(physics_report, "measurement_inconsistency_count", 0) > 0:
                prof["poison_attempts"] += 1
                prof["suspended"] = True
                return _finish(ACTION_FREEZE, "FREEZE: physics measurement law violation")
            if getattr(physics_report, "vehicle_abnormality_count", 0) > 0:
                prof["suspended"] = True
                return _finish(ACTION_FREEZE, "FREEZE: physics vehicle-state abnormality detected")

        # Gate 3: Q-SIG trust check
        if dual_axis is None and not allow_bootstrap:
            return _finish(ACTION_FREEZE, "FREEZE: missing Q-SIG DualAxisReport")
        if dual_axis is not None:
            if dual_axis.should_abstain or dual_axis.measurement_trust < self.trust_floor:
                prof["poison_attempts"] += 1
                return _finish(ACTION_FREEZE, f"FREEZE: Q-SIG trust={dual_axis.measurement_trust:.2f} < {self.trust_floor:.2f}")
            if dual_axis.quad_state != HIGH_TRUST_NORMAL:
                prof["suspended"] = True
                return _finish(ACTION_FREEZE, f"FREEZE: Q-SIG quad_state={dual_axis.quad_state} != HIGH_TRUST_NORMAL")

        # Gate 4: Distribution-shift & outlier QUARANTINE check against THIS vehicle's own raw envelope
        # (Never compare an already-observed vehicle against a fleet-pulled prior, which would falsely
        # flag consistent cold-climate/warm-climate vehicles!)
        op_state = (dual_axis.operating_state.state if dual_axis is not None else infer_operating_state(all_series).state)
        quar_sigs: list[str] = []
        for sid, pts in all_series.items():
            if len(pts) < 3:
                continue
            if not (prof["buckets"].get(f"{sid}||{op_state}") or prof["buckets"].get(f"{sid}||ALL")):
                continue
            env, _w = self.get_envelope(vehicle_id, sid, op_state, strategy="D_trust_gated_adaptive")
            if env is not None:
                obs_med = statistics.median(v for _, v in pts)
                shift_z = abs(obs_med - env.median) / max(env.robust_scale, 1e-6)
                a_score = self.conformal.score(obs_med, env)
                if shift_z >= 2.2 or a_score >= max(2.8, self.conformal.get_threshold(sid)):
                    quar_sigs.append(sid)

        if quar_sigs:
            prof["poison_attempts"] += 1
            prof["suspended"] = True
            prof["quarantine"].append({"session_id": session_id, "signals": quar_sigs})
            return _finish(
                ACTION_QUARANTINE,
                f"QUARANTINE: distribution shift / slow-drift outlier on {', '.join(quar_sigs)}",
                quar=quar_sigs,
            )

        # Gate 5: Safe update WITH RATE LIMITING + rollback snapshot
        prof["history"].append(self._snapshot(prof))
        if len(prof["history"]) > self.MAX_HISTORY_SNAPSHOTS:
            prof["history"].pop(0)

        updated: list[str] = []
        clamped: list[str] = []
        for sid, pts in all_series.items():
            if not pts:
                continue
            s_pts = sorted(((int(t), float(v)) for t, v in pts), key=lambda x: x[0])
            vals = [v for _, v in s_pts]
            # Per-update median step rate-limiting against existing vehicle envelope
            existing = prof["buckets"].get(f"{sid}||{op_state}") or prof["buckets"].get(f"{sid}||ALL")
            if existing and len(existing) >= self.min_provisional:
                cur_env = compute_robust_envelope(sid, existing, "cur")
                max_delta = self.max_step_fraction * cur_env.robust_scale
                batch_med = statistics.median(vals)
                shift = batch_med - cur_env.median
                if abs(shift) > max_delta:
                    adj = math.copysign(max_delta, shift) - shift
                    vals = [v + adj for v in vals]
                    clamped.append(sid)

            cad = estimate_signal_cadence_s(s_pts)
            if cad > 0:
                prof["cadences"].setdefault(sid, []).append(cad)
            for key_op in dict.fromkeys((op_state, "ALL")):
                k = f"{sid}||{key_op}"
                buf = prof["buckets"].setdefault(k, [])
                buf.extend(vals)
                if len(buf) > self.MAX_BUCKET_VALUES:
                    del buf[: len(buf) - self.MAX_BUCKET_VALUES]
            updated.append(sid)

        prof["suspended"] = False
        prof["revision"] += 1
        prof["accepted_sessions"].append(session_id or f"rev-{prof['revision']}")
        return _finish(
            ACTION_UPDATE,
            f"updated revision {prof['revision']} under {op_state}",
            upd=sorted(updated),
            clamped=sorted(clamped),
        )

    def assess_deviation(
        self,
        vehicle_id: str,
        signal_id: str,
        all_series: dict[str, list[tuple[int, float]]],
        *,
        strategy: str = "E_hybrid_hierarchical",
        conformal_threshold: float | None = None,
    ) -> HierarchicalBaselineEstimate:
        op_state = infer_operating_state(all_series).state
        pts = all_series.get(signal_id) or []
        cal_state = self.get_calibration_state(vehicle_id, signal_id)
        env, w = self.get_envelope(vehicle_id, signal_id, op_state, strategy=strategy)
        thr_a = conformal_threshold if conformal_threshold is not None else self.conformal.get_threshold(signal_id)

        if env is None or len(pts) < 3:
            return HierarchicalBaselineEstimate(
                vehicle_id=vehicle_id,
                signal_id=signal_id,
                strategy=strategy,
                calibration_state=cal_state,
                shrinkage_weight=w,
                envelope=env,
                observed_median=None,
                observed_p90=None,
                nonconformity_a=None,
                threshold_a=thr_a,
                is_anomalous=False,
                abnormality_score=0.0,
                explanation=f"{strategy}: insufficient reference data for {vehicle_id}/{signal_id} ({cal_state}).",
            )

        vals = sorted(float(v) for _, v in pts)
        obs_med = _quantile(vals, 0.50)
        obs_p90 = _quantile(vals, 0.90)
        a_med = abs(obs_med - env.median) / max(env.robust_scale, 1e-6)
        a_p90 = abs(obs_p90 - env.median) / max(env.robust_scale, 1e-6)
        eff_a = max(a_med, 0.78 * a_p90)

        # Conservative threshold accounting for cold-start zero-shot uncertainty
        eff_thr = thr_a + (0.6 if cal_state == CALIBRATION_COLD_START else 0.0)
        anomalous = eff_a >= eff_thr
        if anomalous:
            abn = min(0.95, 0.55 + 0.12 * min(3.3, eff_a - eff_thr))
        else:
            abn = max(0.0, min(0.40, 0.12 * eff_a))

        return HierarchicalBaselineEstimate(
            vehicle_id=vehicle_id,
            signal_id=signal_id,
            strategy=strategy,
            calibration_state=cal_state,
            shrinkage_weight=w,
            envelope=env,
            observed_median=round(obs_med, 4),
            observed_p90=round(obs_p90, 4),
            nonconformity_a=round(eff_a, 4),
            threshold_a=round(eff_thr, 4),
            is_anomalous=anomalous,
            abnormality_score=round(abn, 4),
            explanation=(
                f"{strategy} ({cal_state}, w={w:.2f}): obs_med={obs_med:.2f} vs "
                f"env_med={env.median:.2f}+/-{env.robust_scale:.2f} -> a={eff_a:.2f} (thr={eff_thr:.2f})"
            ),
        )

    def export_state(self) -> dict[str, Any]:
        return {
            "schema_version": BASELINE_SCHEMA_VERSION,
            "profiles": copy.deepcopy(self._profiles),
        }

    def load_state(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or state.get("schema_version") != BASELINE_SCHEMA_VERSION:
            raise ValueError("Incompatible baseline store schema version")
        profiles = state.get("profiles")
        if not isinstance(profiles, dict):
            raise ValueError("Malformed baseline profiles payload")
        self._profiles = copy.deepcopy(profiles)
