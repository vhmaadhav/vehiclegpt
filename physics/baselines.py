"""Vehicle-Specific Healthy Baselines conditioned on operating state & trust-gated updates.

Design guarantees (Milestone 4 Phase 2):
  1. Robust median and quantile estimation (Q10, Q25, Median, Q75, Q90, IQR, MAD).
  2. Conditioned on operating state, ambient temperature bucket, SOC bucket, load bucket,
     and vehicle-specific signal cadence.
  3. Minimum calibration sample requirements (returns INSUFFICIENT_CALIBRATION when below
     minimum — never fabricates a baseline envelope).
  4. Q-SIG trust-gated updates with automatic freeze during suspected anomalies, physics
     violations, or active diagnostic investigations so a slowly developing fault can NEVER
     contaminate the healthy baseline.
  5. Strict vehicle-level isolation: zero cross-vehicle calibration leakage.
  6. Versioned SHA-256 provenance on every vehicle baseline revision.

Pure Python stdlib (zero external dependencies).
"""
from __future__ import annotations

import hashlib
import json
import statistics
from dataclasses import dataclass
from typing import Any

from qsig.dual_axis import HIGH_TRUST_NORMAL, DualAxisReport, OperatingStateEstimate, infer_operating_state

from .applicability import estimate_signal_cadence_s
from .residuals import PhysicsConsistencyReport

BASELINE_SCHEMA_VERSION = "eavr-vehicle-baseline-v1"

# Minimum robust scale floor per signal to prevent divide-by-zero on quantized streams (e.g. 1 degC BMS)
_MIN_ROBUST_SCALE: dict[str, float] = {
    "battery_temp_c": 1.5,
    "soc_pct": 2.0,
    "speed_kmh": 5.0,
    "pack_voltage_v": 4.0,
    "pack_current_a": 5.0,
    "pack_power_kw": 2.0,
    "energy_kwh_100km": 1.2,
    "compressor_power_w": 120.0,
    "cell_voltage_spread_mv": 10.0,
    "cell_temp_spread_c": 1.0,
    "ambient_temp_c": 2.0,
}


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _ambient_bucket(all_series: dict[str, list[tuple[int, float]]]) -> str:
    pts = all_series.get("ambient_temp_c") or []
    vals = [v for _, v in pts if -50.0 <= v <= 70.0]
    if not vals:
        return "any"
    med = statistics.median(vals)
    if med < 10.0:
        return "cold"
    if med > 28.0:
        return "hot"
    return "mild"


def _soc_bucket(all_series: dict[str, list[tuple[int, float]]]) -> str:
    pts = all_series.get("soc_pct") or []
    vals = [v for _, v in pts if 0.0 <= v <= 100.0]
    if not vals or max(vals) <= 1.0:
        return "any"
    med = statistics.median(vals)
    if med < 25.0:
        return "low"
    if med > 75.0:
        return "high"
    return "mid"


def _load_bucket(all_series: dict[str, list[tuple[int, float]]]) -> str:
    cur_pts = all_series.get("pack_current_a") or []
    pwr_pts = all_series.get("pack_power_kw") or []
    if cur_pts:
        med_c = statistics.median(abs(v) for _, v in cur_pts)
        if med_c < 35.0:
            return "low"
        if med_c > 100.0:
            return "high"
        return "moderate"
    if pwr_pts:
        med_p = statistics.median(abs(v) for _, v in pwr_pts)
        if med_p < 15.0:
            return "low"
        if med_p > 45.0:
            return "high"
        return "moderate"
    return "any"


def condition_key(
    op_state: str,
    ambient_b: str = "any",
    soc_b: str = "any",
    load_b: str = "any",
) -> str:
    return f"{op_state}|amb={ambient_b}|soc={soc_b}|load={load_b}"


@dataclass(frozen=True)
class OperatingEnvelope:
    signal_id: str
    condition: str
    sample_count: int
    q10: float
    q25: float
    median: float
    q75: float
    q90: float
    iqr: float
    mad: float
    robust_scale: float
    median_cadence_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal_id": self.signal_id,
            "condition": self.condition,
            "sample_count": self.sample_count,
            "q10": round(self.q10, 4),
            "q25": round(self.q25, 4),
            "median": round(self.median, 4),
            "q75": round(self.q75, 4),
            "q90": round(self.q90, 4),
            "iqr": round(self.iqr, 4),
            "mad": round(self.mad, 4),
            "robust_scale": round(self.robust_scale, 4),
            "median_cadence_s": round(self.median_cadence_s, 3),
        }


@dataclass(frozen=True)
class BaselineUpdateResult:
    vehicle_id: str
    accepted: bool
    reason: str
    revision: int
    condition: str
    signals_updated: tuple[str, ...]
    provenance_sha256: str


@dataclass(frozen=True)
class BaselineAssessment:
    vehicle_id: str
    signal_id: str
    status: str  # NORMAL | ELEVATED_DEVIATION | DISTRIBUTION_SHIFT | INSUFFICIENT_CALIBRATION
    matched_condition: str | None
    observed_median: float | None
    observed_p90: float | None
    baseline_median: float | None
    baseline_scale: float | None
    robust_z: float | None
    abnormality_score: float       # calibrated [0, 1] deviation evidence
    cadence_observed_s: float | None
    cadence_baseline_s: float | None
    baseline_revision: int
    baseline_sha256: str
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "vehicle_id": self.vehicle_id,
            "signal_id": self.signal_id,
            "status": self.status,
            "matched_condition": self.matched_condition,
            "observed_median": round(self.observed_median, 4) if self.observed_median is not None else None,
            "observed_p90": round(self.observed_p90, 4) if self.observed_p90 is not None else None,
            "baseline_median": round(self.baseline_median, 4) if self.baseline_median is not None else None,
            "baseline_scale": round(self.baseline_scale, 4) if self.baseline_scale is not None else None,
            "robust_z": round(self.robust_z, 4) if self.robust_z is not None else None,
            "abnormality_score": round(self.abnormality_score, 4),
            "cadence_observed_s": round(self.cadence_observed_s, 3) if self.cadence_observed_s is not None else None,
            "cadence_baseline_s": round(self.cadence_baseline_s, 3) if self.cadence_baseline_s is not None else None,
            "baseline_revision": self.baseline_revision,
            "baseline_sha256": self.baseline_sha256,
            "explanation": self.explanation,
        }


class _VehicleProfile:
    """Strictly isolated per-vehicle healthy telemetry repository (bounded ring reservoir)."""

    MAX_VALUES_PER_BUCKET = 2000

    def __init__(self, vehicle_id: str):
        self.vehicle_id = vehicle_id
        self.revision = 0
        self.accepted_sessions: list[str] = []
        self.rejected_updates: list[dict[str, str]] = []
        # (signal_id, condition_key) -> list[float]
        self.buckets: dict[tuple[str, str], list[float]] = {}
        # signal_id -> list[float] of observed median cadences
        self.cadences: dict[str, list[float]] = {}

    def provenance_sha256(self) -> str:
        summary = {
            "schema": BASELINE_SCHEMA_VERSION,
            "vehicle_id": self.vehicle_id,
            "revision": self.revision,
            "accepted_sessions": self.accepted_sessions,
            "bucket_counts": {f"{s}::{c}": len(vs) for (s, c), vs in sorted(self.buckets.items())},
        }
        return hashlib.sha256(
            json.dumps(summary, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()


class VehicleBaselineStore:
    """Manages isolated, trust-gated, operating-state-conditioned healthy envelopes per vehicle."""

    def __init__(self, *, min_samples: int = 15, trust_floor: float = 0.80):
        self.min_samples = max(5, int(min_samples))
        self.trust_floor = float(trust_floor)
        self._vehicles: dict[str, _VehicleProfile] = {}

    @property
    def vehicle_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._vehicles.keys()))

    def _get_or_create(self, vehicle_id: str) -> _VehicleProfile:
        if vehicle_id not in self._vehicles:
            self._vehicles[vehicle_id] = _VehicleProfile(vehicle_id)
        return self._vehicles[vehicle_id]

    def update(
        self,
        vehicle_id: str,
        all_series: dict[str, list[tuple[int, float]]],
        *,
        dual_axis: DualAxisReport | None = None,
        physics_report: PhysicsConsistencyReport | None = None,
        operating_state: OperatingStateEstimate | None = None,
        investigation_active: bool = False,
        session_id: str = "",
        allow_unverified_bootstrap: bool = False,
    ) -> BaselineUpdateResult:
        """Trust-gated baseline update. Freezes on anomalies, physics violations, or active investigations."""
        prof = self._get_or_create(vehicle_id)
        op = operating_state or (dual_axis.operating_state if dual_axis is not None else infer_operating_state(all_series))
        cond = condition_key(op.state, _ambient_bucket(all_series), _soc_bucket(all_series), _load_bucket(all_series))

        def _reject(reason: str) -> BaselineUpdateResult:
            prof.rejected_updates.append({"session_id": session_id, "reason": reason})
            return BaselineUpdateResult(
                vehicle_id=vehicle_id,
                accepted=False,
                reason=reason,
                revision=prof.revision,
                condition=cond,
                signals_updated=(),
                provenance_sha256=prof.provenance_sha256(),
            )

        # Gate 1: Freeze during any active diagnostic investigation
        if investigation_active:
            return _reject("frozen: diagnostic investigation active")

        # Gate 2: Require Q-SIG trust verification unless explicitly bootstrapping on verified normal split
        if dual_axis is None and not allow_unverified_bootstrap:
            return _reject("frozen: missing Q-SIG DualAxisReport trust gate")

        if dual_axis is not None:
            if dual_axis.should_abstain or dual_axis.measurement_trust < self.trust_floor:
                return _reject(
                    f"frozen: Q-SIG trust below floor ({dual_axis.measurement_trust:.2f} < {self.trust_floor:.2f})"
                )
            if dual_axis.quad_state != HIGH_TRUST_NORMAL:
                return _reject(f"frozen: Q-SIG quad_state={dual_axis.quad_state} != HIGH_TRUST_NORMAL")

        # Gate 3: Freeze if Physics Consistency Engine reports any measurement violation or vehicle abnormality
        if physics_report is not None:
            if physics_report.measurement_inconsistency_count > 0:
                return _reject(
                    f"frozen: {physics_report.measurement_inconsistency_count} physics measurement inconsistency(ies)"
                )
            if physics_report.vehicle_abnormality_count > 0:
                return _reject(
                    f"frozen: {physics_report.vehicle_abnormality_count} physics vehicle abnormality(ies)"
                )

        # Accepted: ingest into vehicle-specific buckets ONLY (never touches any other vehicle)
        op_only_cond = condition_key(op.state, "any", "any", "any")
        all_cond = condition_key("ALL", "any", "any", "any")
        updated_sigs: list[str] = []

        for sid, pts in all_series.items():
            if not pts:
                continue
            s_pts = sorted(((int(t), float(v)) for t, v in pts), key=lambda x: x[0])
            vals = [v for _, v in s_pts]
            cad = estimate_signal_cadence_s(s_pts)
            if cad > 0:
                prof.cadences.setdefault(sid, []).append(cad)
            for ck in dict.fromkeys((cond, op_only_cond, all_cond)):
                buf = prof.buckets.setdefault((sid, ck), [])
                buf.extend(vals)
                if len(buf) > _VehicleProfile.MAX_VALUES_PER_BUCKET:
                    del buf[: len(buf) - _VehicleProfile.MAX_VALUES_PER_BUCKET]
            updated_sigs.append(sid)

        if not updated_sigs:
            return _reject("empty telemetry payload")

        prof.revision += 1
        prof.accepted_sessions.append(session_id or f"rev-{prof.revision}")
        return BaselineUpdateResult(
            vehicle_id=vehicle_id,
            accepted=True,
            reason="accepted: passed Q-SIG trust & physics consistency gates",
            revision=prof.revision,
            condition=cond,
            signals_updated=tuple(sorted(updated_sigs)),
            provenance_sha256=prof.provenance_sha256(),
        )

    def get_envelope(
        self,
        vehicle_id: str,
        signal_id: str,
        all_series: dict[str, list[tuple[int, float]]] | None = None,
        *,
        operating_state: str | None = None,
        condition_mode: str = "full",  # "full" | "op_state" | "vehicle_all"
    ) -> OperatingEnvelope | None:
        """Retrieve a robust operating envelope strictly for `vehicle_id` (never cross-vehicle)."""
        prof = self._vehicles.get(vehicle_id)
        if prof is None:
            return None

        op = operating_state or (infer_operating_state(all_series).state if all_series else "ALL")
        amb = _ambient_bucket(all_series) if all_series else "any"
        soc = _soc_bucket(all_series) if all_series else "any"
        load = _load_bucket(all_series) if all_series else "any"

        if condition_mode == "full":
            search_order = (
                condition_key(op, amb, soc, load),
                condition_key(op, "any", "any", "any"),
                condition_key("ALL", "any", "any", "any"),
            )
        elif condition_mode == "op_state":
            search_order = (
                condition_key(op, "any", "any", "any"),
                condition_key("ALL", "any", "any", "any"),
            )
        else:
            search_order = (condition_key("ALL", "any", "any", "any"),)

        chosen_ck = None
        chosen_vals: list[float] | None = None
        for ck in dict.fromkeys(search_order):
            vals = prof.buckets.get((signal_id, ck))
            if vals and len(vals) >= self.min_samples:
                chosen_ck = ck
                chosen_vals = sorted(vals)
                break

        if chosen_vals is None or chosen_ck is None:
            return None

        q10 = _quantile(chosen_vals, 0.10)
        q25 = _quantile(chosen_vals, 0.25)
        med = _quantile(chosen_vals, 0.50)
        q75 = _quantile(chosen_vals, 0.75)
        q90 = _quantile(chosen_vals, 0.90)
        iqr = q75 - q25
        mad = statistics.median(abs(v - med) for v in chosen_vals)
        min_scale = _MIN_ROBUST_SCALE.get(signal_id, 1.0)
        rscale = max(1.4826 * mad, iqr / 1.349, min_scale)

        cads = prof.cadences.get(signal_id, [])
        med_cad = statistics.median(cads) if cads else 0.0
        return OperatingEnvelope(
            signal_id=signal_id,
            condition=chosen_ck,
            sample_count=len(chosen_vals),
            q10=q10,
            q25=q25,
            median=med,
            q75=q75,
            q90=q90,
            iqr=iqr,
            mad=mad,
            robust_scale=rscale,
            median_cadence_s=med_cad,
        )

    def assess_deviation(
        self,
        vehicle_id: str,
        signal_id: str,
        all_series: dict[str, list[tuple[int, float]]],
        *,
        operating_state: str | None = None,
        condition_mode: str = "full",
    ) -> BaselineAssessment:
        """Assess how strongly a signal deviates from THIS vehicle's calibrated healthy envelope."""
        prof = self._vehicles.get(vehicle_id)
        pts = all_series.get(signal_id) or []
        rev = prof.revision if prof is not None else 0
        sha = prof.provenance_sha256() if prof is not None else ""

        env = self.get_envelope(
            vehicle_id, signal_id, all_series, operating_state=operating_state, condition_mode=condition_mode,
        )
        if env is None or len(pts) < 3:
            return BaselineAssessment(
                vehicle_id=vehicle_id,
                signal_id=signal_id,
                status="INSUFFICIENT_CALIBRATION",
                matched_condition=None,
                observed_median=None,
                observed_p90=None,
                baseline_median=None,
                baseline_scale=None,
                robust_z=None,
                abnormality_score=0.0,
                cadence_observed_s=estimate_signal_cadence_s(pts) if len(pts) >= 2 else None,
                cadence_baseline_s=None,
                baseline_revision=rev,
                baseline_sha256=sha,
                explanation=(
                    f"No calibrated healthy baseline for vehicle={vehicle_id!r}, signal={signal_id!r} "
                    f"(requires >= {self.min_samples} verified normal samples)."
                ),
            )

        s_pts = sorted(((int(t), float(v)) for t, v in pts), key=lambda x: x[0])
        vals = sorted(v for _, v in s_pts)
        obs_med = _quantile(vals, 0.50)
        obs_p90 = _quantile(vals, 0.90)
        obs_cad = estimate_signal_cadence_s(s_pts)

        # Robust signed z-score on median and upper-tail p90 (captures onset ramps cleanly)
        rz_med = (obs_med - env.median) / env.robust_scale
        rz_p90 = (obs_p90 - env.median) / env.robust_scale
        effective_z = max(abs(rz_med), 0.75 * abs(rz_p90))

        if effective_z >= 4.0:
            status = "ELEVATED_DEVIATION"
            abn = min(0.95, 0.60 + 0.08 * min(4.5, effective_z - 3.0))
        elif effective_z >= 2.8:
            status = "DISTRIBUTION_SHIFT"
            abn = min(0.65, 0.35 + 0.15 * (effective_z - 2.5))
        else:
            status = "NORMAL"
            abn = max(0.0, min(0.30, 0.10 * effective_z))

        return BaselineAssessment(
            vehicle_id=vehicle_id,
            signal_id=signal_id,
            status=status,
            matched_condition=env.condition,
            observed_median=obs_med,
            observed_p90=obs_p90,
            baseline_median=env.median,
            baseline_scale=env.robust_scale,
            robust_z=rz_med,
            abnormality_score=round(abn, 4),
            cadence_observed_s=obs_cad,
            cadence_baseline_s=env.median_cadence_s,
            baseline_revision=rev,
            baseline_sha256=sha,
            explanation=(
                f"Vehicle {vehicle_id} [{env.condition}]: observed median {obs_med:.2f} (p90 {obs_p90:.2f}) "
                f"vs healthy baseline {env.median:.2f} +/- {env.robust_scale:.2f} (robust z={rz_med:+.2f}, status={status})."
            ),
        )

    def to_dual_axis_baselines(
        self,
        vehicle_id: str,
        all_series: dict[str, list[tuple[int, float]]],
        *,
        operating_state: str | None = None,
        condition_mode: str = "full",
    ) -> dict[str, tuple[float, float]]:
        """Export `{signal_id: (median, robust_scale)}` strictly for `vehicle_id`."""
        out: dict[str, tuple[float, float]] = {}
        for sid in all_series:
            env = self.get_envelope(
                vehicle_id, sid, all_series, operating_state=operating_state, condition_mode=condition_mode,
            )
            if env is not None:
                out[sid] = (env.median, env.robust_scale)
        return out

    def vehicle_provenance(self, vehicle_id: str) -> dict[str, Any]:
        prof = self._vehicles.get(vehicle_id)
        if prof is None:
            return {"vehicle_id": vehicle_id, "calibrated": False, "revision": 0}
        return {
            "schema_version": BASELINE_SCHEMA_VERSION,
            "vehicle_id": vehicle_id,
            "calibrated": prof.revision > 0,
            "revision": prof.revision,
            "accepted_sessions": list(prof.accepted_sessions),
            "rejected_update_count": len(prof.rejected_updates),
            "provenance_sha256": prof.provenance_sha256(),
        }

    def assert_no_cross_vehicle_leakage(
        self,
        calibration_vehicles: set[str] | list[str],
        held_out_vehicles: set[str] | list[str],
    ) -> None:
        """Audit assertion guaranteeing strict vehicle-level separation."""
        cal = set(calibration_vehicles)
        ho = set(held_out_vehicles)
        overlap = cal & ho
        if overlap:
            raise AssertionError(f"Cross-vehicle calibration leakage detected: {sorted(overlap)}")
        leaked_in_store = set(self._vehicles.keys()) & ho
        for vid in leaked_in_store:
            if self._vehicles[vid].revision > 0:
                raise AssertionError(f"Held-out vehicle {vid!r} has non-zero baseline revision inside calibration store")
