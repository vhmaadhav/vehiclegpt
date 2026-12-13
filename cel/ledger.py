"""Typed Claim-Evidence Ledger (CEL) schema and builder (WP3)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EvidenceRecord:
    claim_id: str
    vehicle_id: str | None
    time_interval: dict[str, Any]
    supporting_signals: tuple[str, ...]
    source_dataset: tuple[dict[str, Any], ...]
    units: str | None
    calculation_method: str
    result: Any
    assumptions: tuple[str, ...]
    uncertainty: dict[str, Any]
    verification_status: str  # "verified" | "abstained" | "rejected"
    qsig_decision: str | None = None
    qsig_reliability: float | None = None
    sha256_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "vehicle_id": self.vehicle_id,
            "time_interval": dict(self.time_interval),
            "supporting_signals": list(self.supporting_signals),
            "source_dataset": [dict(s) for s in self.source_dataset],
            "units": self.units,
            "calculation_method": self.calculation_method,
            "result": self.result,
            "assumptions": list(self.assumptions),
            "uncertainty": dict(self.uncertainty),
            "verification_status": self.verification_status,
            "qsig_decision": self.qsig_decision,
            "qsig_reliability": self.qsig_reliability,
            "sha256_digest": self.sha256_digest,
        }


def _canonical_digest(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_evidence_record(
    env: dict[str, Any],
    *,
    qsig_report: Any | None = None,
    physics_report: Any | None = None,
    baseline_provenance: dict[str, Any] | None = None,
    security_event: Any | None = None,
    assumptions: tuple[str, ...] = (),
) -> EvidenceRecord:
    """Build a corruption-evident Claim-Evidence Ledger record from a deterministic tool envelope.

    The SHA-256 hash is an integrity check against accidental modification, not authentication.
    """
    status = env.get("status", "unsupported")
    qsig_dec = getattr(qsig_report, "decision", None) if qsig_report is not None else None
    qsig_rel = round(float(qsig_report.overall_reliability), 4) if qsig_report is not None else None
    sec_blocks = bool(getattr(security_event, "blocks_telemetry_trust", False)) if security_event is not None else False

    if status in ("ok", "partial_coverage") and qsig_dec != "abstain" and not sec_blocks:
        ver_status = "verified"
    else:
        ver_status = "abstained"

    supporting: list[str] = []
    if env.get("signal_id"):
        supporting.append(str(env["signal_id"]))
    if env.get("event_id"):
        supporting.append(str(env["event_id"]))
    if qsig_report is not None:
        for sid in getattr(qsig_report, "subgraph_signals", ()):
            if sid not in supporting:
                supporting.append(sid)

    sources = tuple(
        {
            "id": s.get("id"),
            "kind": s.get("kind"),
            "name": s.get("name"),
            "licence": s.get("licence"),
            "revision": s.get("revision"),
            "sha256": s.get("sha256"),
        }
        for s in env.get("sources", [])
    )

    time_interval = {
        "requested": env.get("requested"),
        "covered": env.get("covered"),
        "coverage": env.get("coverage", 0.0),
        "covered_seconds": env.get("covered_seconds", 0),
    }

    auto_assumptions = list(assumptions)
    kinds = {s.get("kind") for s in env.get("sources", [])}
    if "synthetic" in kinds and "recorded" not in kinds:
        auto_assumptions.append("derived from synthetic telemetry samples only")
    elif "recorded" in kinds:
        auto_assumptions.append("derived from recorded CAN drive windows only")
    if status == "partial_coverage":
        auto_assumptions.append(f"partial window coverage ({env.get('coverage', 0.0) * 100:.2f}%)")
    if env.get("tool") == "trip_summary":
        auto_assumptions.append("trip segmentation uses speed profile only (no map/road class)")
    if env.get("tool") == "explain_change":
        auto_assumptions.append("linear OLS decomposition over trip-level covariates; residual reported explicitly")

    val = env.get("value")
    ci95 = None
    if isinstance(val, dict) and isinstance(val.get("factors"), list):
        ci95 = {f["key"]: f.get("ci95_km") for f in val["factors"] if "key" in f}

    uncertainty: dict[str, Any] = {
        "sample_count": int(env.get("count", 0)),
        "count_kind": env.get("count_kind", "samples"),
        "coverage_fraction": float(env.get("coverage", 0.0)),
        "ci95": ci95,
        "qsig_reliability": qsig_rel,
    }
    if physics_report is not None:
        uncertainty["physics_consistency"] = {
            "version": getattr(physics_report, "version", None),
            "applicable_count": getattr(physics_report, "applicable_count", 0),
            "indeterminate_count": getattr(physics_report, "indeterminate_count", 0),
            "measurement_inconsistency_count": getattr(physics_report, "measurement_inconsistency_count", 0),
            "vehicle_abnormality_count": getattr(physics_report, "vehicle_abnormality_count", 0),
            "provenance_sha256": getattr(physics_report, "provenance_sha256", ""),
        }
        auto_assumptions.append(
            f"physics consistency evaluated ({getattr(physics_report, 'applicable_count', 0)} applicable, "
            f"{getattr(physics_report, 'indeterminate_count', 0)} indeterminate)"
        )
    if baseline_provenance is not None:
        uncertainty["vehicle_baseline"] = dict(baseline_provenance)
    if security_event is not None:
        sec_info = {
            "version": getattr(security_event, "version", None),
            "verdict": getattr(security_event, "verdict", None),
            "freshness_status": getattr(security_event, "freshness_status", None),
            "epistemic_level": getattr(security_event, "epistemic_level", None),
            "blocks_telemetry_trust": bool(getattr(security_event, "blocks_telemetry_trust", False)),
            "affected_buses": list(getattr(security_event, "affected_buses", ())),
            "chain_index": int(getattr(security_event, "chain_index", 0) or 0),
            "prev_event_sha256": getattr(security_event, "prev_event_sha256", ""),
            "provenance_sha256": getattr(security_event, "provenance_sha256", ""),
        }
        uncertainty["can_security"] = sec_info
        auto_assumptions.append(
            f"CAN integrity checked ({sec_info['verdict']} / {sec_info['freshness_status']} [{sec_info['epistemic_level']}])"
        )

    core = {
        "vehicle_id": env.get("vehicle_id"),
        "time_interval": time_interval,
        "supporting_signals": supporting,
        "source_dataset": list(sources),
        "units": env.get("unit"),
        "calculation_method": env.get("sql_template") or env.get("aggregation") or "refusal",
        "result": val,
        "assumptions": auto_assumptions,
        "uncertainty": uncertainty,
        "verification_status": ver_status,
        "qsig_decision": qsig_dec,
        "qsig_reliability": qsig_rel,
    }
    digest = _canonical_digest(core)
    claim_id = f"CLM-{digest[:12]}"

    return EvidenceRecord(
        claim_id=claim_id,
        vehicle_id=env.get("vehicle_id"),
        time_interval=time_interval,
        supporting_signals=tuple(supporting),
        source_dataset=sources,
        units=env.get("unit"),
        calculation_method=core["calculation_method"],
        result=val,
        assumptions=tuple(auto_assumptions),
        uncertainty=uncertainty,
        verification_status=ver_status,
        qsig_decision=qsig_dec,
        qsig_reliability=qsig_rel,
        sha256_digest=digest,
    )
