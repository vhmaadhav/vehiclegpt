"""Typed Cyber-Physical Incident, Evidence Lineage & Evidence Graph Schemas (M7 WP2.1–WP2.4).

Architectural invariant (non-negotiable):
  NEVER collapse measurement trust, cyber integrity, physical abnormality, and
  diagnostic hypothesis support into a single scalar confidence score. Each answers
  a distinct scientific question and is preserved separately in `InvestigationAxes`.

Pure Python stdlib (zero external dependencies).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

CPI_VERSION = "cpi-v1.0"

# Top-level incident classifications
INCIDENT_NORMAL = "NORMAL"
INCIDENT_CYBER_ONLY = "CYBER_COMPROMISE_ONLY"
INCIDENT_PHYSICAL_ONLY = "PHYSICAL_FAULT_ONLY"
INCIDENT_CONCURRENT = "CONCURRENT_CYBER_AND_PHYSICAL"
INCIDENT_INDETERMINATE = "INDETERMINATE"

# Cyber channel integrity axis states
CYBER_TRUSTED_CRYPTO = "TRUSTED_CRYPTO"
CYBER_UNVERIFIABLE_CLEAN = "UNVERIFIABLE_CLEAN"
CYBER_SUSPECTED_COMPROMISE = "SUSPECTED_COMPROMISE"
CYBER_CRYPTO_FAILED = "CRYPTO_FAILED"
CYBER_NOT_EVALUATED = "NOT_EVALUATED"

# Evidence node domains & trust statuses
DOMAIN_CANSEC = "CANSEC"
DOMAIN_PHYSICS = "PHYSICS"
DOMAIN_QSIG = "QSIG"
DOMAIN_DIAG = "DIAG"
DOMAIN_CEL = "CEL"

TRUST_TRUSTED = "TRUSTED"
TRUST_COMPROMISED = "COMPROMISED"
TRUST_UNVERIFIABLE = "UNVERIFIABLE"
TRUST_INDETERMINATE = "INDETERMINATE"

# Evidence graph edge relations
EDGE_SUPPORTS = "SUPPORTS"
EDGE_CONTRADICTS = "CONTRADICTS"
EDGE_DEPENDS_ON = "DEPENDS_ON"
EDGE_COMPROMISES = "COMPROMISES"
EDGE_CORROBORATES_INDEPENDENTLY = "CORROBORATES_INDEPENDENTLY"


def canonical_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class InvestigationAxes:
    """Four strictly separated epistemic axes — never collapsed into one scalar."""

    measurement_trust: float              # Axis 1: Target measurement reliability in [0, 1]
    cyber_integrity_status: str           # Axis 2: Communication channel trustworthiness
    cyber_confidence: float               # Confidence of cyber anomaly finding in [0, 1]
    physical_abnormality: float           # Axis 3: Physical vehicle-state abnormality in [0, 1]
    independent_physical_abnormality: float  # Physical abnormality from NON-compromised channels only
    diagnostic_support: float             # Axis 4: Support for top ranked hypothesis in [0, 1]

    def to_dict(self) -> dict[str, Any]:
        return {
            "measurement_trust": round(float(self.measurement_trust), 4),
            "cyber_integrity_status": self.cyber_integrity_status,
            "cyber_confidence": round(float(self.cyber_confidence), 4),
            "physical_abnormality": round(float(self.physical_abnormality), 4),
            "independent_physical_abnormality": round(float(self.independent_physical_abnormality), 4),
            "diagnostic_support": round(float(self.diagnostic_support), 4),
        }


@dataclass(frozen=True)
class EvidenceNode:
    """Single traceable observation contributing to a CyberPhysicalIncident."""

    node_id: str
    domain: str               # CANSEC | PHYSICS | QSIG | DIAG | CEL
    channel: str              # e.g. "C-CAN:0x220", "battery_temp_c", "cell_voltage_spread_mv"
    summary: str
    trust_status: str         # TRUSTED | COMPROMISED | UNVERIFIABLE | INDETERMINATE
    timestamp_start: float
    timestamp_end: float
    value: Any = None
    provenance_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "domain": self.domain,
            "channel": self.channel,
            "summary": self.summary,
            "trust_status": self.trust_status,
            "timestamp_start": round(float(self.timestamp_start), 4),
            "timestamp_end": round(float(self.timestamp_end), 4),
            "value": self.value,
            "provenance_sha256": self.provenance_sha256,
        }


@dataclass(frozen=True)
class EvidenceEdge:
    """Directed epistemic relation between evidence nodes or hypotheses."""

    source_id: str
    target_id: str
    relation: str  # SUPPORTS | CONTRADICTS | DEPENDS_ON | COMPROMISES | CORROBORATES_INDEPENDENTLY
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "relation": self.relation,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class EvidenceGraph:
    """Auditable DAG of observations, channel compromises, and hypothesis links."""

    nodes: tuple[EvidenceNode, ...]
    edges: tuple[EvidenceEdge, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
        }


@dataclass(frozen=True)
class TemporalCorrelation:
    """Cross-domain temporal alignment between a cyber event and physical onset."""

    event_a: str
    event_b: str
    ts_a: float
    ts_b: float
    delta_s: float
    relation: str  # A_PRECEDES_B | CONCURRENT | B_PRECEDES_A | TELEMETRY_MASKED_DURING_ONSET
    interpretation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_a": self.event_a,
            "event_b": self.event_b,
            "ts_a": round(float(self.ts_a), 3),
            "ts_b": round(float(self.ts_b), 3),
            "delta_s": round(float(self.delta_s), 3),
            "relation": self.relation,
            "interpretation": self.interpretation,
        }


@dataclass(frozen=True)
class IncidentHypothesis:
    """Ranked diagnostic hypothesis with explicit supporting & contradicting node IDs."""

    hypothesis_id: str
    title: str
    category: str  # PHYSICAL | CYBER | CONCURRENT | NORMAL | INDETERMINATE
    support: float
    supporting_node_ids: tuple[str, ...]
    contradicting_node_ids: tuple[str, ...]
    missing_evidence: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "title": self.title,
            "category": self.category,
            "support": round(float(self.support), 4),
            "supporting_node_ids": list(self.supporting_node_ids),
            "contradicting_node_ids": list(self.contradicting_node_ids),
            "missing_evidence": list(self.missing_evidence),
        }


@dataclass(frozen=True)
class InspectionRecommendation:
    """Actionable next-best physical or diagnostic inspection recommendation."""

    priority: int
    target_component: str
    action: str
    rationale: str
    distinguishes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "priority": int(self.priority),
            "target_component": self.target_component,
            "action": self.action,
            "rationale": self.rationale,
            "distinguishes": list(self.distinguishes),
        }


@dataclass(frozen=True)
class CyberPhysicalIncident:
    """Unified cyber-physical investigation record (M7 WP2) with a SHA-256 integrity check.

    The provenance hash is an unkeyed SHA-256 digest. It detects corruption and accidental
    modification only; it is not authentication and does not resist an adversary who can
    recompute the hash.
    """

    incident_id: str
    version: str
    vehicle_id: str
    target_signal: str
    operating_state: str
    incident_class: str
    axes: InvestigationAxes
    compromised_channels: tuple[str, ...]
    trustworthy_channels: tuple[str, ...]
    temporal_correlations: tuple[TemporalCorrelation, ...]
    evidence_graph: EvidenceGraph
    ranked_hypotheses: tuple[IncidentHypothesis, ...]
    next_best_evidence: tuple[InspectionRecommendation, ...]
    cel_verification_status: str
    cel_verification_passed: bool
    cel_violations: tuple[str, ...]
    cel_claim_id: str
    spoken_summary: str
    ablation_config: dict[str, bool]
    provenance_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "version": self.version,
            "vehicle_id": self.vehicle_id,
            "target_signal": self.target_signal,
            "operating_state": self.operating_state,
            "incident_class": self.incident_class,
            "axes": self.axes.to_dict(),
            "compromised_channels": list(self.compromised_channels),
            "trustworthy_channels": list(self.trustworthy_channels),
            "temporal_correlations": [t.to_dict() for t in self.temporal_correlations],
            "evidence_graph": self.evidence_graph.to_dict(),
            "ranked_hypotheses": [h.to_dict() for h in self.ranked_hypotheses],
            "next_best_evidence": [r.to_dict() for r in self.next_best_evidence],
            "cel_verification_status": self.cel_verification_status,
            "cel_verification_passed": bool(self.cel_verification_passed),
            "cel_violations": list(self.cel_violations),
            "cel_claim_id": self.cel_claim_id,
            "spoken_summary": self.spoken_summary,
            "ablation_config": dict(self.ablation_config),
            "provenance_sha256": self.provenance_sha256,
        }


def verify_incident_provenance(incident: CyberPhysicalIncident | dict[str, Any]) -> tuple[bool, str]:
    """Verify the unkeyed SHA-256 integrity hash (corruption detection, not authentication)."""
    d = incident.to_dict() if hasattr(incident, "to_dict") else dict(incident)
    stored = str(d.get("provenance_sha256", ""))
    core = {k: v for k, v in d.items() if k != "provenance_sha256"}
    computed = canonical_sha256(core)
    if stored != computed:
        return False, f"provenance_sha256 mismatch: stored={stored[:12]} computed={computed[:12]}"
    return True, f"verified CyberPhysicalIncident {d.get('incident_id')} ({stored[:12]})"
