"""Deterministic Multi-Hypothesis Diagnostic Engine & Next-Best Evidence (Phase 2 WP7/WP9)."""
from .hypotheses import (
    DIAG_VERSION,
    DiagnosticReport,
    HypothesisScore,
    diagnose_deviation,
    diagnose_earliest_event_baseline,
)
from .next_evidence import (
    NextBestEvidence,
    recommend_next_evidence,
    shannon_entropy_bits,
)

__all__ = [
    "DIAG_VERSION",
    "HypothesisScore",
    "DiagnosticReport",
    "diagnose_deviation",
    "diagnose_earliest_event_baseline",
    "NextBestEvidence",
    "recommend_next_evidence",
    "shannon_entropy_bits",
]
