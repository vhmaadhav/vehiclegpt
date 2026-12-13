"""CEL: Claim-Evidence Ledger and Independent Deterministic Claim Verifier (WP3)."""
from .ledger import EvidenceRecord, build_evidence_record
from .verifier import VerificationReport, verify_claim

__all__ = [
    "EvidenceRecord",
    "build_evidence_record",
    "VerificationReport",
    "verify_claim",
]
