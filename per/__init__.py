"""PER: Progressive Evidence Retrieval (Phase 2 WP3, pure Python stdlib)."""
from .retriever import (
    PER_MODES,
    PER_VERSION,
    EvidenceTier,
    PERResult,
    RetrievalCost,
    retrieve_progressive_evidence,
)

__all__ = [
    "PER_VERSION",
    "PER_MODES",
    "EvidenceTier",
    "RetrievalCost",
    "PERResult",
    "retrieve_progressive_evidence",
]
