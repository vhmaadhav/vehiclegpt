"""VehicleGPT custom CAR-bench agent (WF1): GBNF + deterministic verifier + capability-grounding gate."""

from .verifier import (
    CARBENCH_CANONICAL_TOOLS,
    CapabilityReport,
    VerificationOutcome,
    build_action_json_schema,
    detect_missing_capabilities,
    filter_tools_for_turn,
    sanitize_tts_text,
    verify_and_repair_tool_calls,
)

__all__ = [
    "CARBENCH_CANONICAL_TOOLS",
    "CapabilityReport",
    "VerificationOutcome",
    "build_action_json_schema",
    "detect_missing_capabilities",
    "filter_tools_for_turn",
    "sanitize_tts_text",
    "verify_and_repair_tool_calls",
]
