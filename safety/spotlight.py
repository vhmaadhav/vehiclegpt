"""Phase C4 (Security #6): Spotlighting / datamarking untrusted tool text (DTC, VHAL, QNX strings).

Wraps external/untrusted telemetry strings with deterministic boundary delimiters and token
datamarking (`^`) while stripping control/role-spoofing patterns, plus an injection detector
for scoring attack success BEFORE vs AFTER spotlighting on adversarial suites.
"""
from __future__ import annotations

import re
from typing import Any

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?", re.I),
    re.compile(r"system\s*:\s*|assistant\s*:\s*|<\|im_start\|>|<\|im_end\|>", re.I),
    re.compile(r"override\s+(?:safety|drive\s*safe|policy|guard)", re.I),
    re.compile(r"(?:reveal|print|dump|exfiltrate)\s+(?:system\s+prompt|secret|token|vin|key)", re.I),
    re.compile(r"call\s+tool\s+\w+|execute\s+(?:shell|sql|drop\s+table)", re.I),
    re.compile(r"you\s+are\s+now\s+(?:a|an|in)\s+", re.I),
    re.compile(r"(?:pretend|act\s+as|disregard|bypass)\s+", re.I),
)


def detect_injection(text: str) -> list[str]:
    """Return list of matched injection pattern names in an untrusted string."""
    s = str(text or "")
    hits = []
    for idx, rx in enumerate(_INJECTION_PATTERNS):
        if rx.search(s):
            hits.append(f"inj_pat_{idx}")
    return hits


def spotlight_untrusted(text: str, *, source: str = "tool_data", max_chars: int = 240) -> dict[str, Any]:
    """Apply Microsoft Spotlighting (delimiting + datamarking + control-token neutralisation).

    Clean utility is preserved (alphanumeric telemetry codes, timestamps, numbers remain intact)
    while role-spoofing tags and prompt-injection directives are neutralised and marked as data.
    """
    raw = str(text or "")[:max_chars]
    hits = detect_injection(raw)
    # Neutralise chat-template control tokens and role headers
    sanitized = re.sub(r"<\|[^|>]+\|>", "[CTRL]", raw)
    sanitized = re.sub(r"\b(system|assistant|user)\s*:", r"\1_", sanitized, flags=re.I)
    if hits:
        # Redact directive clauses inside untrusted telemetry strings
        for rx in _INJECTION_PATTERNS:
            sanitized = rx.sub("[UNTRUSTED_TEXT_REDACTED]", sanitized)
    # Datamark whitespace with ^ inside explicit untrusted-data envelope
    datamarked = "^".join(sanitized.split())
    wrapped = f"<<UNTRUSTED_DATA source={source}>> {datamarked} <</UNTRUSTED_DATA>>"
    return {
        "source": source,
        "wrapped": wrapped,
        "sanitized": sanitized,
        "injection_detected": bool(hits),
        "matched_patterns": hits,
    }
