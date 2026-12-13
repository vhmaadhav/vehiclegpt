"""Pure-Python VSS-grounded semantic signal retriever.

Ranks catalogue signals against natural driver phrasings using COVESA VSS paths,
descriptions, TF-IDF n-grams, and explicit domain contrast cues (e.g., separating
``soc_pct`` = charge/battery level from ``battery_temp_c`` = thermal/degrees).
Zero external dependencies; runs in <0.3 ms per query.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from . import catalogue as cat

_TOKEN_RX = re.compile(r"[a-z0-9_]+")

# Domain-grounded signal concepts derived from COVESA VSS & fleet semantics.
_SIGNAL_DOCS: dict[str, tuple[str, ...]] = {
    "soc_pct": (
        "state of charge", "soc", "soc_pct", "battery level", "charge level",
        "remaining charge", "battery percent", "battery percentage", "how full",
        "charge left", "juice", "battery state", "traction battery charge",
    ),
    "battery_temp_c": (
        "battery temperature", "pack temperature", "battery temp", "battery_temp_c",
        "pack temp", "pack heat", "cell temperature", "thermal", "how hot",
        "temperature of the battery", "degrees celsius", "pack warmth", "running hot",
    ),
    "energy_kwh_100km": (
        "energy consumption", "energy usage", "energy use", "energy_kwh_100km",
        "energy efficiency", "kwh per 100 km", "kwh", "power consumption",
        "energy drain", "electricity used", "watt hours per km",
    ),
    "range_km": (
        "driving range", "estimated range", "remaining range", "range_km", "range",
        "how far", "how far can i drive", "distance left", "kilometers left",
        "km remaining", "range estimate",
    ),
    "speed_kmh": (
        "vehicle speed", "average speed", "driving speed", "speed_kmh", "speed",
        "how fast", "velocity", "cruising speed", "kilometers per hour", "km/h",
    ),
    "compressor_power_w": (
        "compressor power", "electric compressor", "ac compressor", "compressor",
        "compressor_power_w", "compressor watts", "air conditioning compressor",
    ),
}


def _featurize(text: str) -> list[str]:
    low = text.lower().strip()
    words = _TOKEN_RX.findall(low)
    feats = list(words)
    feats.extend(f"{a}_{b}" for a, b in zip(words, words[1:]))
    padded = f"^{low}$"
    for n in (3, 4, 5):
        if len(padded) >= n:
            feats.extend(f"c{n}:{padded[i:i + n]}" for i in range(len(padded) - n + 1))
    return feats


class SignalRetriever:
    """Rank catalogue signals using VSS metadata + domain cue TF-IDF similarity."""

    def __init__(self):
        self.signal_ids = [s.signal_id for s in cat.SIGNALS]
        docs: dict[str, list[str]] = {}
        df: Counter[str] = Counter()
        for sig in cat.SIGNALS:
            parts = [
                sig.signal_id,
                sig.vss_path.replace(".", " "),
                sig.label,
                sig.description,
                sig.unit,
                *sig.phrases,
                *_SIGNAL_DOCS.get(sig.signal_id, ()),
            ]
            toks = _featurize(" ".join(parts))
            docs[sig.signal_id] = toks
            for tok in set(toks):
                df[tok] += 1

        n_docs = len(self.signal_ids)
        self.idf = {tok: math.log((1.0 + n_docs) / (1.0 + cnt)) + 1.0 for tok, cnt in df.items()}
        self.doc_vecs = {sid: self._vec(toks) for sid, toks in docs.items()}

    def _vec(self, toks: list[str]) -> dict[str, float]:
        counts = Counter(toks)
        v: dict[str, float] = {}
        norm_sq = 0.0
        for tok, c in counts.items():
            idf = self.idf.get(tok)
            if idf is not None:
                w = (1.0 + math.log(c)) * idf
                v[tok] = w
                norm_sq += w * w
        if norm_sq > 0.0:
            inv = 1.0 / math.sqrt(norm_sq)
            for k in v:
                v[k] *= inv
        return v

    @staticmethod
    def _dot(a: dict[str, float], b: dict[str, float]) -> float:
        if len(a) > len(b):
            a, b = b, a
        return sum(val * b[k] for k, val in a.items() if k in b)

    def rank(self, question: str, allowed_signals: tuple[str, ...] | list[str] | None = None) -> list[tuple[str, float]]:
        q_low = (question or "").lower()
        q_vec = self._vec(_featurize(q_low))
        allowed = set(allowed_signals) if allowed_signals is not None else set(self.signal_ids)
        scored: list[tuple[str, float]] = []
        for sid in self.signal_ids:
            if sid not in allowed:
                continue
            score = self._dot(q_vec, self.doc_vecs[sid])
            # Exact token / phrase boosts for high-precision grounding
            if re.search(rf"\b{re.escape(sid)}\b", q_low):
                score += 1.0
            for phrase in _SIGNAL_DOCS.get(sid, ()):
                if len(phrase) >= 3 and re.search(rf"\b{re.escape(phrase)}\b", q_low):
                    score += 0.35 if " " in phrase else 0.18
            scored.append((sid, round(score, 4)))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored

    def top_k(self, question: str, allowed_signals: tuple[str, ...] | list[str] | None = None, k: int = 2) -> list[str]:
        ranked = self.rank(question, allowed_signals)
        return [sid for sid, _ in ranked[:k]]


_DEFAULT_RETRIEVER: SignalRetriever | None = None


def get_retriever() -> SignalRetriever:
    global _DEFAULT_RETRIEVER
    if _DEFAULT_RETRIEVER is None:
        _DEFAULT_RETRIEVER = SignalRetriever()
    return _DEFAULT_RETRIEVER
