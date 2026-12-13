"""Comparison baselines for Q-SIG ablation (Section 4 of Master Plan).

All 5 methods expose an identical evaluation interface:
  1. simple_range_rules      — static physical min/max bounds only
  2. statistical_anomaly     — univariate MAD/z-score outlier check only
  3. generic_kg              — static ontology existence check (no dynamic telemetry quality)
  4. non_query_conditioned   — uniform average of z_i across ALL vehicle signals (ignores q & G_q)
  5. qsig_full               — query-conditioned r_i(q) = g(z_i, q, G_q)
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass

from .graph import SignalGraph, build_default_graph
from .quality import assess_query_integrity, compute_signal_quality

BASELINE_METHODS: tuple[str, ...] = (
    "simple_range_rules",
    "statistical_anomaly",
    "generic_kg",
    "non_query_conditioned",
    "qsig_full",
)


@dataclass(frozen=True)
class BaselineDecision:
    method: str
    reliability_score: float
    flagged_corrupt: bool
    decision: str  # "sufficient" | "corroborate" | "abstain"
    reasons: tuple[str, ...]


def evaluate_method(
    method: str,
    query_tool: str,
    target_signals: list[str] | tuple[str, ...],
    all_series: dict[str, list[tuple[int, float]]],
    window_start: int,
    window_end: int,
    *,
    graph: SignalGraph | None = None,
) -> BaselineDecision:
    g = graph or build_default_graph()

    if method == "simple_range_rules":
        worst = 1.0
        reasons: list[str] = []
        for sid in target_signals:
            node = g.nodes.get(sid)
            pts = all_series.get(sid, [])
            if not node or not pts:
                worst = 0.0
                reasons.append(f"{sid}: empty")
                continue
            vals = [v for _, v in pts]
            oob = sum(1 for v in vals if not (node.min_val <= v <= node.max_val))
            frac_ok = 1.0 - (oob / len(vals))
            if oob > 0:
                reasons.append(f"{sid}: {oob}/{len(vals)} out of bounds")
            worst = min(worst, frac_ok)
        flagged = worst < 0.99
        return BaselineDecision(
            method=method,
            reliability_score=round(worst, 4),
            flagged_corrupt=flagged,
            decision="abstain" if flagged else "sufficient",
            reasons=tuple(reasons),
        )

    if method == "statistical_anomaly":
        worst = 1.0
        reasons = []
        for sid in target_signals:
            pts = all_series.get(sid, [])
            if len(pts) < 5:
                continue
            vals = [v for _, v in pts]
            med = statistics.median(vals)
            mad = statistics.median(abs(v - med) for v in vals)
            scale = max(1.4826 * mad, 1e-3)
            outliers = sum(1 for v in vals if abs(v - med) / scale > 5.0)
            score = max(0.0, 1.0 - 0.35 * outliers) if outliers > 0 else 1.0
            if outliers > 0:
                reasons.append(f"{sid}: {outliers} MAD outlier(s)")
            worst = min(worst, score)
        flagged = worst < 0.70
        return BaselineDecision(
            method=method,
            reliability_score=round(worst, 4),
            flagged_corrupt=flagged,
            decision="abstain" if flagged else "sufficient",
            reasons=tuple(reasons),
        )

    if method == "generic_kg":
        # Static ontology check: verifies nodes and expected edges exist in schema, ignores runtime faults
        reasons = []
        ok = True
        for sid in target_signals:
            if sid not in g.nodes or not all_series.get(sid):
                ok = False
                reasons.append(f"{sid}: missing from ontology or stream")
        score = 0.92 if ok else 0.0
        return BaselineDecision(
            method=method,
            reliability_score=score,
            flagged_corrupt=not ok,
            decision="sufficient" if ok else "abstain",
            reasons=tuple(reasons),
        )

    if method == "non_query_conditioned":
        # Scores ALL available vehicle signals with uniform weights, ignoring which signal q asks about
        avail_sids = [s for s in all_series if s in g.nodes and all_series[s]]
        full_sub = g.extract_query_subgraph("default", avail_sids, available_signals=set(avail_sids))
        worst = 1.0
        reasons = []
        for sid in avail_sids:
            q_s = compute_signal_quality(g.nodes[sid], "default", full_sub, all_series, window_start, window_end)
            unif = sum(q_s.vector) / 6.0
            # Mild min-blend without query-specific critical gating
            sc = min(unif, 0.65 * unif + 0.35 * min(q_s.vector))
            if sc < worst:
                worst = sc
            if sc < 0.78:
                reasons.extend(q_s.reasons)
        flagged = worst < 0.78
        return BaselineDecision(
            method=method,
            reliability_score=round(worst, 4),
            flagged_corrupt=flagged,
            decision="abstain" if flagged else "sufficient",
            reasons=tuple(dict.fromkeys(reasons)),
        )

    if method == "qsig_full":
        rep = assess_query_integrity(query_tool, target_signals, all_series, window_start, window_end, graph=g)
        flagged = rep.decision == "abstain"
        return BaselineDecision(
            method=method,
            reliability_score=round(rep.overall_reliability, 4),
            flagged_corrupt=flagged,
            decision=rep.decision,
            reasons=rep.reasons,
        )

    raise ValueError(f"unknown method {method!r}")
