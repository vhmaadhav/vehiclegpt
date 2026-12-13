"""Phase C6 (Feature F8): Validation log triage with scenario tags and run-to-run diff."""
from __future__ import annotations

from typing import Any


def diff_eval_runs(run_a: dict[str, Any], run_b: dict[str, Any], *, pass_idx: int = 0) -> dict[str, Any]:
    """Compare two VehicleGPT eval JSON runs per slice and highlight regressions/improvements."""
    pa = (run_a.get("passes") or [{}])[pass_idx]
    pb = (run_b.get("passes") or [{}])[pass_idx]
    sa = pa.get("by_slice") or {}
    sb = pb.get("by_slice") or {}
    slices = sorted(set(sa) | set(sb))
    per_slice = {}
    regressions = []
    improvements = []
    for sl in slices:
        va = float((sa.get(sl) or {}).get("call_exact", 0.0))
        vb = float((sb.get(sl) or {}).get("call_exact", 0.0))
        delta = round(vb - va, 4)
        per_slice[sl] = {"run_a_call": va, "run_b_call": vb, "delta": delta}
        if delta < -0.001:
            regressions.append({"slice": sl, "delta": delta})
        elif delta > 0.001:
            improvements.append({"slice": sl, "delta": delta})
    return {
        "feature": "F8_log_triage_diff",
        "model_a": run_a.get("model_name"),
        "model_b": run_b.get("model_name"),
        "overall_a": pa.get("call_exact"),
        "overall_b": pb.get("call_exact"),
        "overall_delta": round(float(pb.get("call_exact") or 0.0) - float(pa.get("call_exact") or 0.0), 4),
        "per_slice": per_slice,
        "regressions": regressions,
        "improvements": improvements,
    }
