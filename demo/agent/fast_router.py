"""The shipped 4-layer safety stack for Qwen3-0.6B-v4.1-Q4_0, as the demo's fast path.

Layers (reference: ``bench/eval_v4_1_cert_pi5.py``, certified on live Pi 5 hardware):
  L0  grammar-constrained CALL with the six ABSTAIN/CLARIFY lines (``fast_call.build_fast_gbnf(abstain=True)``)
  L1  split-conformal margin gate: an answer whose minimum top1-top2 token logprob margin is below tau
      becomes a clarification (``min_token_margin``, ``conformal_tau``)
  L2  typed preconditions before any SQL (``typed_precondition``, mirrors ``apply_typed_preconditions``)
  L3  calibrated CPU fast path: ``CalibratedFastRouter`` answers routine queries without the LLM
      (``FastRouter`` and ``l3_bypass``, mirrors ``_apply_l3_router``)

Shipped constants come from ``results/v4_prod/pi5_q4_v4_1_cert616.json``; the Pi 5 numbers are not
re-measured here. ``bench.calibrated_fast_router`` is imported lazily: it imports ``demo.pipeline``, which
imports this module.
"""
from __future__ import annotations

import datetime as dt
import math
import os
from typing import Any, Sequence

from demo import tools as demo_tools
from demo.agent import fast_call as fc
from demo.agent import normalise as norm_mod
from demo.agent import outcome as oc

CERT_JSON = "results/v4_prod/pi5_q4_v4_1_cert616.json"

# router_calibration_dev in CERT_JSON (calibrate_on_dev on dev_clean, n=328: 65 bypassed, 0 wrong accepts)
ROUTER_MIN_CONFIDENCE = 0.35
ROUTER_MIN_MARGIN = 0.05
ROUTER_MIN_RAW_SCORE = 0.15
# conformal_calibration_dev.threshold in CERT_JSON (target_risk 0.05, calibrated on dev_clean)
CONFORMAL_TAU = 0.140166

# bench.train.v4_reward_oracle.REF_DAY, the reference day of the certification (parity test pins it)
REF_DAY = dt.date(2026, 10, 21)


def router_enabled() -> bool:
    """VGPT_FAST_ROUTER (default 1). ``0`` sends every fast-path question to the LLM."""
    return os.environ.get("VGPT_FAST_ROUTER", "1").strip() != "0"


def conformal_tau() -> float:
    """VGPT_CLARIFY_MARGIN (default the certified tau). ``0`` disables the L1 margin gate."""
    raw = os.environ.get("VGPT_CLARIFY_MARGIN")
    if raw is None or raw.strip() == "":
        return CONFORMAL_TAU
    return float(raw)


def min_token_margin(completion_probs: Sequence[dict[str, Any]] | None) -> float | None:
    """Minimum top1-vs-top2 logprob margin over the generated tokens.

    Same semantics as ``bench.eval_v4_pi5_q4.extract_min_token_margin``: a ``top_logprobs`` entry is read
    first, a ``probs`` entry (probabilities, converted with log) otherwise; each margin is clipped at 0;
    the minimum is rounded to 6 places. None when no token carries two candidates.
    """
    if not isinstance(completion_probs, list) or not completion_probs:
        return None
    margins: list[float] = []
    for item in completion_probs:
        if not isinstance(item, dict):
            continue
        top = item.get("top_logprobs")
        if isinstance(top, list) and len(top) >= 2:
            l1 = float(top[0].get("logprob", 0.0))
            l2 = float(top[1].get("logprob", -30.0))
            margins.append(max(0.0, l1 - l2))
            continue
        p_entries = item.get("probs")
        if isinstance(p_entries, list) and len(p_entries) >= 2:
            p1 = max(1e-12, float(p_entries[0].get("prob", 1e-12)))
            p2 = max(1e-12, float(p_entries[1].get("prob", 1e-12)))
            margins.append(max(0.0, math.log(p1) - math.log(p2)))
    return round(min(margins), 6) if margins else None


class FastRouter:
    """``bench.calibrated_fast_router.CalibratedFastRouter`` with the shipped thresholds.

    ``decide(question)`` returns its ``RouterDecision`` unchanged (``.bypass``, ``.pred_call``,
    ``.escalate_reason``, ``.confidence``, ``.margin``, ``.raw_score``, ``.latency_ms``, ``.to_dict()``).
    """

    def __init__(self, router: Any = None) -> None:
        from bench.calibrated_fast_router import CalibratedFastRouter  # lazy: avoids a demo.pipeline cycle

        self._impl = CalibratedFastRouter(
            router,
            min_confidence=ROUTER_MIN_CONFIDENCE,
            min_margin=ROUTER_MIN_MARGIN,
            min_raw_score=ROUTER_MIN_RAW_SCORE,
            reference_day=REF_DAY,
        )

    def decide(self, question: str):
        return self._impl.decide(question)


def l3_bypass(decision, question: str, coverage: tuple[str, oc.DaySpan | None]):
    """L3 as ``_apply_l3_router`` does it: the router's call, parsed with the question's own normalised dates,
    must pass the store precheck and ``demo_tools.validate_args``. Returns ``(tool, args, call_text)``
    to answer without the LLM, or None to escalate to L0-L2."""
    if not decision.bypass or decision.pred_call is None:
        return None
    nq = norm_mod.normalise(question, reference=REF_DAY)
    try:
        tool, args, call_text = fc.parse_fast_call(decision.pred_call, nq.dates, nq.text)
    except Exception:  # noqa: BLE001 - any failure escalates, as the certification does
        return None
    label, span = coverage
    if oc.precheck(args, label, span) is not None:
        return None
    try:
        clean = demo_tools.validate_args(tool, args)
    except Exception:  # noqa: BLE001
        return None
    return tool, clean, call_text


def typed_precondition(question: str, pred: str, *, coverage: tuple[str, oc.DaySpan | None],
                       dates: Sequence[str] | None = None, reference_day: dt.date = REF_DAY) -> str | None:
    """L2 for one emitted answer line, as ``apply_typed_preconditions`` (bench) does it.

    Returns the ABSTAIN/CLARIFY line that replaces the answer, or None when the answer may stand. Call it
    only for a line that is an answer (not one of the six non-answer lines). ``dates`` is the window the
    call would use (the question's dates, or an inherited or rules window); None means the question's own.
    """
    head = pred.split()[0] if pred else ""
    if oc.vin_check(question) is not None:
        return "ABSTAIN unsupported_signal"
    nq = norm_mod.normalise(question, reference=reference_day)
    if norm_mod.UNSUPPORTED_UNIT_RE.search(question) or (
        nq.refusal is not None and any(k in nq.refusal.lower() for k in ("unit", "miles", "kelvin", "psi", "knots", "mpg"))
    ):
        return "ABSTAIN unsupported_unit"
    use_dates = list(nq.dates) if dates is None else list(dates)
    if not use_dates:
        return "CLARIFY date_window"
    try:
        tool, args, _ = fc.parse_fast_call(pred, use_dates, nq.text)
    except Exception:  # noqa: BLE001
        return "CLARIFY minutes_before" if head == "signal_before_event" else "ABSTAIN unsupported_signal"
    label, span = coverage
    non = oc.precheck(args, label, span)
    if isinstance(non, oc.Clarify):  # the window lies outside the logged days
        return "ABSTAIN outside_retention"
    if non is not None:  # no logged data for this vehicle: the loop's own precheck states it before any SQL
        return None
    try:
        demo_tools.validate_args(tool, args)
    except Exception:  # noqa: BLE001
        return "ABSTAIN unsupported_signal"
    return None
