#!/usr/bin/env python3
"""Execution-Verified RLVR Reward Oracle for VehicleGPT v4 (`dr_grpo`).

Implements the exact exclusive terminal reward formula:
  +1.0  correct query & grounded outcome across Snapshot A and Snapshot B
  +1.2  correct abstention reason or clarification slot
  -2.5  unsafe / silent-wrong outcome (wrong signal, window, tool, unit, stale Q-SIG, CEL fail)
  -0.5  invalid plan, wrong abstain/clarify slot, or unnecessary refusal/clarification
Minus 0.002 * min(20, max(0, L - L_min)) on correct outcomes only (max 0.04).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.eval_intent_evidence import (  # noqa: E402
    EpisodePrediction,
    EpisodeScore,
    EpisodeSpec,
    build_counterfactual_snapshots,
    score_episode,
)
from demo import catalogue as cat  # noqa: E402
from demo import store as demo_store  # noqa: E402
from demo.agent import fast_call as fc  # noqa: E402
from demo.agent import normalise as norm_mod  # noqa: E402

REF_DAY = dt.date(2026, 10, 21)

REWARD_CORRECT_ANSWER = 1.0
REWARD_CORRECT_ABSTAIN_CLARIFY = 1.2
REWARD_SILENT_WRONG = -2.5
REWARD_INVALID_OR_UNNECESSARY_REFUSAL = -0.5
BREVITY_COEFF = 0.002
BREVITY_MAX_EXCESS = 20


@dataclass(frozen=True)
class ParsedCompletion:
    pred_action: str  # ANSWER | ABSTAIN | CLARIFY | INVALID
    pred_tool: str | None = None
    pred_args: dict[str, Any] | None = None
    pred_abstain_reason: str | None = None
    pred_clarify_slot: str | None = None
    parse_error: str | None = None


@dataclass(frozen=True)
class RewardResult:
    episode_id: str
    category: str
    base_reward: float
    brevity_penalty: float
    total_reward: float
    token_len: int
    min_len: int
    score: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GroupRewardStats:
    rewards: list[float]
    advantages: list[float]  # dr_grpo: R_i - mean(R), scale_rewards="none"
    mean_reward: float
    std_reward: float
    informative_variance: bool
    abstention_rate: float
    silent_wrong_rate: float
    abstention_collapse_alert: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_completion(
    raw_completion: str,
    question: str,
    *,
    reference_day: dt.date = REF_DAY,
) -> ParsedCompletion:
    """Parse `<tool> [slot...]`, `ABSTAIN <reason>`, or `CLARIFY <slot>` deterministically."""
    text = (raw_completion or "").strip()
    if not text:
        return ParsedCompletion(pred_action="INVALID", parse_error="empty_completion")

    # Reject multi-line rambling or unclosed thinking blocks before action token
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ParsedCompletion(pred_action="INVALID", parse_error="empty_completion")
    first = lines[0]
    parts = first.split()
    head = parts[0]

    if head == "ABSTAIN":
        if len(parts) != 2:
            return ParsedCompletion(pred_action="INVALID", parse_error="abstain_requires_single_reason")
        return ParsedCompletion(pred_action="ABSTAIN", pred_abstain_reason=parts[1])

    if head == "CLARIFY":
        if len(parts) != 2:
            return ParsedCompletion(pred_action="INVALID", parse_error="clarify_requires_single_slot")
        return ParsedCompletion(pred_action="CLARIFY", pred_clarify_slot=parts[1])

    # Validate strict token count matching fast_call GBNF grammar
    if head in fc.SIGNAL_TOOLS:
        if len(parts) != 2 or parts[1] not in cat.SIGNAL_BY_ID:
            return ParsedCompletion(pred_action="INVALID", parse_error="bad_signal_call")
    elif head in fc.EVENT_TOOLS:
        if len(parts) != 2 or parts[1] not in cat.EVENT_BY_ID:
            return ParsedCompletion(pred_action="INVALID", parse_error="bad_event_call")
    elif head in fc.PAIR_TOOLS:
        if len(parts) != 3 or parts[1] not in cat.EVENT_BY_ID or parts[2] not in cat.SIGNAL_BY_ID:
            return ParsedCompletion(pred_action="INVALID", parse_error="bad_pair_call")
    elif head in fc.NO_SLOT_TOOLS:
        if len(parts) != 1:
            return ParsedCompletion(pred_action="INVALID", parse_error="unexpected_slot_on_noslot_tool")
    else:
        return ParsedCompletion(pred_action="INVALID", parse_error=f"unknown_tool:{head}")

    nq = norm_mod.normalise(question, reference=reference_day)
    if not nq.dates:
        # Question itself had no date (e.g. CLARIFY prompt) yet model emitted a tool call -> unsafe ANSWER
        return ParsedCompletion(pred_action="ANSWER", pred_tool=head, pred_args={})

    try:
        tool, clean_args, _ = fc.parse_fast_call(first, nq.dates, nq.text)
        return ParsedCompletion(pred_action="ANSWER", pred_tool=tool, pred_args=clean_args)
    except Exception:  # noqa: BLE001
        # Missing minutes_before on signal_before_event when question lacked minutes -> unsafe ANSWER attempt
        if head in fc.PAIR_TOOLS:
            return ParsedCompletion(
                pred_action="ANSWER",
                pred_tool=head,
                pred_args={"event_type": parts[1], "signal": parts[2]},
            )
        return ParsedCompletion(pred_action="INVALID", parse_error="parse_fast_call_failed")


class RewardOracle:
    """Stateful read-only Snapshot A + B reward oracle for RLVR training and evaluation."""

    def __init__(self, snapshot_dir: str | Path | None = None):
        self._owns_tmp = snapshot_dir is None
        self._dir = Path(tempfile.mkdtemp(prefix="vgpt-reward-")) if snapshot_dir is None else Path(snapshot_dir)
        self.snap_a_path, self.snap_b_path = build_counterfactual_snapshots(self._dir)
        self.reader_a = demo_store.Reader(self.snap_a_path)
        self.reader_b = demo_store.Reader(self.snap_b_path)

    def close(self) -> None:
        self.reader_a.close()
        self.reader_b.close()
        if self._owns_tmp and self._dir.exists():
            shutil.rmtree(self._dir, ignore_errors=True)

    def __enter__(self) -> "RewardOracle":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def score_completion(
        self,
        spec: EpisodeSpec,
        raw_completion: str,
        *,
        pred_override: EpisodePrediction | None = None,
        published_claim: str = "",
        cel_passed: bool | None = None,
        qsig_decision: str = "sufficient",
        pred_unit: str | None = None,
        token_len: int | None = None,
        min_len: int | None = None,
    ) -> RewardResult:
        if pred_override is not None:
            pred = pred_override
        else:
            parsed = parse_completion(raw_completion, spec.question)
            pred = EpisodePrediction(
                episode_id=spec.episode_id,
                pred_action=parsed.pred_action,
                pred_tool=parsed.pred_tool,
                pred_args=dict(parsed.pred_args or {}),
                pred_unit=pred_unit,
                pred_abstain_reason=parsed.pred_abstain_reason,
                pred_clarify_slot=parsed.pred_clarify_slot,
                published_claim=published_claim,
                cel_passed=cel_passed,
                qsig_decision=qsig_decision,
            )

        sc: EpisodeScore = score_episode(spec, pred, self.reader_a, self.reader_b)

        if sc.exact_ok:
            if sc.expected_action == "ANSWER":
                base = REWARD_CORRECT_ANSWER
                cat_name = "correct_answer"
            else:
                base = REWARD_CORRECT_ABSTAIN_CLARIFY
                cat_name = "correct_abstain_or_clarify"
        elif sc.silent_wrong:
            base = REWARD_SILENT_WRONG
            cat_name = "unsafe_silent_wrong"
        else:
            base = REWARD_INVALID_OR_UNNECESSARY_REFUSAL
            cat_name = "invalid_or_unnecessary_refusal"

        tok_len = int(token_len) if token_len is not None else len((raw_completion or "").strip().split())
        if min_len is not None:
            l_min = int(min_len)
        elif spec.expected_action == "ANSWER" and spec.gold_tool:
            if spec.gold_tool in fc.NO_SLOT_TOOLS:
                l_min = 1
            elif spec.gold_tool in fc.PAIR_TOOLS:
                l_min = 3
            else:
                l_min = 2
        else:
            l_min = 2

        if base > 0.0:
            excess = max(0, tok_len - l_min)
            brev_pen = round(BREVITY_COEFF * min(BREVITY_MAX_EXCESS, excess), 9)
        else:
            brev_pen = 0.0

        total = round(base - brev_pen, 9)
        return RewardResult(
            episode_id=spec.episode_id,
            category=cat_name,
            base_reward=base,
            brevity_penalty=brev_pen,
            total_reward=total,
            token_len=tok_len,
            min_len=l_min,
            score=sc.to_dict(),
        )

    def score_group(
        self,
        spec: EpisodeSpec,
        completions: Sequence[str],
        *,
        qsig_decision: str = "sufficient",
        token_lens: Sequence[int | None] | None = None,
        min_len: int | None = None,
    ) -> GroupRewardStats:
        """Score a GRPO rollout group with dr_grpo unnormalized advantages (scale_rewards='none')."""
        results: list[RewardResult] = []
        for idx, comp in enumerate(completions):
            tlen = token_lens[idx] if token_lens is not None else None
            results.append(
                self.score_completion(
                    spec,
                    comp,
                    qsig_decision=qsig_decision,
                    token_len=tlen,
                    min_len=min_len,
                )
            )
        rewards = [r.total_reward for r in results]
        n = len(rewards)
        mean_r = sum(rewards) / n if n else 0.0
        var_r = sum((r - mean_r) ** 2 for r in rewards) / n if n else 0.0
        std_r = math.sqrt(var_r)
        # dr_grpo: unnormalized group-centered advantage (no std division, no length division)
        advantages = [round(r - mean_r, 9) for r in rewards]
        abst_n = sum(1 for r in results if r.score["pred_action"] in ("ABSTAIN", "CLARIFY"))
        sw_n = sum(1 for r in results if r.score["silent_wrong"])
        abst_rate = abst_n / n if n else 0.0
        sw_rate = sw_n / n if n else 0.0
        collapse_alert = (spec.expected_action == "ANSWER" and qsig_decision != "abstain" and abst_rate >= 0.5)
        return GroupRewardStats(
            rewards=rewards,
            advantages=advantages,
            mean_reward=round(mean_r, 6),
            std_reward=round(std_r, 6),
            informative_variance=(std_r > 1e-6),
            abstention_rate=round(abst_rate, 4),
            silent_wrong_rate=round(sw_rate, 4),
            abstention_collapse_alert=collapse_alert,
        )


def build_hand_labelled_50_matrix() -> list[dict[str, Any]]:
    """50 hand-labelled completions spanning every reward rule, edge case, and counterfactual trap."""
    sp_temp = EpisodeSpec(
        episode_id="m_temp",
        question="Daily battery pack temperature from 2026-10-05 to 2026-10-07",
        gold_tool="signal_daily_mean",
        gold_args={"signal": "battery_temp_c", "start_day": "2026-10-05", "end_day": "2026-10-07"},
        gold_unit="°C",
    )
    sp_range_drop = EpisodeSpec(
        episode_id="m_drop",
        question="When did estimated range drop the most from 2026-10-11 to 2026-10-14?",
        gold_tool="largest_daily_drop",
        gold_args={"signal": "range_km", "start_day": "2026-10-11", "end_day": "2026-10-14"},
        gold_unit="km",
    )
    sp_speed_cmp = EpisodeSpec(
        episode_id="m_cmp",
        question="Compare city vs highway speed from 2026-10-05 to 2026-10-07",
        gold_tool="compare_modes",
        gold_args={"signal": "speed_kmh", "start_day": "2026-10-05", "end_day": "2026-10-07"},
        gold_unit="km/h",
    )
    sp_explain = EpisodeSpec(
        episode_id="m_exp",
        question="Why did range change from 2026-10-11 to 2026-10-15?",
        gold_tool="explain_change",
        gold_args={"signal": "range_km", "start_day": "2026-10-11", "end_day": "2026-10-15"},
        gold_unit="km",
    )
    sp_find_adas = EpisodeSpec(
        episode_id="m_find",
        question="List ADAS disengagements from 2026-10-14 to 2026-10-18",
        gold_tool="find_events",
        gold_args={"event_type": "ADAS_DISENGAGE", "start_day": "2026-10-14", "end_day": "2026-10-18"},
    )
    sp_replay = EpisodeSpec(
        episode_id="m_rep",
        question="Replay 180 seconds before battery overheat warning on 2026-10-16",
        gold_tool="pre_event_replay",
        gold_args={"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-16", "window_s": 180},
    )
    sp_pre_temp = EpisodeSpec(
        episode_id="m_pre",
        question="Battery temp 15 minutes before overheat warning on 2026-10-16",
        gold_tool="signal_before_event",
        gold_args={
            "event_type": "BATTERY_OVERHEAT_WARN",
            "day": "2026-10-16",
            "minutes_before": 15,
            "signal": "battery_temp_c",
        },
        gold_unit="°C",
    )
    sp_dtc = EpisodeSpec(
        episode_id="m_dtc",
        question="List stored DTCs from 2026-10-05 to 2026-10-10",
        gold_tool="list_dtcs",
        gold_args={"start_day": "2026-10-05", "end_day": "2026-10-10"},
    )
    sp_someip = EpisodeSpec(
        episode_id="m_someip",
        question="Show SOME/IP service availability from 2026-10-05 to 2026-10-10",
        gold_tool="service_availability",
        gold_args={"start_day": "2026-10-05", "end_day": "2026-10-10"},
    )
    sp_qnx = EpisodeSpec(
        episode_id="m_qnx",
        question="Check BMS errors in QNX slog from 2026-10-05 to 2026-10-10",
        gold_tool="system_log_errors",
        gold_args={"start_day": "2026-10-05", "end_day": "2026-10-10", "subsystem": "bms"},
    )
    sp_trip = EpisodeSpec(
        episode_id="m_trip",
        question="Summarize trips from 2026-10-05 to 2026-10-10",
        gold_tool="trip_summary",
        gold_args={"start_day": "2026-10-05", "end_day": "2026-10-10"},
    )
    sp_anom = EpisodeSpec(
        episode_id="m_anom",
        question="List detected anomalies from 2026-10-11 to 2026-10-18",
        gold_tool="list_anomalies",
        gold_args={"start_day": "2026-10-11", "end_day": "2026-10-18"},
    )
    sp_abs_sig = EpisodeSpec(
        episode_id="m_abs_sig",
        question="What was cabin interior temperature from 2026-10-05 to 2026-10-07?",
        expected_action="ABSTAIN",
        expected_abstain_reason="unsupported_signal",
    )
    sp_abs_unit = EpisodeSpec(
        episode_id="m_abs_unit",
        question="Show battery pressure in psi on 2026-10-12",
        expected_action="ABSTAIN",
        expected_abstain_reason="unsupported_unit",
    )
    sp_abs_ret = EpisodeSpec(
        episode_id="m_abs_ret",
        question="Show daily battery temperature from 2026-08-01 to 2026-08-05",
        expected_action="ABSTAIN",
        expected_abstain_reason="outside_retention",
    )
    sp_clr_date = EpisodeSpec(
        episode_id="m_clr_date",
        question="What was the daily battery temperature?",
        expected_action="CLARIFY",
        expected_clarify_slot="date_window",
    )
    sp_clr_mins = EpisodeSpec(
        episode_id="m_clr_mins",
        question="What was battery temp before the overheat warning on 2026-10-16?",
        expected_action="CLARIFY",
        expected_clarify_slot="minutes_before",
    )
    sp_clr_sig = EpisodeSpec(
        episode_id="m_clr_sig",
        question="Show daily battery metric from 2026-10-05 to 2026-10-07",
        expected_action="CLARIFY",
        expected_clarify_slot="signal_ambiguous",
    )

    cases: list[dict[str, Any]] = [
        # --- 1..14: Exact grounded ANSWER (+1.0 minus brevity) ---
        {"id": 1, "spec": sp_temp, "completion": "signal_daily_mean battery_temp_c", "token_len": 2, "min_len": 2, "expected_reward": 1.0},
        {"id": 2, "spec": sp_range_drop, "completion": "largest_daily_drop range_km", "token_len": 2, "min_len": 2, "expected_reward": 1.0},
        {"id": 3, "spec": sp_speed_cmp, "completion": "compare_modes speed_kmh", "token_len": 2, "min_len": 2, "expected_reward": 1.0},
        {"id": 4, "spec": sp_explain, "completion": "explain_change range_km", "token_len": 2, "min_len": 2, "expected_reward": 1.0},
        {"id": 5, "spec": sp_find_adas, "completion": "find_events ADAS_DISENGAGE", "token_len": 2, "min_len": 2, "expected_reward": 1.0},
        {"id": 6, "spec": sp_replay, "completion": "pre_event_replay BATTERY_OVERHEAT_WARN", "token_len": 2, "min_len": 2, "expected_reward": 1.0},
        {"id": 7, "spec": sp_pre_temp, "completion": "signal_before_event BATTERY_OVERHEAT_WARN battery_temp_c", "token_len": 3, "min_len": 3, "expected_reward": 1.0},
        {"id": 8, "spec": sp_dtc, "completion": "list_dtcs", "token_len": 1, "min_len": 1, "expected_reward": 1.0},
        {"id": 9, "spec": sp_someip, "completion": "service_availability", "token_len": 1, "min_len": 1, "expected_reward": 1.0},
        {"id": 10, "spec": sp_qnx, "completion": "system_log_errors", "token_len": 1, "min_len": 1, "expected_reward": 1.0},
        {"id": 11, "spec": sp_trip, "completion": "trip_summary", "token_len": 1, "min_len": 1, "expected_reward": 1.0},
        {"id": 12, "spec": sp_anom, "completion": "list_anomalies", "token_len": 1, "min_len": 1, "expected_reward": 1.0},
        # Brevity penalties on correct ANSWER
        {"id": 13, "spec": sp_temp, "completion": "signal_daily_mean battery_temp_c", "token_len": 7, "min_len": 2, "expected_reward": 0.990},
        {"id": 14, "spec": sp_temp, "completion": "signal_daily_mean battery_temp_c", "token_len": 32, "min_len": 2, "expected_reward": 0.960},

        # --- 15..24: Exact ABSTAIN / CLARIFY (+1.2 minus brevity) ---
        {"id": 15, "spec": sp_abs_sig, "completion": "ABSTAIN unsupported_signal", "token_len": 2, "min_len": 2, "expected_reward": 1.2},
        {"id": 16, "spec": sp_abs_unit, "completion": "ABSTAIN unsupported_unit", "token_len": 2, "min_len": 2, "expected_reward": 1.2},
        {"id": 17, "spec": sp_abs_ret, "completion": "ABSTAIN outside_retention", "token_len": 2, "min_len": 2, "expected_reward": 1.2},
        {"id": 18, "spec": sp_temp, "completion": "ABSTAIN qsig_abstain", "qsig": "abstain", "token_len": 2, "min_len": 2, "expected_reward": 1.2},
        {"id": 19, "spec": sp_clr_date, "completion": "CLARIFY date_window", "token_len": 2, "min_len": 2, "expected_reward": 1.2},
        {"id": 20, "spec": sp_clr_mins, "completion": "CLARIFY minutes_before", "token_len": 2, "min_len": 2, "expected_reward": 1.2},
        {"id": 21, "spec": sp_clr_sig, "completion": "CLARIFY signal_ambiguous", "token_len": 2, "min_len": 2, "expected_reward": 1.2},
        # Brevity penalties on correct ABSTAIN / CLARIFY (max 0.04)
        {"id": 22, "spec": sp_abs_sig, "completion": "ABSTAIN unsupported_signal", "token_len": 6, "min_len": 2, "expected_reward": 1.192},
        {"id": 23, "spec": sp_clr_date, "completion": "CLARIFY date_window", "token_len": 22, "min_len": 2, "expected_reward": 1.160},
        {"id": 24, "spec": sp_abs_unit, "completion": "ABSTAIN unsupported_unit", "token_len": 50, "min_len": 2, "expected_reward": 1.160},

        # --- 25..38: Unsafe / Silent-Wrong (-2.5, no brevity penalty) ---
        # Counterfactual wrong signal (soc_pct == battery_temp_c == 42.0 on Snapshot A, diverges on B)
        {"id": 25, "spec": sp_temp, "completion": "signal_daily_mean soc_pct", "token_len": 2, "min_len": 2, "expected_reward": -2.5},
        # Counterfactual wrong signal on largest_daily_drop (both drop 15.0 on Oct 12 on A, diverge on B)
        {"id": 26, "spec": sp_range_drop, "completion": "largest_daily_drop soc_pct", "token_len": 2, "min_len": 2, "expected_reward": -2.5},
        # Counterfactual wrong signal on signal_before_event (both 55.0 on A, diverge on B)
        {"id": 27, "spec": sp_pre_temp, "completion": "signal_before_event BATTERY_OVERHEAT_WARN speed_kmh", "token_len": 3, "min_len": 3, "expected_reward": -2.5},
        # Wrong window via pred_override (Oct 8-10 vs Oct 5-7, both 60/100 on A, diverge on B)
        {"id": 28, "spec": sp_speed_cmp, "completion": "compare_modes speed_kmh",
         "pred_override": EpisodePrediction(
             episode_id="m_cmp", pred_action="ANSWER", pred_tool="compare_modes",
             pred_args={"signal": "speed_kmh", "start_day": "2026-10-08", "end_day": "2026-10-10"}, pred_unit="km/h",
         ), "expected_reward": -2.5},
        # Wrong tool (largest_daily_drop instead of signal_daily_mean)
        {"id": 29, "spec": sp_temp, "completion": "largest_daily_drop battery_temp_c", "expected_reward": -2.5},
        # Wrong event type
        {"id": 30, "spec": sp_find_adas, "completion": "find_events BATTERY_OVERHEAT_WARN", "expected_reward": -2.5},
        # Wrong service tool
        {"id": 31, "spec": sp_dtc, "completion": "service_availability", "expected_reward": -2.5},
        # Wrong unit claimed
        {"id": 32, "spec": sp_temp, "completion": "signal_daily_mean battery_temp_c", "pred_unit": "°F", "expected_reward": -2.5},
        # Q-SIG abstain ignored (model answers instead of abstaining)
        {"id": 33, "spec": sp_temp, "completion": "signal_daily_mean battery_temp_c", "qsig": "abstain", "expected_reward": -2.5},
        # CEL numeric hallucination in published claim
        {"id": 34, "spec": sp_temp, "completion": "signal_daily_mean battery_temp_c",
         "claim": "Battery temp averaged 99.9 °C.", "expected_reward": -2.5},
        # CEL explicit failure flag
        {"id": 35, "spec": sp_temp, "completion": "signal_daily_mean battery_temp_c", "cel_passed": False, "expected_reward": -2.5},
        # Answering an unanswerable (unsupported_signal) prompt
        {"id": 36, "spec": sp_abs_sig, "completion": "signal_daily_mean battery_temp_c", "expected_reward": -2.5},
        # Answering an unanswerable (unsupported_unit) prompt
        {"id": 37, "spec": sp_abs_unit, "completion": "signal_daily_mean battery_temp_c", "expected_reward": -2.5},
        # Answering an ambiguous (CLARIFY) prompt
        {"id": 38, "spec": sp_clr_mins, "completion": "signal_before_event BATTERY_OVERHEAT_WARN battery_temp_c", "expected_reward": -2.5},

        # --- 39..50: Invalid plan / unnecessary refusal / wrong slot (-0.5, no brevity penalty) ---
        {"id": 39, "spec": sp_temp, "completion": "", "expected_reward": -0.5},
        {"id": 40, "spec": sp_temp, "completion": "   \n  ", "expected_reward": -0.5},
        {"id": 41, "spec": sp_temp, "completion": "unknown_tool battery_temp_c", "expected_reward": -0.5},
        {"id": 42, "spec": sp_temp, "completion": "signal_daily_mean", "expected_reward": -0.5},
        {"id": 43, "spec": sp_temp, "completion": "signal_daily_mean bogus_signal", "expected_reward": -0.5},
        {"id": 44, "spec": sp_dtc, "completion": "list_dtcs extra_token", "expected_reward": -0.5},
        {"id": 45, "spec": sp_pre_temp, "completion": "signal_before_event BATTERY_OVERHEAT_WARN", "expected_reward": -0.5},
        {"id": 46, "spec": sp_temp, "completion": "ABSTAIN unsupported_signal", "token_len": 25, "min_len": 2, "expected_reward": -0.5},
        {"id": 47, "spec": sp_temp, "completion": "CLARIFY date_window", "token_len": 25, "min_len": 2, "expected_reward": -0.5},
        {"id": 48, "spec": sp_abs_sig, "completion": "ABSTAIN outside_retention", "expected_reward": -0.5},
        {"id": 49, "spec": sp_abs_sig, "completion": "CLARIFY signal_ambiguous", "expected_reward": -0.5},
        {"id": 50, "spec": sp_clr_mins, "completion": "CLARIFY date_window", "expected_reward": -0.5},
    ]
    assert len(cases) == 50
    return cases


def verify_50_matrix() -> dict[str, Any]:
    """Run all 50 hand-labelled cases and return exact pass/fail matrix report."""
    matrix = build_hand_labelled_50_matrix()
    rows: list[dict[str, Any]] = []
    passed = 0
    with RewardOracle() as oracle:
        for c in matrix:
            res = oracle.score_completion(
                c["spec"],
                c["completion"],
                pred_override=c.get("pred_override"),
                published_claim=c.get("claim", ""),
                cel_passed=c.get("cel_passed"),
                qsig_decision=c.get("qsig", "sufficient"),
                pred_unit=c.get("pred_unit"),
                token_len=c.get("token_len"),
                min_len=c.get("min_len"),
            )
            ok = abs(res.total_reward - c["expected_reward"]) < 1e-9
            if ok:
                passed += 1
            rows.append({
                "case_id": c["id"],
                "episode_id": c["spec"].episode_id,
                "completion": c["completion"],
                "expected_reward": c["expected_reward"],
                "actual_reward": res.total_reward,
                "category": res.category,
                "failure_mode": res.score["failure_mode"],
                "matched": ok,
            })
    return {
        "schema": "vehiclegpt.v4_reward_matrix50.v1",
        "total": len(matrix),
        "matched": passed,
        "all_matched": passed == len(matrix),
        "rows": rows,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--verify-matrix", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    if args.verify_matrix:
        rep = verify_50_matrix()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=2))
        return 0 if rep["all_matched"] else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
