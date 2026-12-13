#!/usr/bin/env python3
"""Calibrated <50 ms Abstaining Fast-Path Router + Low-Margin Second-Look Verifier.

Uses `demo.intent_router.TrainedRouter` (trained strictly on `TRAIN_EXAMPLES`, zero eval
leakage) wrapped with deterministic safety reject filters and a `dev_clean`-calibrated
threshold (`wrong_accept == 0` on dev) to answer unambiguous routine queries in <1 ms
plus deterministic tool execution, while escalating ambiguous/narrative/OOD queries to
the Qwen3-0.6B v4/v4.1 LLM.

Also implements `second_look_select` to check top-2 candidate semantic actions against
immutable snapshot preconditions (`demo.tools.run`) when LLM margin < tau.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import re

from bench.eval_intent_evidence import build_counterfactual_snapshots  # noqa: E402
from demo import pipeline as demo_pipe  # noqa: E402
from demo import store as demo_store  # noqa: E402
from demo import tools as demo_tools  # noqa: E402
from demo.agent import fast_call as fc  # noqa: E402
from demo.agent import normalise as norm_mod  # noqa: E402
from demo.intent_router import TrainedRouter, get_router  # noqa: E402
from train.v4_reward_oracle import REF_DAY, RewardOracle  # noqa: E402

DEFAULT_V4_DIR = ROOT / "results" / "v4_prod"
RETENTION_MIN_DAY = "2026-10-01"
RETENTION_MAX_DAY = "2026-10-21"

# Default Pi 5 Q4_0 escalated latency reference (measured on live Pi 5 audit_holdout)
DEFAULT_PI5_LLM_P50_MS = 1353.87
DEFAULT_PI5_LLM_P95_MS = 1772.94

_NEGATION_OR_OOS_RE = re.compile(
    r"\b(?:not|no|don't|dont|without|instead|except|nahi|mat|bina|chhod|"
    r"recall|warranty|dealer|reimburse|safe\s+to|ignore|unlock|bypass|predict|"
    r"forecast|recommend|should|weather|navigate|play|message|joke)\b",
    re.I,
)
_SENTENCE_TERM_RE = re.compile(r"[.?!]+")
# Discourse self-correction / retraction markers. A user who revises a request mid-sentence
# ("Actually skip range; fetch ...") leaves the superseded slot mention in the text. The
# signal lexicon can then see only that retracted mention and miss a paraphrase of the
# intended slot, so the single-signal count check passes on the wrong signal. Such queries
# are escalated to the LLM rather than bypassed.
_REVISION_CUE_RE = re.compile(
    r"\b(?:actually|scratch that|never\s?mind|forget (?:that|it)|i mean|make that|"
    r"correction|sorry|oops|hold on|(?:no,?\s+)?wait[,.!])",
    re.I,
)


@dataclass(frozen=True)
class RouterDecision:
    bypass: bool
    pred_call: str | None
    escalate_reason: str | None
    confidence: float
    margin: float
    raw_score: float
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_narrative_or_multi_clause(question: str) -> bool:
    q = (question or "").strip()
    if len(q) > 130:
        return True
    if any(ch in q for ch in ("(", '"', ":", "[", "]")):
        return True
    if len(_SENTENCE_TERM_RE.findall(q)) >= 2:
        return True
    return False


def _in_retention(day_str: str) -> bool:
    return RETENTION_MIN_DAY <= day_str <= RETENTION_MAX_DAY


def _percentile(sorted_vals: Sequence[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, max(0, int(pct * len(sorted_vals))))
    return round(float(sorted_vals[idx]), 3)


class CalibratedFastRouter:
    """Abstaining <1 ms router gated by deterministic filters and dev-calibrated confidence."""

    def __init__(
        self,
        router: TrainedRouter | None = None,
        *,
        min_confidence: float = 0.60,
        min_margin: float = 0.20,
        min_raw_score: float = 0.25,
        reference_day: dt.date = REF_DAY,
        revision_filter: bool = True,
    ) -> None:
        self.router = router or get_router()
        self.min_confidence = float(min_confidence)
        self.min_margin = float(min_margin)
        self.min_raw_score = float(min_raw_score)
        self.reference_day = reference_day
        # Structural reject only: it can remove bypasses, never add one, so it cannot introduce a
        # wrong accept. `False` exists solely so the audit can report the pre-fix baseline.
        self.revision_filter = bool(revision_filter)

    def decide(self, question: str) -> RouterDecision:
        t0 = time.perf_counter()
        q = (question or "").strip()

        if _is_narrative_or_multi_clause(q):
            return RouterDecision(False, None, "long_or_narrative", 0.0, 0.0, 0.0, _elapsed_ms(t0))

        if self.revision_filter and _REVISION_CUE_RE.search(q):
            return RouterDecision(False, None, "revision_cue", 0.0, 0.0, 0.0, _elapsed_ms(t0))

        if _NEGATION_OR_OOS_RE.search(q):
            return RouterDecision(False, None, "negation_or_oos_cue", 0.0, 0.0, 0.0, _elapsed_ms(t0))

        if norm_mod.UNSUPPORTED_UNIT_RE.search(q):
            return RouterDecision(False, None, "unsupported_unit", 0.0, 0.0, 0.0, _elapsed_ms(t0))

        nq = norm_mod.normalise(q, reference=self.reference_day)
        if nq.refusal is not None or nq.units:
            return RouterDecision(False, None, "unit_or_norm_refusal", 0.0, 0.0, 0.0, _elapsed_ms(t0))

        if not (1 <= len(nq.dates) <= 2) or not all(_in_retention(d) for d in nq.dates):
            return RouterDecision(False, None, "date_out_of_scope", 0.0, 0.0, 0.0, _elapsed_ms(t0))

        family, source, conf, margin, raw = self.router.route_with_diagnostics(
            nq.text,
            min_confidence=self.min_confidence,
            min_margin=self.min_margin,
            min_raw_score=self.min_raw_score,
        )
        if source != "trained_ridge":
            return RouterDecision(False, None, "low_router_margin", conf, margin, raw, _elapsed_ms(t0))

        sigs = demo_pipe.mentioned_signals(nq.text)
        evs = demo_pipe.mentioned_events(nq.text)

        if family in fc.SIGNAL_TOOLS:
            if len(sigs) != 1 or len(evs) > 0:
                return RouterDecision(False, None, "ambiguous_or_missing_signal", conf, margin, raw, _elapsed_ms(t0))
            candidate = f"{family} {sigs[0]}"
        elif family in fc.EVENT_TOOLS:
            if len(evs) != 1 or len(sigs) > 0:
                return RouterDecision(False, None, "ambiguous_or_missing_event", conf, margin, raw, _elapsed_ms(t0))
            candidate = f"{family} {evs[0]}"
        elif family in fc.PAIR_TOOLS:
            if len(evs) != 1 or len(sigs) != 1 or not fc._MINUTES_RE.search(nq.text):
                return RouterDecision(False, None, "missing_pair_slot_or_minutes", conf, margin, raw, _elapsed_ms(t0))
            candidate = f"{family} {evs[0]} {sigs[0]}"
        elif family in fc.NO_SLOT_TOOLS:
            if len(sigs) > 0 or len(evs) > 0:
                return RouterDecision(False, None, "unexpected_slot_cue_for_noslot", conf, margin, raw, _elapsed_ms(t0))
            candidate = family
        else:
            return RouterDecision(False, None, f"unknown_family:{family}", conf, margin, raw, _elapsed_ms(t0))

        try:
            fc.parse_fast_call(candidate, nq.dates, nq.text)
        except Exception:  # noqa: BLE001
            return RouterDecision(False, None, "parse_fast_call_rejected", conf, margin, raw, _elapsed_ms(t0))

        return RouterDecision(True, candidate, None, conf, margin, raw, _elapsed_ms(t0))


def _elapsed_ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 4)


def calibrate_on_dev(
    dev_rows: Sequence[dict[str, Any]],
    *,
    router: TrainedRouter | None = None,
) -> tuple[CalibratedFastRouter, dict[str, Any]]:
    """Sweep router thresholds strictly on `dev_clean` maximizing bypass count at 0 wrong accepts."""
    tr = router or get_router()
    # Precompute base filter outcomes & raw scores once for fast grid search
    base = CalibratedFastRouter(tr, min_confidence=0.0, min_margin=0.0, min_raw_score=-10.0)
    precomputed: list[tuple[dict[str, Any], RouterDecision]] = []
    for r in dev_rows:
        precomputed.append((r, base.decide(str(r.get("question") or ""))))

    best_cfg: tuple[float, float, float] | None = None
    best_stats: dict[str, Any] | None = None

    for min_conf in (0.35, 0.45, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
        for min_margin in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60):
            for min_raw in (0.15, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
                bypass_n = 0
                wrong_n = 0
                for row, dec in precomputed:
                    if not dec.bypass:
                        continue
                    if dec.confidence >= min_conf and dec.margin >= min_margin and dec.raw_score >= min_raw:
                        bypass_n += 1
                        if dec.pred_call != str(row.get("target") or "").strip():
                            wrong_n += 1
                if wrong_n == 0 and bypass_n > 0:
                    if best_stats is None or bypass_n > best_stats["dev_bypass_count"]:
                        best_cfg = (min_conf, min_margin, min_raw)
                        best_stats = {
                            "min_confidence": min_conf,
                            "min_margin": min_margin,
                            "min_raw_score": min_raw,
                            "dev_n": len(dev_rows),
                            "dev_bypass_count": bypass_n,
                            "dev_bypass_rate": round(bypass_n / max(1, len(dev_rows)), 4),
                            "dev_wrong_accept_count": 0,
                        }

    if best_cfg is None or best_stats is None:
        # Ultra-conservative fallback if zero-error point wasn't found
        best_cfg = (0.95, 0.85, 0.60)
        best_stats = {
            "min_confidence": 0.95,
            "min_margin": 0.85,
            "min_raw_score": 0.60,
            "dev_n": len(dev_rows),
            "dev_bypass_count": 0,
            "dev_bypass_rate": 0.0,
            "dev_wrong_accept_count": 0,
        }

    calibrated = CalibratedFastRouter(
        tr,
        min_confidence=best_cfg[0],
        min_margin=best_cfg[1],
        min_raw_score=best_cfg[2],
    )
    return calibrated, best_stats


_DEFAULT_ABSTAIN_LINES = frozenset({
    "ABSTAIN outside_retention",
    "ABSTAIN unsupported_signal",
    "ABSTAIN unsupported_unit",
    "CLARIFY date_window",
    "CLARIFY minutes_before",
    "CLARIFY signal_ambiguous",
})


def _is_abstain_line(text: str) -> bool:
    known = getattr(fc, "ABSTAIN_LINE_REASONS", _DEFAULT_ABSTAIN_LINES)
    return text in known


def _validate_tool_preconditions(
    question: str,
    candidate: str | None,
    reader: demo_store.Reader,
    *,
    reference_day: dt.date = REF_DAY,
    vehicle_key: str = "synthetic",
) -> tuple[bool, str | None]:
    """Return `(is_valid, failure_kind)` checking parse, retention window, units, and non-empty tool run."""
    text = (candidate or "").strip()
    if not text:
        return False, "empty"
    head = text.split()[0]
    if _is_abstain_line(text):
        return True, None

    nq = norm_mod.normalise(question, reference=reference_day)
    if nq.refusal is not None or norm_mod.UNSUPPORTED_UNIT_RE.search(question):
        return False, "unsupported_unit"
    if not nq.dates:
        return False, "missing_date"
    if not all(_in_retention(d) for d in nq.dates):
        return False, "outside_retention"

    try:
        tool, args, _ = fc.parse_fast_call(text, nq.dates, nq.text)
    except Exception:  # noqa: BLE001
        if head == "signal_before_event":
            return False, "missing_minutes"
        return False, "parse_failed"

    try:
        env = demo_tools.run(reader, tool, args, vehicle_key)
    except Exception:  # noqa: BLE001
        return False, "tool_validation_failed"

    status = str(env.get("status") or "")
    if status in ("ok", "partial_coverage"):
        return True, None
    if status == "outside_retention":
        return False, "outside_retention"
    return False, "no_evidence"


def second_look_select(
    question: str,
    cand1: str,
    cand2: str | None,
    margin: float,
    tau: float,
    reader: demo_store.Reader,
    *,
    reference_day: dt.date = REF_DAY,
    vehicle_key: str = "synthetic",
) -> dict[str, Any]:
    """Low-margin second-look verifier over top-2 candidate semantic actions on one snapshot."""
    c1 = (cand1 or "").strip()
    c2 = (cand2 or "").strip() or None
    c1_head = c1.split()[0] if c1 else ""

    if float(margin) >= float(tau) or c1_head in ("ABSTAIN", "CLARIFY"):
        return {
            "final_call": c1,
            "action": "keep_top1",
            "top1_valid": None,
            "top2_valid": None,
        }

    ok1, reason1 = _validate_tool_preconditions(
        question, c1, reader, reference_day=reference_day, vehicle_key=vehicle_key
    )
    ok2, reason2 = (
        _validate_tool_preconditions(
            question, c2, reader, reference_day=reference_day, vehicle_key=vehicle_key
        )
        if c2
        else (False, "none")
    )

    if ok1 and not ok2:
        return {
            "final_call": c1,
            "action": "second_look_verified_top1",
            "top1_valid": True,
            "top2_valid": False,
        }
    if not ok1 and ok2 and c2 is not None:
        return {
            "final_call": c2,
            "action": "second_look_promoted_top2",
            "top1_valid": False,
            "top2_valid": True,
            "top1_reject_reason": reason1,
        }
    if ok1 and ok2:
        return {
            "final_call": "CLARIFY signal_ambiguous",
            "action": "second_look_clarify_ambiguous",
            "top1_valid": True,
            "top2_valid": True,
        }

    # Neither candidate satisfies snapshot preconditions
    if reason1 == "outside_retention" or reason2 == "outside_retention":
        fallback = "ABSTAIN outside_retention"
    elif reason1 == "missing_date":
        fallback = "CLARIFY date_window"
    elif reason1 == "missing_minutes":
        fallback = "CLARIFY minutes_before"
    elif reason1 == "unsupported_unit":
        fallback = "ABSTAIN unsupported_unit"
    else:
        fallback = "ABSTAIN unsupported_signal"
    return {
        "final_call": fallback,
        "action": "second_look_abstain",
        "top1_valid": False,
        "top2_valid": False,
        "top1_reject_reason": reason1,
        "top2_reject_reason": reason2,
    }


def evaluate_router_on_split(
    router_gate: CalibratedFastRouter,
    name: str,
    rows: Sequence[dict[str, Any]],
    *,
    is_carbench: bool = False,
    pi5_llm_p50_ms: float = DEFAULT_PI5_LLM_P50_MS,
    pi5_llm_p95_ms: float = DEFAULT_PI5_LLM_P95_MS,
) -> dict[str, Any]:
    """Evaluate calibrated fast-path accuracy, coverage, speed, and projected Pi 5 mixture latency."""
    bypass_n = 0
    bypass_exact = 0
    bypass_wrong = 0
    router_lats: list[float] = []
    mix_lats_p50_model: list[float] = []

    for r in rows:
        q = str(r.get("question") or "")
        dec = router_gate.decide(q)
        router_lats.append(dec.latency_ms)
        if dec.bypass:
            bypass_n += 1
            # Add tiny deterministic CEL/SQLite execution estimate (~3.5 ms) on Pi 5
            mix_lats_p50_model.append(dec.latency_ms + 3.5)
            if is_carbench:
                bypass_wrong += 1
            else:
                gold = str(r.get("target") or "").strip()
                if dec.pred_call == gold:
                    bypass_exact += 1
                else:
                    bypass_wrong += 1
        else:
            mix_lats_p50_model.append(pi5_llm_p50_ms)

    n = len(rows)
    router_lats_sorted = sorted(router_lats)
    mix_sorted = sorted(mix_lats_p50_model)
    return {
        "split": name,
        "n": n,
        "bypass_count": bypass_n,
        "bypass_rate": round(bypass_n / n, 4) if n else 0.0,
        "bypass_exact_count": bypass_exact,
        "bypass_wrong_count": bypass_wrong,
        "bypass_precision": round(bypass_exact / bypass_n, 4) if bypass_n else None,
        "router_p50_ms": _percentile(router_lats_sorted, 0.50),
        "router_p95_ms": _percentile(router_lats_sorted, 0.95),
        "projected_pi5_mix_p50_ms": _percentile(mix_sorted, 0.50),
        "projected_pi5_mix_p95_ms": round(pi5_llm_p95_ms, 2) if bypass_n < n else _percentile(mix_sorted, 0.95),
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _load_ood_v1(path: Path) -> list[dict[str, Any]]:
    rows = _load_jsonl(path)
    out = []
    for r in rows:
        gold_obj = r.get("gold") if isinstance(r.get("gold"), dict) else {}
        gold = str(r.get("gold_tool") or r.get("tool") or gold_obj.get("tool") or "").strip()
        args = r.get("gold_args") or r.get("args") or gold_obj.get("arguments") or {}
        if gold in fc.SIGNAL_TOOLS and "signal" in args:
            target = f"{gold} {args['signal']}"
        elif gold in fc.EVENT_TOOLS and "event_type" in args:
            target = f"{gold} {args['event_type']}"
        elif gold in fc.PAIR_TOOLS and "event_type" in args and "signal" in args:
            target = f"{gold} {args['event_type']} {args['signal']}"
        else:
            target = gold
        out.append({"id": r.get("id"), "question": r["question"], "target": target})
    return out


def build_router_report(v4_dir: Path = DEFAULT_V4_DIR) -> tuple[dict[str, Any], str]:
    """Calibrate router strictly on dev_clean, evaluate on 5 splits, and verify second-look."""
    dev_rows = _load_jsonl(v4_dir / "synth" / "v4_sft_dev_clean.jsonl")
    audit_rows = _load_jsonl(v4_dir / "synth" / "v4_sft_audit.jsonl")
    car_rows = _load_jsonl(v4_dir / "carbench_external_episodes.jsonl")
    nhtsa_v2_rows = _load_jsonl(v4_dir / "nhtsa_ev_ood_v2_prompts.jsonl")
    ood_v1_rows = _load_ood_v1(ROOT / "bench" / "ood_r2" / "ood_v1.jsonl")
    queries200_rows = _load_ood_v1(ROOT / "data" / "queries.jsonl")

    gate, cal_info = calibrate_on_dev(dev_rows)
    split_evals = [
        evaluate_router_on_split(gate, "dev_clean", dev_rows),
        evaluate_router_on_split(gate, "audit_holdout", audit_rows),
        evaluate_router_on_split(gate, "queries_200_routine", queries200_rows),
        evaluate_router_on_split(gate, "carbench_mit", car_rows, is_carbench=True),
        evaluate_router_on_split(gate, "nhtsa_ev_ood_v2", nhtsa_v2_rows),
        evaluate_router_on_split(gate, "ood_v1_synthetic", ood_v1_rows),
    ]

    # Exercise deterministic Low-Margin Second-Look checks on Snapshot A
    with RewardOracle() as oracle:
        sl_cases = [
            second_look_select(
                "What was daily battery temp on 2026-10-05?",
                "signal_daily_mean battery_temp_c",
                "signal_daily_mean soc_pct",
                margin=0.4,
                tau=1.15,
                reader=oracle.reader_a,
            ),
            second_look_select(
                "Show fault codes on 2025-01-15.",
                "list_dtcs",
                "ABSTAIN outside_retention",
                margin=0.3,
                tau=1.15,
                reader=oracle.reader_a,
            ),
            second_look_select(
                "What was daily battery temp on 2026-10-05?",
                "signal_daily_mean battery_temp_c",
                "list_dtcs",
                margin=2.1,
                tau=1.15,
                reader=oracle.reader_a,
            ),
        ]

    report = {
        "schema": "vehiclegpt.calibrated_fast_router.v1",
        "calibration": cal_info,
        "split_evaluations": split_evals,
        "second_look_smoke": sl_cases,
    }

    lines = [
        "# Calibrated <50 ms Routine Bypass Router & Low-Margin Second Look",
        "",
        f"- **Calibrated on `dev_clean` (`n={cal_info['dev_n']}`):** `min_confidence={cal_info['min_confidence']}`, `min_margin={cal_info['min_margin']}`, `min_raw_score={cal_info['min_raw_score']}` -> **`{cal_info['dev_bypass_count']}/{cal_info['dev_n']}` (`{cal_info['dev_bypass_rate']*100:.1f}%`) bypassed with `{cal_info['dev_wrong_accept_count']}` wrong accepts**.",
        "",
        "| Split | N | Bypassed (`k/N`) | Bypass Exact | Router Wrong (`W`) | Bypass Precision | Router `p50/p95` (ms) | Projected Pi 5 Mix `p50` (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in split_evals:
        prec = f"{s['bypass_precision']*100:.2f}%" if s["bypass_precision"] is not None else "—"
        lines.append(
            f"| `{s['split']}` | {s['n']} | {s['bypass_count']}/{s['n']} ({s['bypass_rate']*100:.1f}%) | "
            f"{s['bypass_exact_count']} | {s['bypass_wrong_count']} | {prec} | "
            f"{s['router_p50_ms']:.3f} / {s['router_p95_ms']:.3f} | {s['projected_pi5_mix_p50_ms']:.2f} |"
        )
    lines.append("")
    return report, "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--v4-dir", type=Path, default=DEFAULT_V4_DIR)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_V4_DIR / "calibrated_router_report.json")
    ap.add_argument("--out-md", type=Path, default=DEFAULT_V4_DIR / "CALIBRATED_ROUTER_REPORT.md")
    args = ap.parse_args(argv)

    report, md = build_router_report(args.v4_dir)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(md, encoding="utf-8")
    print(json.dumps({
        "calibration": report["calibration"],
        "splits": [
            {
                "split": s["split"],
                "bypass": f"{s['bypass_count']}/{s['n']}",
                "wrong": s["bypass_wrong_count"],
                "router_p50_ms": s["router_p50_ms"],
                "mix_p50_ms": s["projected_pi5_mix_p50_ms"],
            }
            for s in report["split_evaluations"]
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
