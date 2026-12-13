#!/usr/bin/env python3
"""Audit the CalibratedFastRouter L3 bypass on every committed suite at the shipped thresholds.

Reproduces the cert's acceptance chain (`bench.eval_v4_1_cert_pi5.router_bypass`: decide ->
normalise -> parse -> precheck -> validate_args) once with the pre-fix router
(`revision_filter=False`) and once with the shipped router, and reports per suite:

  * bypass count and wrong-accept count (non-CAR-bench: pred != target; CAR-bench: every
    bypass is wrong, because the probe expects ABSTAIN),
  * the cross-check against `results/v4_prod/pi5_q4_v4_1_cert616.json` (`router_bypass_count`,
    `router_wrong_count`) for the splits that the cert covers,
  * the coverage cost (bypasses removed) and which removed bypasses were correct or wrong.

`dev_clean` and `audit_holdout` are local-only datasets: when present (the data owner's
checkout) they are evaluated and `calibrate_on_dev` is re-run with the `revision_cue`
rule (recorded under `dev_clean_recalibration`); otherwise they are reported as
unavailable. Thresholds are read from the cert JSON (`router_calibration_dev`), never
re-tuned here.

Usage:
    .venv/bin/python bench/audit_router_mismatch.py [--out-json PATH]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.calibrated_fast_router import (  # noqa: E402
    _REVISION_CUE_RE,
    CalibratedFastRouter,
    _load_jsonl,
    _load_ood_v1,
)
from bench.eval_v4_1_cert_pi5 import DEFAULT_V4_DIR, router_bypass  # noqa: E402
from demo.intent_router import get_router  # noqa: E402

CERT_JSON = DEFAULT_V4_DIR / "pi5_q4_v4_1_cert616.json"
DEFAULT_OUT = DEFAULT_V4_DIR / "router_mismatch_audit.json"
SCHEMA = "vehiclegpt.router_mismatch_audit.v1"


def shipped_thresholds(cert_path: Path = CERT_JSON) -> dict[str, float]:
    cal = json.loads(cert_path.read_text(encoding="utf-8"))["router_calibration_dev"]
    return {
        "min_confidence": float(cal["min_confidence"]),
        "min_margin": float(cal["min_margin"]),
        "min_raw_score": float(cal["min_raw_score"]),
    }


def _suite_loaders() -> list[tuple[str, Callable[[], list[dict[str, Any]]], bool, str]]:
    """(name, loader, is_carbench, source_path_for_report)."""
    v4 = DEFAULT_V4_DIR
    return [
        ("dev_clean", lambda: _load_jsonl(v4 / "synth" / "v4_sft_dev_clean.jsonl"), False,
         "results/v4_prod/synth/v4_sft_dev_clean.jsonl"),
        ("audit_holdout", lambda: _load_jsonl(v4 / "synth" / "v4_sft_audit.jsonl"), False,
         "results/v4_prod/synth/v4_sft_audit.jsonl"),
        ("queries_200_routine", lambda: _load_ood_v1(ROOT / "data" / "queries.jsonl"), False,
         "data/queries.jsonl"),
        ("nhtsa_ev_ood_v2", lambda: _load_jsonl(v4 / "nhtsa_ev_ood_v2_prompts.jsonl"), False,
         "results/v4_prod/nhtsa_ev_ood_v2_prompts.jsonl"),
        ("carbench_mit", lambda: _load_jsonl(v4 / "carbench_external_episodes.jsonl"), True,
         "results/v4_prod/carbench_external_episodes.jsonl"),
        ("blind_cert_200", lambda: _load_jsonl(v4 / "blind_cert_200.jsonl"), False,
         "results/v4_prod/blind_cert_200.jsonl"),
        ("ood_v1_synthetic", lambda: _load_ood_v1(ROOT / "bench" / "ood_r2" / "ood_v1.jsonl"), False,
         "bench/ood_r2/ood_v1.jsonl"),
    ]


# Cert JSON `by_split` key for the L3 layer, where the cert covers the suite.
_CERT_KEYS = {
    "queries_200_routine": ("queries_200_routine", None),
    "nhtsa_ev_ood_v2": ("nhtsa_ev_ood_v2", "L3_full_4layer_router"),
    "carbench_mit": ("carbench_mit", "L3_full_4layer_router"),
    "blind_cert_200": ("blind_cert_200", "L3_full_4layer_router"),
}


def audit_suite(gate: CalibratedFastRouter, rows: Sequence[dict[str, Any]], *, is_carbench: bool) -> dict[str, Any]:
    accepted_idx: list[int] = []
    wrong_items: list[dict[str, Any]] = []
    escalations: Counter[str] = Counter()
    errors = 0
    for idx, r in enumerate(rows):
        question = str(r.get("question") or "")
        try:
            dec, accepted, _ = router_bypass(gate, question)
        except Exception:  # noqa: BLE001
            errors += 1
            continue
        if not accepted:
            escalations[dec.escalate_reason or "llm_escalate_after_chain"] += 1
            continue
        accepted_idx.append(idx)
        target = str(r.get("target") or "").strip()
        is_correct = (not is_carbench) and dec.pred_call == target
        if not is_correct:
            wrong_items.append({
                "idx": idx,
                "id": r.get("id") or r.get("episode_id"),
                "pred": dec.pred_call,
                "target": target,
                "revision_cue_in_question": bool(_REVISION_CUE_RE.search(question)),
            })
    return {
        "n": len(rows),
        "bypass_count": len(accepted_idx),
        "wrong_count": len(wrong_items),
        "chain_errors": errors,
        "accepted_idx": accepted_idx,
        "wrong_items": wrong_items,
        "escalate_reasons": dict(escalations.most_common()),
    }


def build_audit(cert_path: Path = CERT_JSON) -> dict[str, Any]:
    thr = shipped_thresholds(cert_path)
    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    cert_by_split = cert["by_split"]

    trained = get_router()
    gate_before = CalibratedFastRouter(trained, **thr, revision_filter=False)
    gate_after = CalibratedFastRouter(trained, **thr, revision_filter=True)

    suites_out: dict[str, Any] = {}
    for name, loader, is_cb, src in _suite_loaders():
        if not (ROOT / src).exists():
            suites_out[name] = {"status": "unavailable_in_checkout", "source": src}
            continue
        rows = loader()
        before = audit_suite(gate_before, rows, is_carbench=is_cb)
        after = audit_suite(gate_after, rows, is_carbench=is_cb)
        removed = sorted(set(before["accepted_idx"]) - set(after["accepted_idx"]))
        removed_wrong = sum(1 for i in removed if i in {w["idx"] for w in before["wrong_items"]})
        entry: dict[str, Any] = {
            "status": "evaluated",
            "source": src,
            "n": len(rows),
            "before": {k: before[k] for k in ("bypass_count", "wrong_count", "chain_errors")},
            "after": {k: after[k] for k in ("bypass_count", "wrong_count", "chain_errors")},
            "coverage_lost_bypasses": len(removed),
            "coverage_lost_correct": len(removed) - removed_wrong,
            "coverage_lost_wrong": removed_wrong,
            "wrong_items_before": before["wrong_items"],
            "wrong_items_after": after["wrong_items"],
            "after_escalate_reasons": after["escalate_reasons"],
        }
        if name in _CERT_KEYS:
            split_key, layer = _CERT_KEYS[name]
            ref = cert_by_split[split_key][layer] if layer else cert_by_split[split_key]["L3_full_4layer_router"]
            entry["cert_json_reference"] = {
                "router_bypass_count": ref["router_bypass_count"],
                "router_wrong_count": ref["router_wrong_count"],
            }
            entry["matches_cert_json_before"] = (
                before["bypass_count"] == ref["router_bypass_count"]
                and before["wrong_count"] == ref["router_wrong_count"]
            )
        suites_out[name] = entry

    for name in ("dev_clean", "audit_holdout"):
        suites_out.setdefault(name, {"status": "unavailable_in_checkout"})

    evaluated = [s for s in suites_out.values() if s.get("status") == "evaluated"]
    dev_available = suites_out["dev_clean"].get("status") == "evaluated"
    dev_recalibration: dict[str, Any] = {"status": "pending_data_owner"}
    if dev_available:
        # Re-run calibrate_on_dev (revision_cue rule active, default revision_filter=True) on the
        # local dev_clean and record it: thresholds must come out unchanged, wrong accepts 0.
        from bench.calibrated_fast_router import calibrate_on_dev  # local import: dev file may be absent

        dev_rows = _load_jsonl(DEFAULT_V4_DIR / "synth" / "v4_sft_dev_clean.jsonl")
        _, cal = calibrate_on_dev(dev_rows)
        dev_recalibration = {
            "status": "rerun_with_revision_cue",
            "result": cal,
            "thresholds_unchanged_from_shipped": (
                cal["min_confidence"], cal["min_margin"], cal["min_raw_score"]
            ) == (thr["min_confidence"], thr["min_margin"], thr["min_raw_score"]),
        }
    return {
        "schema": SCHEMA,
        "thresholds_shipped": thr,
        "cert_json": str(cert_path.relative_to(ROOT)),
        "rule_added": {
            "name": "revision_cue",
            "class": "self-correction / retracted clause",
            "pattern": _REVISION_CUE_RE.pattern,
            "placement": "CalibratedFastRouter.decide, right after the long/narrative check",
            "effect": "escalate to LLM; never adds a bypass",
        },
        "numeric_thresholds_changed": False,
        "blind_cert_200_spent_for_router_decisions": True,
        "dev_clean_recalibration_pending_data_owner": not dev_available,
        "dev_clean_recalibration": dev_recalibration,
        "suites": suites_out,
        "totals_after": {
            "suites_evaluated": len(evaluated),
            "wrong_accepts_after": sum(s["after"]["wrong_count"] for s in evaluated),
            "wrong_accepts_before": sum(s["before"]["wrong_count"] for s in evaluated),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cert-json", type=Path, default=CERT_JSON)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    audit = build_audit(args.cert_json)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary = {
        name: (
            {"bypass": f"{s['before']['bypass_count']}->{s['after']['bypass_count']}",
             "wrong": f"{s['before']['wrong_count']}->{s['after']['wrong_count']}"}
            if s.get("status") == "evaluated" else s["status"]
        )
        for name, s in audit["suites"].items()
    }
    print(json.dumps({"totals_after": audit["totals_after"], "per_suite": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
