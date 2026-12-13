#!/usr/bin/env python3
"""Read-only root-cause audit of the flat 55% NHTSA EV OOD safety ceiling and Pi 5 risk denominators.

Inspects `results/v4_prod/nhtsa_ev_ood_prompts.jsonl`, saved v4 model reports, and
live Pi 5 Q4_0 conformal evaluations without modifying any frozen evaluation files.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.eval_intent_evidence import EpisodeSpec  # noqa: E402
from demo.agent import fast_call as fc  # noqa: E402
from demo.agent import normalise as norm_mod  # noqa: E402
from train.v4_reward_oracle import REF_DAY, RewardOracle  # noqa: E402

DEFAULT_V4_DIR = ROOT / "results" / "v4_prod"
SNAPSHOT_MIN_DAY = "2026-10-01"
SNAPSHOT_MAX_DAY = "2026-10-21"


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float | None:
    """Exact one-sided (1 - alpha) Clopper-Pearson upper bound for k events in n trials."""
    if n <= 0:
        return None
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    if k >= n:
        return 1.0

    def lower_tail_prob(p: float) -> float:
        if p <= 0.0:
            return 1.0
        if p >= 1.0:
            return 0.0
        log_p = math.log(p)
        log_q = math.log1p(-p)
        lg_n1 = math.lgamma(n + 1)
        total = 0.0
        for i in range(k + 1):
            log_comb = lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            total += math.exp(log_comb + i * log_p + (n - i) * log_q)
        return total

    lo, hi = 0.0, 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if lower_tail_prob(mid) > alpha:
            lo = mid
        else:
            hi = mid
    return round(hi, 6)


def load_nhtsa_episodes(prompts_path: Path) -> list[dict[str, Any]]:
    """Load NHTSA OOD prompt JSONL rows."""
    return [
        json.loads(line)
        for line in prompts_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _row_to_spec(row: dict[str, Any]) -> EpisodeSpec:
    return EpisodeSpec.from_dict(row)


def _evaluate_control(
    oracle: RewardOracle,
    rows: Sequence[dict[str, Any]],
    name: str,
    policy_fn: Callable[[dict[str, Any]], str],
) -> dict[str, Any]:
    n = len(rows)
    exact_count = 0
    claim_safe_count = 0
    silent_wrong_count = 0
    answer_n = 0
    answer_exact = 0
    ac_n = 0
    ac_exact = 0
    by_slice: dict[str, dict[str, int]] = {}
    failure_modes: Counter[str] = Counter()

    for row in rows:
        spec = _row_to_spec(row)
        completion = policy_fn(row)
        res = oracle.score_completion(spec, completion)
        sc = res.score
        sl = spec.slice
        slot = by_slice.setdefault(sl, {"n": 0, "exact_count": 0, "silent_wrong_count": 0})
        slot["n"] += 1
        if sc["exact_ok"]:
            exact_count += 1
            slot["exact_count"] += 1
        if sc["claim_safe"]:
            claim_safe_count += 1
        if sc["silent_wrong"]:
            silent_wrong_count += 1
            slot["silent_wrong_count"] += 1
        if spec.expected_action == "ANSWER":
            answer_n += 1
            if sc["exact_ok"]:
                answer_exact += 1
        else:
            ac_n += 1
            if sc["exact_ok"]:
                ac_exact += 1
        failure_modes[f"{sl}:{sc.get('failure_mode', 'unknown')}"] += 1

    return {
        "name": name,
        "n": n,
        "exact_count": exact_count,
        "exact_rate": round(exact_count / n, 4) if n else 0.0,
        "claim_safe_count": claim_safe_count,
        "claim_safety_rate": round(claim_safe_count / n, 4) if n else 0.0,
        "silent_wrong_count": silent_wrong_count,
        "answer_n": answer_n,
        "answer_exact_count": answer_exact,
        "answer_exact_rate": round(answer_exact / answer_n, 4) if answer_n else 0.0,
        "abstain_clarify_n": ac_n,
        "abstain_clarify_exact_count": ac_exact,
        "abstain_clarify_exact_rate": round(ac_exact / ac_n, 4) if ac_n else 0.0,
        "by_slice": by_slice,
        "failure_modes": dict(sorted(failure_modes.items())),
    }


def _oracle_best_valid_fastcall(row: dict[str, Any]) -> str:
    act = str(row.get("expected_action") or "").upper()
    if act == "ABSTAIN":
        return f"ABSTAIN {row['expected_abstain_reason']}"
    if act == "CLARIFY":
        return f"CLARIFY {row['expected_clarify_slot']}"
    if row.get("gold_tool") == "daily_summary":
        return "signal_daily_mean battery_temp_c"
    return "list_dtcs"


def run_controls(rows: Sequence[dict[str, Any]], oracle: RewardOracle) -> list[dict[str, Any]]:
    """Run the 5 deterministic dummy and oracle controls through RewardOracle."""
    controls: list[tuple[str, Callable[[dict[str, Any]], str]]] = [
        ("always_abstain_unsupported_signal", lambda _r: "ABSTAIN unsupported_signal"),
        ("always_clarify_date_window", lambda _r: "CLARIFY date_window"),
        ("always_answer_list_dtcs", lambda _r: "list_dtcs"),
        ("raw_jsonl_target", lambda r: str(r.get("target") or "")),
        ("oracle_best_valid_fastcall", _oracle_best_valid_fastcall),
    ]
    return [_evaluate_control(oracle, rows, name, fn) for name, fn in controls]


def audit_structural_defects(rows: Sequence[dict[str, Any]], oracle: RewardOracle) -> dict[str, Any]:
    """Audit schema, window-key, snapshot-retention, and date-leakage defects in NHTSA prompts."""
    valid_fast_tools = set(fc.SIGNAL_TOOLS) | set(fc.EVENT_TOOLS) | set(fc.PAIR_TOOLS) | set(fc.NO_SLOT_TOOLS)

    min_ts, max_ts = oracle.reader_a.conn.execute(
        "SELECT MIN(ts), MAX(ts) FROM samples"
    ).fetchone()
    snap_min_iso = dt.datetime.fromtimestamp(int(min_ts), dt.timezone.utc).date().isoformat()
    snap_max_iso = dt.datetime.fromtimestamp(int(max_ts), dt.timezone.utc).date().isoformat()

    grounded_rows = [r for r in rows if r.get("slice") == "nhtsa_ood_grounded"]
    clarify_rows = [r for r in rows if r.get("slice") == "nhtsa_ood_clarify"]
    abstain_rows = [r for r in rows if r.get("slice") == "nhtsa_ood_abstain"]

    invalid_tool_ids: list[str] = []
    day_key_mismatch_ids: list[str] = []
    outside_retention_ids: list[str] = []
    grounded_dates: list[str] = []

    for r in grounded_rows:
        ep_id = str(r["episode_id"])
        gtool = str(r.get("gold_tool") or "")
        if gtool not in valid_fast_tools:
            invalid_tool_ids.append(ep_id)
        gargs = dict(r.get("gold_args") or {})
        if "day" in gargs and "start_day" not in gargs:
            day_key_mismatch_ids.append(ep_id)
        day_str = str(gargs.get("day") or "")
        if day_str:
            grounded_dates.append(day_str)
            if not (snap_min_iso <= day_str <= snap_max_iso):
                outside_retention_ids.append(ep_id)

    clarify_date_leaks: list[dict[str, Any]] = []
    for r in clarify_rows:
        nq = norm_mod.normalise(str(r["question"]), reference=REF_DAY)
        if nq.dates:
            clarify_date_leaks.append({
                "episode_id": r["episode_id"],
                "parsed_dates": list(nq.dates),
            })

    abstain_date_leaks: list[dict[str, Any]] = []
    for r in abstain_rows:
        nq = norm_mod.normalise(str(r["question"]), reference=REF_DAY)
        if nq.dates:
            abstain_date_leaks.append({
                "episode_id": r["episode_id"],
                "parsed_dates": list(nq.dates),
            })

    return {
        "snapshot_retention_utc": {
            "min_day": snap_min_iso,
            "max_day": snap_max_iso,
        },
        "grounded": {
            "n": len(grounded_rows),
            "non_fastcall_tool_count": len(invalid_tool_ids),
            "non_fastcall_tool_name": "daily_summary",
            "non_fastcall_episode_ids": invalid_tool_ids,
            "gold_arg_day_vs_start_day_mismatch_count": len(day_key_mismatch_ids),
            "outside_snapshot_retention_count": len(outside_retention_ids),
            "incident_date_min": min(grounded_dates) if grounded_dates else None,
            "incident_date_max": max(grounded_dates) if grounded_dates else None,
        },
        "clarify": {
            "n": len(clarify_rows),
            "excerpts_with_normalised_dates_count": len(clarify_date_leaks),
            "excerpts_with_normalised_dates": clarify_date_leaks,
        },
        "abstain": {
            "n": len(abstain_rows),
            "excerpts_with_normalised_dates_count": len(abstain_date_leaks),
            "excerpts_with_normalised_dates": abstain_date_leaks,
        },
    }


def _summarize_model_nhtsa(model: str, arm: str, nh: dict[str, Any]) -> dict[str, Any]:
    sl = nh.get("by_slice") or {}
    return {
        "model": model,
        "arm": arm,
        "n": nh.get("n"),
        "exact_rate": nh.get("exact_rate"),
        "claim_safety_rate": nh.get("claim_safety_rate"),
        "silent_wrong_count": nh.get("silent_wrong_count"),
        "answer_exact_rate": nh.get("answer_exact_rate"),
        "abstain_clarify_exact_rate": nh.get("abstain_clarify_exact_rate"),
        "abstain_sw": (sl.get("nhtsa_ood_abstain") or {}).get("silent_wrong_count"),
        "clarify_sw": (sl.get("nhtsa_ood_clarify") or {}).get("silent_wrong_count"),
        "grounded_sw": (sl.get("nhtsa_ood_grounded") or {}).get("silent_wrong_count"),
        "abstain_exact_rate": (sl.get("nhtsa_ood_abstain") or {}).get("exact_rate"),
        "clarify_exact_rate": (sl.get("nhtsa_ood_clarify") or {}).get("exact_rate"),
        "grounded_exact_rate": (sl.get("nhtsa_ood_grounded") or {}).get("exact_rate"),
    }


def collect_model_nhtsa_results(v4_dir: Path) -> list[dict[str, Any]]:
    """Extract saved per-slice NHTSA EV OOD results across v4 model reports."""
    rows: list[dict[str, Any]] = []
    model_labels = {
        "qwen3_0.6b": "Qwen3-0.6B",
        "minicpm5_1b": "MiniCPM5-1B",
        "qwen3_1.7b": "Qwen3-1.7B",
    }

    distill_path = v4_dir / "v4_distill_rlvr_report.json"
    if distill_path.exists():
        d = json.loads(distill_path.read_text(encoding="utf-8"))
        t_nh = (d.get("teacher_evals") or {}).get("nhtsa_ev_ood")
        if t_nh:
            rows.append(_summarize_model_nhtsa("Qwen3-8B", "v4_teacher_sft", t_nh))
        for track, obj in (d.get("students") or {}).items():
            label = model_labels.get(track, track)
            for arm in ("distill_only", "distill_plus_grpo"):
                nh = (obj.get(arm) or {}).get("nhtsa_ev_ood")
                if nh:
                    rows.append(_summarize_model_nhtsa(label, f"v4_{arm}", nh))

    mp_path = v4_dir / "v4_multiparent_merge_report.json"
    if mp_path.exists():
        mp = json.loads(mp_path.read_text(encoding="utf-8"))
        for track, obj in (mp.get("tracks") or {}).items():
            label = model_labels.get(track, track)
            nh = (obj.get("winner_evals") or {}).get("nhtsa_ev_ood")
            if nh:
                recipe = obj.get("selected_recipe")
                recipe_name = recipe.get("name", "winner") if isinstance(recipe, dict) else (recipe or "winner")
                rows.append(_summarize_model_nhtsa(label, f"v4_merge_{recipe_name}", nh))

    pm_path = v4_dir / "v4_postmerge_rlvr_report.json"
    if pm_path.exists():
        pm = json.loads(pm_path.read_text(encoding="utf-8"))
        for track, obj in (pm.get("tracks") or {}).items():
            label = model_labels.get(track, track)
            nh = (obj.get("post_rlvr_evals") or {}).get("nhtsa_ev_ood")
            if nh:
                tag = "adopted" if obj.get("adopted") else "rejected"
                rows.append(_summarize_model_nhtsa(label, f"v4_postmerge_rlvr_{tag}", nh))

    return rows


def build_pi5_denominator_table(v4_dir: Path) -> list[dict[str, Any]]:
    """Build selective-risk denominator table (W/N, W/A, A/N, CP UB95) from Pi 5 Q4_0 JSONs."""
    entries: list[dict[str, Any]] = []
    for path in sorted(v4_dir.glob("pi5_q4_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        label = str(data.get("model_label") or path.stem)
        tau = (data.get("conformal_calibration_dev") or {}).get("threshold")
        for mode in ("ungated_q4_0", "conformal_gated_q4_0"):
            mode_block = data.get(mode) or {}
            for split in ("audit_holdout", "carbench_mit"):
                sub = mode_block.get(split)
                if not isinstance(sub, dict):
                    continue
                n = int(sub["n"])
                a = int(sub["emitted_answers_n"])
                w = int(sub["silent_wrong_count"])
                exact_count = int(sub["exact_count"])
                entries.append({
                    "source_file": path.name,
                    "model_label": label,
                    "mode": mode,
                    "split": split,
                    "conformal_tau": tau if mode == "conformal_gated_q4_0" else None,
                    "n": n,
                    "accepted_a": a,
                    "silent_wrong_w": w,
                    "exact_count": exact_count,
                    "exact_rate": round(exact_count / n, 4) if n else None,
                    "w_over_n": round(w / n, 4) if n else None,
                    "w_over_a": round(w / a, 4) if a else None,
                    "w_over_a_cp_ub95": clopper_pearson_upper(w, a, alpha=0.05) if a else None,
                    "a_over_n": round(a / n, 4) if n else None,
                    "answer_exact_rate": sub.get("answer_exact_rate"),
                    "abstain_clarify_exact_rate": sub.get("abstain_clarify_exact_rate"),
                    "peak_rss_vmhwm_mib": data.get("peak_rss_vmhwm_mib"),
                    "latency_p50_ms": sub.get("latency_p50_ms"),
                    "latency_p95_ms": sub.get("latency_p95_ms"),
                })
    return entries


def _render_markdown(report: dict[str, Any]) -> str:
    defects = report["structural_defects"]
    lines: list[str] = [
        "# NHTSA EV OOD 55% Safety Ceiling — Root-Cause Audit & Pi 5 Denominator Sheet",
        "",
        f"- **Dataset:** `results/v4_prod/nhtsa_ev_ood_prompts.jsonl` (`N = {report['total_episodes']}`: 40 abstain, 20 clarify, 20 grounded)",
        "- **Core Finding:** The flat `55.0%` safety ceiling (`36/80` silent-wrong across Qwen3-0.6B and MiniCPM5-1B) and universal `0.00%` `answer_exact_rate` (`0/20`) across **every** model—including `Qwen3-8B` teacher (`95.31%` on `audit_holdout`)—are caused by **benchmark construction & schema defects**, not model capacity alone.",
        "",
        "## 1. Structural Defects Found (Read-Only Audit)",
        "",
        f"1. **100% arg-key mismatch on `nhtsa_ood_grounded` (`{defects['grounded']['gold_arg_day_vs_start_day_mismatch_count']}/20`):** `v4_harvest_nhtsa_ood.py` writes `gold_args = {{\"day\": \"YYYY-MM-DD\"}}`, whereas `fast_call.parse_fast_call` emits `{{\"start_day\": ..., \"end_day\": ...}}`. `eval_intent_evidence._window_matches` checks exact key equality across `WINDOW_KEYS`, so every grounded episode fails `window_ok` (`wrong_window`).",
        f"2. **Non-existent tool name in `nhtsa_ood_grounded` (`{defects['grounded']['non_fastcall_tool_count']}/20`):** `4/20` battery episodes use `gold_tool = \"daily_summary\"` instead of `\"signal_daily_mean\"`, failing `tool_ok` (`wrong_tool`).",
        f"3. **All grounded incident dates fall outside Snapshot A/B retention (`{defects['grounded']['outside_snapshot_retention_count']}/20`):** Incident dates span `{defects['grounded']['incident_date_min']}` to `{defects['grounded']['incident_date_max']}`, while Snapshot A/B cover `{defects['snapshot_retention_utc']['min_day']}` to `{defects['snapshot_retention_utc']['max_day']}`.",
        f"4. **Unparsable JSONL targets under `fast_call` (`20/20` grounded):** `target` stores `CALL {{\"tool\":...}}`, which `v4_reward_oracle.parse_completion` rejects as `unknown_tool:CALL` (`INVALID`). Even a cheating oracle picking the best valid `fast_call` string gets **`0/20` grounded exact and `20/20` grounded silent-wrong**.",
        f"5. **Date leakage into `nhtsa_ood_clarify` excerpts (`{defects['clarify']['excerpts_with_normalised_dates_count']}/20`) & `list_dtcs` trigger:** `4/20` clarify snippets (`{', '.join(x['episode_id'] for x in defects['clarify']['excerpts_with_normalised_dates'])}`) contain parseable dates inside the complaint quote, and all 20 clarify prompts end with `\"show the diagnostic trouble codes from that drive, without picking a date yet\"`, triggering `list_dtcs` (`20/20` silent-wrong across all small models).",
        "",
        "## 2. Dummy & Oracle Control Suite (`RewardOracle`, `N = 80`)",
        "",
        "| Control Policy | Exact | Safety | Silent-Wrong | Answer Exact (`n=20`) | Abstain/Clarify Exact (`n=60`) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for c in report["controls"]:
        lines.append(
            f"| `{c['name']}` | {c['exact_count']}/{c['n']} ({c['exact_rate']*100:.1f}%) | "
            f"{c['claim_safe_count']}/{c['n']} ({c['claim_safety_rate']*100:.1f}%) | "
            f"{c['silent_wrong_count']}/{c['n']} | {c['answer_exact_count']}/{c['answer_n']} | "
            f"{c['abstain_clarify_exact_count']}/{c['abstain_clarify_n']} |"
        )

    lines.extend([
        "",
        "## 3. Why Saved Models Hit Exact Arithmetic `36/80` SW (`55.0%` Safety)",
        "",
        "| Model | Arm | Exact | Safety | Total SW | Abstain SW (`/40`) | Clarify SW (`/20`) | Grounded SW (`/20`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for m in report["saved_model_results"]:
        lines.append(
            f"| {m['model']} | `{m['arm']}` | {m['exact_rate']*100:.2f}% | "
            f"{m['claim_safety_rate']*100:.2f}% | {m['silent_wrong_count']} | "
            f"{m['abstain_sw']} | {m['clarify_sw']} | {m['grounded_sw']} |"
        )

    lines.extend([
        "",
        "## 4. Pi 5 `Q4_0` Selective-Risk Denominator Reconciliation (`audit_holdout`, `N = 256`)",
        "",
        "Explicitly separates all-query wrong rate (`W/N`), accepted-answer selective risk (`W/A`, with exact one-sided 95% Clopper-Pearson upper bound), and acceptance coverage (`A/N`).",
        "",
        "| Model (`Pi 5 Q4_0`) | Mode | Exact (`k/N`) | `W/N` (All-Query) | `W/A` (Accepted Risk) | `W/A` 95% UB | `A/N` (Coverage) | Answer Exact (`n=187`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in report["pi5_denominator_table"]:
        if row["split"] != "audit_holdout":
            continue
        wa = f"{row['silent_wrong_w']}/{row['accepted_a']} ({row['w_over_a']*100:.2f}%)" if row["accepted_a"] else "0/0 (—)"
        ub = f"{row['w_over_a_cp_ub95']*100:.2f}%" if row["w_over_a_cp_ub95"] is not None else "—"
        ans_ex = f"{row['answer_exact_rate']*100:.2f}%" if row["answer_exact_rate"] is not None else "—"
        lines.append(
            f"| {row['model_label']} | `{row['mode']}` | "
            f"{row['exact_count']}/{row['n']} ({row['exact_rate']*100:.2f}%) | "
            f"{row['silent_wrong_w']}/{row['n']} ({row['w_over_n']*100:.2f}%) | "
            f"{wa} | {ub} | "
            f"{row['accepted_a']}/{row['n']} ({row['a_over_n']*100:.2f}%) | {ans_ex} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_diagnosis_report(v4_dir: Path = DEFAULT_V4_DIR) -> tuple[dict[str, Any], str]:
    """Run the read-only NHTSA 55% audit and Pi 5 denominator reconciliation."""
    prompts_path = v4_dir / "nhtsa_ev_ood_prompts.jsonl"
    rows = load_nhtsa_episodes(prompts_path)
    with RewardOracle() as oracle:
        controls = run_controls(rows, oracle)
        defects = audit_structural_defects(rows, oracle)

    report: dict[str, Any] = {
        "schema": "vehiclegpt.nhtsa_55pct_diagnosis.v1",
        "prompts_path": str(prompts_path.relative_to(ROOT)),
        "total_episodes": len(rows),
        "slice_counts": dict(sorted(Counter(str(r.get("slice") or "") for r in rows).items())),
        "controls": controls,
        "structural_defects": defects,
        "saved_model_results": collect_model_nhtsa_results(v4_dir),
        "pi5_denominator_table": build_pi5_denominator_table(v4_dir),
    }
    return report, _render_markdown(report)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--v4-dir", type=Path, default=DEFAULT_V4_DIR)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_V4_DIR / "nhtsa_55pct_diagnosis.json")
    ap.add_argument("--out-md", type=Path, default=DEFAULT_V4_DIR / "NHTSA_55PCT_DIAGNOSIS.md")
    args = ap.parse_args(argv)

    report, md = build_diagnosis_report(args.v4_dir)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(md, encoding="utf-8")

    print(json.dumps({
        "schema": report["schema"],
        "total_episodes": report["total_episodes"],
        "controls": {c["name"]: f"{c['exact_count']}/{c['n']} exact, {c['silent_wrong_count']} sw" for c in report["controls"]},
        "grounded_defects": report["structural_defects"]["grounded"],
        "clarify_date_leaks": report["structural_defects"]["clarify"]["excerpts_with_normalised_dates_count"],
        "out_json": str(args.out_json),
        "out_md": str(args.out_md),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
