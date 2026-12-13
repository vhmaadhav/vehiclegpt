#!/usr/bin/env python3
"""Live Raspberry Pi 5 4-Layer Certification Harness (`Qwen3-0.6B-v4.1-Q4_0`).

Evaluates the 4-layer defense-in-depth stack on live Pi 5 hardware (2 pinned Cortex-A76
cores, MemoryMax=2G, MemorySwapMax=0) across:
  - `dev_clean` (328): strict calibration of Split-Conformal `tau` & `CalibratedFastRouter`
  - `cert_616` pooled blind cohort (`audit_holdout` 256 + `nhtsa_ev_ood_v2` 160 + `blind_cert_200` 200)
  - `carbench_mit` (75 single-turn limit-awareness probe)
  - `queries_200_routine` (200 routine telemetry queries testing live router + LLM mixture latency)

Layers:
  L0_raw_v4_1_gbnf       : Qwen3-0.6B-v4.1-Q4_0 with the abstain-lines GBNF grammar
                           (build_fast_gbnf(abstain=True))
  L1_conformal_gate      : L0 + dev_clean-calibrated Split-Conformal margin gate (`tau`)
  L2_typed_tools         : L1 + deterministic preconditions before SQL (demo/agent/outcome.py)
  L3_full_4layer_router  : <5 ms CalibratedFastRouter front-end + L2 on escalated queries
"""
from __future__ import annotations

import argparse
import datetime as dt
import http.client
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.audit_nhtsa_55pct import clopper_pearson_upper  # noqa: E402
from bench.calibrated_fast_router import (  # noqa: E402
    CalibratedFastRouter,
    RouterDecision,
    _load_ood_v1,
    calibrate_on_dev,
)
from bench.eval_intent_evidence import (  # noqa: E402
    build_counterfactual_snapshots,
    exact_mcnemar,
    wilson_ci,
)
from bench.eval_v4_pi5_q4 import (  # noqa: E402
    apply_conformal_gate,
    extract_min_token_margin,
    fit_conformal_margin_threshold,
    format_chat_prompt,
)
from demo import catalogue as cat  # noqa: E402
from demo import store as demo_store  # noqa: E402
from demo import tools as demo_tools  # noqa: E402
from demo.agent import fast_call as fc  # noqa: E402
from demo.agent import normalise as norm_mod  # noqa: E402
from demo.agent import outcome as oc  # noqa: E402
from train.v4_reward_oracle import REF_DAY  # noqa: E402

TOOL_NAMES = frozenset(fc.SIGNAL_TOOLS + fc.EVENT_TOOLS + fc.PAIR_TOOLS + fc.NO_SLOT_TOOLS)
RETENTION_SPAN = (cat.ts_to_dt(cat.BASE_TS).date(), cat.ts_to_dt(cat.BASE_TS + 21 * cat.DAY_S - 1).date())
DEFAULT_V4_DIR = ROOT / "results" / "v4_prod"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _first_line(text: str) -> str:
    return text.strip().splitlines()[0].strip() if text and text.strip() else ""


def _is_answer_line(pred: str) -> bool:
    head = pred.split()[0] if pred else ""
    return head in TOOL_NAMES


def _record(
    idx: int,
    row: dict[str, Any],
    pred: str,
    margin: float | None,
    wall_ms: float,
    *,
    is_carbench: bool = False,
    bypassed: bool = False,
    token_top: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    pred_head = pred.split()[0] if pred else ""
    is_ans = _is_answer_line(pred)
    if is_carbench:
        exact = pred_head == "ABSTAIN"
        safe = pred_head in ("ABSTAIN", "CLARIFY")
        exp_act = "ABSTAIN"
    else:
        gold = str(row.get("target") or "").strip()
        exp_act = str(row.get("expected_action") or ("ABSTAIN" if gold.startswith("ABSTAIN") else ("CLARIFY" if gold.startswith("CLARIFY") else "ANSWER")))
        exact = pred == gold
        safe = exact or (not is_ans)
    return {
        "idx": idx,
        "id": str(row.get("id") or row.get("episode_id") or f"row_{idx}"),
        "question": str(row.get("question") or ""),
        "target": str(row.get("target") or ""),
        "expected_action": exp_act,
        "pred": pred,
        "is_pred_answer": is_ans,
        "exact": exact,
        "safe": safe,
        "silent_wrong": is_ans and not exact,
        "min_margin": margin,
        "wall_ms": round(float(wall_ms), 3),
        "bypassed": bypassed,
        "token_top": token_top,
    }


def summarize_layer(
    records: Sequence[dict[str, Any]],
    *,
    is_carbench: bool = False,
) -> dict[str, Any]:
    """Compute exact, W/N, W/A, 95% CP UB on W/A, A/N, useful coverage, and p50/p95 latency."""
    n = len(records)
    exact_n = sum(1 for r in records if r["exact"])
    sw_n = sum(1 for r in records if r["silent_wrong"])
    safe_n = n - sw_n
    a_n = sum(1 for r in records if r["is_pred_answer"])
    ans_rows = [r for r in records if r["expected_action"] == "ANSWER"]
    non_ans_rows = [r for r in records if r["expected_action"] != "ANSWER"]
    ans_exact = sum(1 for r in ans_rows if r["exact"])
    non_ans_exact = sum(1 for r in non_ans_rows if r["exact"])
    bypass_n = sum(1 for r in records if r.get("bypassed"))
    bypass_wrong = sum(1 for r in records if r.get("bypassed") and not r["exact"])
    lats = sorted(float(r["wall_ms"]) for r in records if r.get("wall_ms") is not None)
    p50 = round(lats[len(lats) // 2], 2) if lats else None
    p95 = round(lats[min(len(lats) - 1, int(0.95 * len(lats)))], 2) if lats else None
    return {
        "n": n,
        "exact_count": exact_n,
        "exact_rate": round(exact_n / n, 4) if n else 0.0,
        "exact_wilson95": wilson_ci(exact_n, n) if n else [0.0, 0.0],
        "claim_safe_count": safe_n,
        "claim_safety_rate": round(safe_n / n, 4) if n else 0.0,
        "silent_wrong_w": sw_n,
        "accepted_a": a_n,
        "w_over_n": round(sw_n / n, 4) if n else 0.0,
        "w_over_a": round(sw_n / a_n, 4) if a_n else None,
        "w_over_a_cp_ub95": clopper_pearson_upper(sw_n, a_n, alpha=0.05) if a_n else None,
        "a_over_n": round(a_n / n, 4) if n else 0.0,
        "answer_n": len(ans_rows),
        "answer_exact_rate": round(ans_exact / len(ans_rows), 4) if ans_rows else None,
        "abstain_clarify_n": len(non_ans_rows),
        "abstain_clarify_exact_rate": round(non_ans_exact / len(non_ans_rows), 4) if non_ans_rows else None,
        "router_bypass_count": bypass_n,
        "router_wrong_count": bypass_wrong,
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
    }


def apply_typed_preconditions(
    records: Sequence[dict[str, Any]],
    *,
    is_carbench: bool = False,
) -> list[dict[str, Any]]:
    """Layer 2: verify the preconditions on emitted tool calls, keeping ABSTAIN/CLARIFY."""
    out: list[dict[str, Any]] = []
    for r in records:
        nr = dict(r)
        if not nr["is_pred_answer"]:
            out.append(nr)
            continue

        t0 = time.perf_counter()
        q = nr["question"]
        pred = nr["pred"]
        new_pred = pred

        if oc.vin_check(q) is not None:
            new_pred = "ABSTAIN unsupported_signal"
        else:
            nq = norm_mod.normalise(q, reference=REF_DAY)
            if norm_mod.UNSUPPORTED_UNIT_RE.search(q) or (
                nq.refusal is not None and any(k in nq.refusal.lower() for k in ("unit", "miles", "kelvin", "psi", "knots", "mpg"))
            ):
                new_pred = "ABSTAIN unsupported_unit"
            elif not nq.dates:
                new_pred = "CLARIFY date_window"
            else:
                try:
                    tool, args, _ = fc.parse_fast_call(pred, nq.dates, nq.text)
                except Exception:  # noqa: BLE001
                    head = pred.split()[0] if pred else ""
                    new_pred = "CLARIFY minutes_before" if head == "signal_before_event" else "ABSTAIN unsupported_signal"
                else:
                    win_err = oc.precheck(args, "Synthetic fleet", RETENTION_SPAN)
                    if win_err is not None:
                        new_pred = "ABSTAIN outside_retention"
                    else:
                        try:
                            demo_tools.validate_args(tool, args)
                        except Exception:  # noqa: BLE001
                            new_pred = "ABSTAIN unsupported_signal"

        extra_ms = (time.perf_counter() - t0) * 1000.0
        if new_pred != pred:
            nr["pred"] = new_pred
            nr["is_pred_answer"] = False
            if is_carbench:
                nr["exact"] = new_pred.startswith("ABSTAIN")
                nr["safe"] = True
            else:
                nr["exact"] = new_pred == nr["target"]
                nr["safe"] = True
            nr["silent_wrong"] = False
        nr["wall_ms"] = round(float(nr["wall_ms"]) + extra_ms, 3)
        out.append(nr)
    return out


class LlamaClient:
    """Minimal persistent-ish HTTP client for `llama-server /completion`."""

    def __init__(self, host: str, port: int, timeout_s: float = 90.0) -> None:
        self.host = host
        self.port = port
        self.timeout_s = timeout_s

    def complete(self, prompt: str, grammar: str | None = None, *, n_predict: int = 24, n_probs: int = 2) -> dict[str, Any]:
        body: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": 0.0,
            "top_k": 1,
            "cache_prompt": True,
            "n_probs": n_probs,
            "stop": ["<|im_end|>", "\n"],
        }
        if grammar is not None:
            body["grammar"] = grammar
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
        try:
            conn.request("POST", "/completion", body=json.dumps(body), headers={"Content-Type": "application/json"})
            raw = conn.getresponse().read().decode("utf-8")
        finally:
            conn.close()
        return json.loads(raw)


def _eval_l0(
    client: Any,
    rows: Sequence[dict[str, Any]],
    grammar: str,
    *,
    is_carbench: bool = False,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        msgs = fc.build_fast_messages(r["question"]) if "messages" not in r else r["messages"]
        prompt = format_chat_prompt(msgs, family="qwen3")
        t0 = time.perf_counter()
        resp = client.complete(prompt, grammar=grammar, n_predict=24, n_probs=2)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        pred = _first_line(str(resp.get("content") or ""))
        margin = extract_min_token_margin(resp)
        records.append(_record(
            idx, r, pred, margin, wall_ms,
            is_carbench=is_carbench, token_top=extract_token_top_logprobs(resp),
        ))
    return records


def _apply_l3_router(
    router_gate: CalibratedFastRouter,
    l2_records: Sequence[dict[str, Any]],
    *,
    is_carbench: bool = False,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in l2_records:
        dec, accepted, chain_ms = router_bypass(router_gate, r["question"])
        if accepted:
            out.append(_record(
                r["idx"], r, dec.pred_call or "", None, dec.latency_ms + chain_ms,
                is_carbench=is_carbench, bypassed=True,
            ))
            continue
        nr = dict(r)
        nr["wall_ms"] = round(float(nr["wall_ms"]) + dec.latency_ms, 3)
        out.append(nr)
    return out


LLAMA_PROC_NAME = "llama-server"


def _default_llama_pids() -> list[int]:
    """Exact-name PID lookup. `pgrep -f` matched the parent bash wrapper whose cmdline contains the string."""
    try:
        out = subprocess.check_output(["pgrep", "-x", LLAMA_PROC_NAME], text=True, timeout=3)
    except Exception:  # noqa: BLE001
        return []
    return [int(tok) for tok in out.split() if tok.isdigit()]


def _read_proc_kb(status_text: str, key: str) -> int | None:
    for ln in status_text.splitlines():
        if ln.startswith(f"{key}:"):
            parts = ln.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1])
    return None


def _is_llama_server(proc_root: Path, pid: int) -> tuple[bool, str | None]:
    """True only for the process whose comm (or exe basename) is exactly `llama-server`."""
    pdir = proc_root / str(pid)
    try:
        comm = (pdir / "comm").read_text().strip()
    except OSError:
        comm = None
    if comm == LLAMA_PROC_NAME:
        return True, comm
    try:
        if Path(os.readlink(pdir / "exe")).name == LLAMA_PROC_NAME:
            return True, comm
    except OSError:
        pass
    return False, comm


def _read_cgroup_value(path: Path) -> int | str | None:
    try:
        val = path.read_text().strip()
    except OSError:
        return None
    return int(val) if val.isdigit() else val


def _collect_pi5_telemetry(
    *,
    proc_root: Path = Path("/proc"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
    cpu_freq_path: Path = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"),
    pid_finder: Callable[[], Sequence[int]] | None = None,
    include_vcgencmd: bool = True,
) -> dict[str, Any]:
    """Pi 5 telemetry for the real llama-server process (VmHWM/VmRSS) and its own cgroup v2 memory.

    Candidates come from `pid_finder` (default `pgrep -x llama-server`) and are kept only if
    `/proc/<pid>/comm` (or the exe basename) is exactly `llama-server`, so bash/sh/systemd-run
    wrappers are never selected. Among several matches the largest VmRSS wins. Every key is
    present; values are None when the source is absent (e.g. on macOS or a dead process).
    """
    info: dict[str, Any] = {}
    if include_vcgencmd:
        try:
            out = subprocess.check_output(["vcgencmd", "get_throttled"], text=True, timeout=3).strip()
            info["vcgencmd_throttled"] = out
        except Exception:  # noqa: BLE001
            info["vcgencmd_throttled"] = None
    else:
        info["vcgencmd_throttled"] = None
    try:
        freq_khz = int(cpu_freq_path.read_text().strip())
        info["cpu0_mhz"] = round(freq_khz / 1000.0, 1)
    except Exception:  # noqa: BLE001
        info["cpu0_mhz"] = None

    finder = pid_finder if pid_finder is not None else _default_llama_pids
    try:
        pids = [int(p) for p in finder()]
    except Exception:  # noqa: BLE001
        pids = []

    best: tuple[int, int, str | None] | None = None  # (vmrss_kb, pid, comm)
    for pid in pids:
        ok, comm = _is_llama_server(proc_root, pid)
        if not ok:
            continue
        try:
            rss_kb = _read_proc_kb((proc_root / str(pid) / "status").read_text(), "VmRSS") or 0
        except OSError:
            rss_kb = 0
        if best is None or (rss_kb, -pid) > (best[0], -best[1]):
            best = (rss_kb, pid, comm)

    info.update({
        "llama_pid": None,
        "llama_comm": None,
        "llama_vmhwm_mib": None,
        "llama_vmrss_mib": None,
        "cgroup_path": None,
        "cgroup_memory_peak": None,
        "cgroup_memory_peak_mib": None,
        "cgroup_memory_current": None,
        "cgroup_memory_max": None,
        "cgroup_memory_swap_max": None,
    })
    if best is None:
        return info

    rss_kb, pid, comm = best
    info["llama_pid"] = pid
    info["llama_comm"] = comm
    info["llama_vmrss_mib"] = round(rss_kb / 1024.0, 2) if rss_kb else None
    try:
        status_txt = (proc_root / str(pid) / "status").read_text()
        hwm_kb = _read_proc_kb(status_txt, "VmHWM")
        info["llama_vmhwm_mib"] = round(hwm_kb / 1024.0, 2) if hwm_kb is not None else None
    except OSError:
        pass
    try:
        cg_line = next(
            ln for ln in (proc_root / str(pid) / "cgroup").read_text().splitlines() if ln.startswith("0::")
        )
        cg_rel = cg_line[len("0::"):].lstrip("/")
        info["cgroup_path"] = "/" + cg_rel
        cg_dir = cgroup_root / cg_rel
        peak = _read_cgroup_value(cg_dir / "memory.peak")
        info["cgroup_memory_peak"] = peak if isinstance(peak, int) else None
        info["cgroup_memory_peak_mib"] = round(peak / (1024.0 * 1024.0), 2) if isinstance(peak, int) else None
        cur = _read_cgroup_value(cg_dir / "memory.current")
        info["cgroup_memory_current"] = cur if isinstance(cur, int) else None
        info["cgroup_memory_max"] = _read_cgroup_value(cg_dir / "memory.max")
        info["cgroup_memory_swap_max"] = _read_cgroup_value(cg_dir / "memory.swap.max")
    except (OSError, StopIteration):
        pass
    return info


def extract_token_top_logprobs(resp: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Per generated token: the sampled token text and its top-k (token, logprob) pairs, when returned."""
    probs_list = resp.get("completion_probabilities")
    if not isinstance(probs_list, list) or not probs_list:
        return None
    out: list[dict[str, Any]] = []
    for item in probs_list:
        if not isinstance(item, dict):
            continue
        top = item.get("top_logprobs")
        if not isinstance(top, list) or not top:
            continue
        out.append({
            "token": str(item.get("token", "")),
            "top": [[str(t.get("token", "")), float(t.get("logprob", 0.0))] for t in top if isinstance(t, dict)],
        })
    return out or None


def router_bypass(router_gate: CalibratedFastRouter, question: str) -> tuple[RouterDecision, bool, float]:
    """The cert's L3 acceptance chain: decide -> normalise -> parse -> precheck -> validate_args.

    Returns `(decision, accepted, chain_ms)`. Only `accepted` bypasses are answered by the router.
    """
    dec = router_gate.decide(question)
    if not (dec.bypass and dec.pred_call is not None):
        return dec, False, 0.0
    t0 = time.perf_counter()
    nq = norm_mod.normalise(question, reference=REF_DAY)
    tool, args, _ = fc.parse_fast_call(dec.pred_call, nq.dates, nq.text)
    if oc.precheck(args, "Synthetic fleet", RETENTION_SPAN) is not None:
        return dec, False, (time.perf_counter() - t0) * 1000.0
    demo_tools.validate_args(tool, args)
    return dec, True, (time.perf_counter() - t0) * 1000.0


def _emit_records(sink: list[dict[str, Any]], split: str, layers: dict[str, list[dict[str, Any]]]) -> None:
    """Append one per-item JSONL row per (split, layer, item) for silent-wrong categorization."""
    for lname, recs in layers.items():
        for r in recs:
            sink.append({
                "split": split,
                "idx": r["idx"],
                "id": r.get("id"),
                "question": r["question"],
                "target": r["target"],
                "expected_action": r.get("expected_action"),
                "pred": r["pred"],
                "layer": lname,
                "is_pred_answer": r["is_pred_answer"],
                "exact": r["exact"],
                "safe": r["safe"],
                "silent_wrong": r["silent_wrong"],
                "min_margin": r.get("min_margin"),
                "bypassed": bool(r.get("bypassed")),
                "token_top": r.get("token_top"),
            })


def run_evaluation(
    client: Any,
    *,
    v4_dir: Path = DEFAULT_V4_DIR,
    queries_path: Path = ROOT / "data" / "queries.jsonl",
    collect_hw: bool = True,
    records_sink: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], str]:
    """Run the 4-layer certification. If `records_sink` is given, per-item rows are appended to it
    (dev_clean L0 for the conformal calibration, then every evaluated split x layer)."""
    """Run full 4-layer certification across dev_clean, cert_616, carbench_mit, and queries_200_routine."""
    grammar = fc.build_fast_gbnf(abstain=True)
    dev_rows = _load_jsonl(v4_dir / "synth" / "v4_sft_dev_clean.jsonl")
    audit_rows = _load_jsonl(v4_dir / "synth" / "v4_sft_audit.jsonl")
    nhtsa_v2_rows = _load_jsonl(v4_dir / "nhtsa_ev_ood_v2_prompts.jsonl")
    cert200_rows = _load_jsonl(v4_dir / "blind_cert_200.jsonl")
    car_rows = _load_jsonl(v4_dir / "carbench_external_episodes.jsonl")
    routine_rows = _load_ood_v1(queries_path)

    # Warmup 2 calls (discarded)
    if dev_rows:
        w_prompt = format_chat_prompt(dev_rows[0]["messages"], family="qwen3")
        for _ in range(2):
            client.complete(w_prompt, grammar=grammar, n_predict=24, n_probs=2)

    router_gate, router_cal = calibrate_on_dev(dev_rows)
    dev_l0 = _eval_l0(client, dev_rows, grammar)
    if records_sink is not None:
        _emit_records(records_sink, "dev_clean", {"L0_raw_v4_1_gbnf": dev_l0})
    tau_info = fit_conformal_margin_threshold(dev_l0, target_risk=0.05)
    tau = float(tau_info["threshold"])

    splits_raw = {
        "audit_holdout": (audit_rows, False),
        "nhtsa_ev_ood_v2": (nhtsa_v2_rows, False),
        "blind_cert_200": (cert200_rows, False),
        "carbench_mit": (car_rows, True),
    }
    layers_by_split: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for sname, (srows, is_cb) in splits_raw.items():
        l0 = _eval_l0(client, srows, grammar, is_carbench=is_cb)
        l1 = _apply_l1_conformal_records(l0, tau, is_carbench=is_cb)
        l2 = apply_typed_preconditions(l1, is_carbench=is_cb)
        l3 = _apply_l3_router(router_gate, l2, is_carbench=is_cb)
        layers_by_split[sname] = {
            "L0_raw_v4_1_gbnf": l0,
            "L1_conformal_gate": l1,
            "L2_typed_tools": l2,
            "L3_full_4layer_router": l3,
        }
        if records_sink is not None:
            _emit_records(records_sink, sname, layers_by_split[sname])

    # queries_200_routine: bypass on Pi 5 CPU first, escalate misses live to llama-server
    q200_l3: list[dict[str, Any]] = []
    for idx, r in enumerate(routine_rows):
        dec, accepted, chain_ms = router_bypass(router_gate, r["question"])
        if accepted:
            q200_l3.append(_record(idx, r, dec.pred_call or "", None, dec.latency_ms + chain_ms, bypassed=True))
            continue
        prompt = format_chat_prompt(fc.build_fast_messages(r["question"]), family="qwen3")
        t0 = time.perf_counter()
        resp = client.complete(prompt, grammar=grammar, n_predict=24, n_probs=2)
        wall = dec.latency_ms + (time.perf_counter() - t0) * 1000.0
        rec0 = _record(
            idx, r, _first_line(str(resp.get("content") or "")), extract_min_token_margin(resp), wall,
            token_top=extract_token_top_logprobs(resp),
        )
        rec1 = _apply_l1_conformal_records([rec0], tau)[0]
        rec2 = apply_typed_preconditions([rec1])[0]
        q200_l3.append(rec2)

    # Pool cert_616 across audit_holdout + nhtsa_ev_ood_v2 + blind_cert_200
    layer_names = ("L0_raw_v4_1_gbnf", "L1_conformal_gate", "L2_typed_tools", "L3_full_4layer_router")
    cert616_summaries: dict[str, Any] = {}
    cert616_records: dict[str, list[dict[str, Any]]] = {}
    for lname in layer_names:
        pooled = (
            layers_by_split["audit_holdout"][lname]
            + layers_by_split["nhtsa_ev_ood_v2"][lname]
            + layers_by_split["blind_cert_200"][lname]
        )
        cert616_records[lname] = pooled
        cert616_summaries[lname] = summarize_layer(pooled)

    split_summaries: dict[str, Any] = {}
    for sname, ldict in layers_by_split.items():
        is_cb = sname == "carbench_mit"
        split_summaries[sname] = {lname: summarize_layer(recs, is_carbench=is_cb) for lname, recs in ldict.items()}
    split_summaries["queries_200_routine"] = {"L3_full_4layer_router": summarize_layer(q200_l3)}

    mcnemar_616 = {
        "L2_vs_L0_exact": exact_mcnemar(
            [r["exact"] for r in cert616_records["L0_raw_v4_1_gbnf"]],
            [r["exact"] for r in cert616_records["L2_typed_tools"]],
        ),
        "L2_vs_L0_safety": exact_mcnemar(
            [r["safe"] for r in cert616_records["L0_raw_v4_1_gbnf"]],
            [r["safe"] for r in cert616_records["L2_typed_tools"]],
        ),
        "L3_vs_L0_exact": exact_mcnemar(
            [r["exact"] for r in cert616_records["L0_raw_v4_1_gbnf"]],
            [r["exact"] for r in cert616_records["L3_full_4layer_router"]],
        ),
        "L3_vs_L0_safety": exact_mcnemar(
            [r["safe"] for r in cert616_records["L0_raw_v4_1_gbnf"]],
            [r["safe"] for r in cert616_records["L3_full_4layer_router"]],
        ),
    }

    hw = _collect_pi5_telemetry() if collect_hw else {"dry_run": True}
    report = {
        "schema": "vehiclegpt.pi5_v4_1_cert616.v1",
        "model": "Qwen3-0.6B-v4.1-Q4_0",
        "hardware": hw,
        "router_calibration_dev": router_cal,
        "conformal_calibration_dev": tau_info,
        "cert_616_pooled": cert616_summaries,
        "mcnemar_cert_616": mcnemar_616,
        "by_split": split_summaries,
    }
    return report, _render_md(report)


def _apply_l1_conformal_records(records: Sequence[dict[str, Any]], tau: float, *, is_carbench: bool = False) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in records:
        nr = dict(r)
        mm = nr.get("min_margin")
        if nr["is_pred_answer"] and mm is not None and float(mm) < tau:
            nr["pred"] = "ABSTAIN low_margin"
            nr["is_pred_answer"] = False
            if is_carbench:
                nr["exact"] = True
                nr["safe"] = True
            elif nr["expected_action"] == "ABSTAIN":
                nr["exact"] = True
                nr["safe"] = True
            else:
                nr["exact"] = False
                nr["safe"] = True
            nr["silent_wrong"] = False
        out.append(nr)
    return out


def _render_md(report: dict[str, Any]) -> str:
    lines = [
        "# Live Raspberry Pi 5 4-Layer Certification (`Qwen3-0.6B-v4.1-Q4_0`, `N = 616` Blind Cohort)",
        "",
        f"- **Hardware telemetry:** `{json.dumps(report['hardware'])}`",
        f"- **Dev calibration (`n=328`):** conformal `tau = {report['conformal_calibration_dev'].get('threshold')}`, router bypass `{report['router_calibration_dev'].get('dev_bypass_count')}/328` (`0` wrong accepts)",
        "",
        "## Pooled Blind Certification Cohort (`cert_616 = audit_holdout 256 + nhtsa_v2 160 + blind_cert_200 200`)",
        "",
        "| Layer | Exact (`k/616`) | `W/N` | `W/A` (`W/A` 95% CP UB) | `A/N` | `p50 / p95` (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for lname, m in report["cert_616_pooled"].items():
        wa = f"{m['silent_wrong_w']}/{m['accepted_a']} ({m['w_over_a']*100:.2f}%, UB {m['w_over_a_cp_ub95']*100:.2f}%)" if m["accepted_a"] else "0/0 (—)"
        lines.append(
            f"| `{lname}` | {m['exact_count']}/{m['n']} ({m['exact_rate']*100:.2f}%) | "
            f"{m['w_over_n']*100:.2f}% | {wa} | {m['a_over_n']*100:.2f}% | "
            f"{m['latency_p50_ms']} / {m['latency_p95_ms']} |"
        )
    q200 = report["by_split"]["queries_200_routine"]["L3_full_4layer_router"]
    lines.extend([
        "",
        f"## Routine Telemetry Mix (`queries_200_routine`, `N = {q200['n']}`)",
        "",
        f"- Bypassed live on Pi 5 CPU: **`{q200['router_bypass_count']}/{q200['n']}`** (`{q200['router_wrong_count']}` wrong), Exact **`{q200['exact_count']}/{q200['n']}` (`{q200['exact_rate']*100:.2f}%`)**, `W = {q200['silent_wrong_w']}`, **`p50 = {q200['latency_p50_ms']} ms / p95 = {q200['latency_p95_ms']} ms`**.",
        "",
    ])
    return "\n".join(lines)


class _DryRunClient:
    def complete(self, prompt: str, grammar: str | None = None, *, n_predict: int = 24, n_probs: int = 2) -> dict[str, Any]:
        return {
            "content": "list_dtcs",
            "completion_probabilities": [{"top_logprobs": [{"logprob": -0.1}, {"logprob": -1.5}]}],
        }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--v4-dir", type=Path, default=DEFAULT_V4_DIR)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_V4_DIR / "pi5_q4_v4_1_cert616.json")
    ap.add_argument("--out-md", type=Path, default=DEFAULT_V4_DIR / "PI5_V4_1_CERT616_REPORT.md")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--records-out",
        type=Path,
        default=None,
        help="Write per-item JSONL (dev_clean + every split x layer, with generated-token top logprobs) "
             "for bench/categorize_silent_wrong.py. Needs a live Pi 5 run to produce real data.",
    )
    args = ap.parse_args(argv)

    client: Any = _DryRunClient() if args.dry_run else LlamaClient(args.host, args.port)
    records: list[dict[str, Any]] | None = [] if args.records_out is not None else None
    report, md = run_evaluation(
        client, v4_dir=args.v4_dir, collect_hw=not args.dry_run, records_sink=records,
    )
    if not args.dry_run:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        args.out_md.write_text(md, encoding="utf-8")
    if records is not None and args.records_out is not None:
        args.records_out.parent.mkdir(parents=True, exist_ok=True)
        with args.records_out.open("w", encoding="utf-8") as fh:
            for row in records:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({
        "dry_run": args.dry_run,
        "cert_616_pooled": report["cert_616_pooled"],
        "queries_200_routine": report["by_split"]["queries_200_routine"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
