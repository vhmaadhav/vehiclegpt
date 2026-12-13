#!/usr/bin/env python3
"""WF1 Official CAR-bench Modal Evaluation Runner for VehicleGPT.

Evaluates sub-1B open-weight models (`Qwen/Qwen3-0.6B`, Apache-2.0) on the official
CAR-bench test split (`github.com/CAR-bench/car-bench` @ `ce6dc9d08f4ff81eb4c1a5c317aff25112ee950b`,
125 tasks x 3 trials = 375 episodes: 50 base + 50 hallucination + 25 disambiguation):

- Arm A (`stock_qwen3_0.6b`): Stock `Qwen/Qwen3-0.6B` via official CAR-bench `ToolCallingAgent`
- Arm B (`vehiclegpt_0.6b_verified`): `Qwen/Qwen3-0.6B` + `VehicleGPTCarBenchAgent`
  (Policy-as-Code 19-policy verifier + capability-grounding gate + domain tool filter + 1-shot repair)
- Calibration Anchor (`qwen3_32b_thinking_anchor`): `Qwen/Qwen3-32B` (thinking) on `A100-80GB`
  to calibrate `gemini-3-flash-preview` simulator parity against published `Qwen3-32b` (31% Avg Pass^3)
- Optional Arm C (`vehiclegpt_0.6b_sft_verified`): Decontaminated CAR-bench TRAIN-only LoRA SFT
  on `Qwen/Qwen3-0.6B` + `VehicleGPTCarBenchAgent`

User Simulator & Policy Evaluator:
- Default (`gemini`): `gemini-3-flash-preview` (`user_thinking=True`) via Modal secret `carbench-gemini`.
- Optional (`local_vllm`): Self-hosted open-weight vLLM fallback.

All saved outputs are scrubbed of any API keys / tokens.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import pathlib
import random
import subprocess
import sys
import time
from collections import defaultdict
from math import comb, sqrt
from typing import Any, Dict, List, Optional, Tuple

import modal

CARBENCH_REPO = "https://github.com/CAR-bench/car-bench"
CARBENCH_COMMIT = "ce6dc9d08f4ff81eb4c1a5c317aff25112ee950b"
CAR_BENCH_DIR = "/opt/car-bench"
VLLM_VERSION = "0.34.0"
AGENT_PORT = 8000
GEMINI_USER_MODEL = "gemini-3-flash-preview"
TASK_TYPES = ("base", "hallucination", "disambiguation")
ROOT = pathlib.Path(__file__).resolve().parents[1]

# Modal approximate on-demand GPU hourly rates (USD/hr) for transparent spend reporting
GPU_USD_PER_HOUR = {
    "A10G": 1.10,
    "L40S": 1.95,
    "A100-80GB": 2.50,
    "H100": 3.95,
}

app = modal.App("vehiclegpt-wf1-carbench")
results_vol = modal.Volume.from_name("carbench-results", create_if_missing=True)
hf_cache_vol = modal.Volume.from_name("carbench-hf-cache", create_if_missing=True)
native_vol = modal.Volume.from_name("carbench-native", create_if_missing=True)
SECRETS = [modal.Secret.from_name("carbench-gemini")]

# Exact base layers matching `carbench/modal_carbench.py` for instant Modal image cache hit!
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(f"vllm=={VLLM_VERSION}", "openai>=1.40", "huggingface_hub")
    .run_commands(
        f"git clone {CARBENCH_REPO} {CAR_BENCH_DIR}",
        f"cd {CAR_BENCH_DIR} && git checkout {CARBENCH_COMMIT} && pip install -e .",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "0", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(
        str(ROOT / "bench" / "carbench_agent"),
        remote_path="/opt/vehiclegpt/bench/carbench_agent",
    )
)


def wilson_ci(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    zz = z * z / n
    mid = (p + zz / 2.0) / (1.0 + zz)
    half = z * sqrt(p * (1.0 - p) / n + zz / (4.0 * n)) / (1.0 + zz)
    return (round(max(0.0, mid - half), 4), round(min(1.0, mid + half), 4))


def _scrub_obj(obj: Any, secrets: List[str]) -> Any:
    """Recursively replace any secret string with <REDACTED>."""
    active = [s for s in secrets if s and len(s) >= 8]
    if not active:
        return obj
    if isinstance(obj, str):
        out = obj
        for s in active:
            if s in out:
                out = out.replace(s, "<REDACTED>")
        return out
    if isinstance(obj, list):
        return [_scrub_obj(x, active) for x in obj]
    if isinstance(obj, dict):
        return {k: _scrub_obj(v, active) for k, v in obj.items()}
    return obj


def _scrub_tree(root: pathlib.Path, secrets: List[str]) -> int:
    active = [s.encode("utf-8") for s in secrets if s and len(s) >= 8]
    if not active or not root.exists():
        return 0
    changed = 0
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        raw = p.read_bytes()
        new = raw
        for sb in active:
            if sb in new:
                new = new.replace(sb, b"<REDACTED>")
        if new != raw:
            p.write_bytes(new)
            changed += 1
    return changed


def _compute_pass_k(results_dicts: List[Dict[str, Any]], max_k: int) -> Dict[str, Any]:
    by_task: Dict[str, List[float]] = defaultdict(list)
    errors = 0
    submetrics: Dict[str, List[float]] = defaultdict(list)
    end_kw_counts: Dict[str, int] = defaultdict(int)
    aut_pol_err_eps = 0
    llm_pol_err_eps = 0
    tool_exec_err_eps = 0

    for r in results_dicts:
        tid = str(r.get("task_id", r.get("task_index")))
        rew = float(r.get("reward", 0.0))
        by_task[tid].append(rew)
        info = r.get("info") or {}
        if "error" in info:
            errors += 1
        ri = info.get("reward_info") or {}
        if isinstance(ri, dict):
            ri_sub = ri.get("info") if isinstance(ri.get("info"), dict) else ri
            for key in (
                "r_actions_final",
                "r_actions_intermediate",
                "r_tool_subset",
                "r_tool_execution",
                "r_policy",
                "r_user_end_conversation",
            ):
                val = ri_sub.get(key)
                if val is not None:
                    submetrics[key].append(1.0 if float(val) >= 1.0 - 1e-6 else 0.0)
            kw = ri_sub.get("end_conversation_keyword")
            if kw:
                end_kw_counts[str(kw)] += 1
            if ri_sub.get("policy_aut_errors"):
                aut_pol_err_eps += 1
            if ri_sub.get("policy_llm_errors"):
                llm_pol_err_eps += 1
            if ri_sub.get("tool_execution_errors"):
                tool_exec_err_eps += 1

    n_tasks = len(by_task)
    if n_tasks == 0:
        return {
            "n_tasks": 0,
            "n_episodes": 0,
            "pass_1": 0.0,
            "pass_hat_2": 0.0,
            "pass_hat_3": 0.0,
            "pass_at_3": 0.0,
            "errors": errors,
            "per_task": {},
        }

    pass_hat: Dict[int, List[float]] = {k: [] for k in range(1, max(3, max_k) + 1)}
    pass_at: Dict[int, List[float]] = {k: [] for k in range(1, max(3, max_k) + 1)}
    per_task: Dict[str, Any] = {}
    all_pass_count = 0

    for tid, rews in sorted(by_task.items()):
        n = len(rews)
        c = sum(1 for x in rews if x >= 1.0 - 1e-6)
        if c == n and n >= max_k:
            all_pass_count += 1
        t_rec: Dict[str, Any] = {"rewards": rews, "c": c, "n": n}
        for k in range(1, max(3, max_k) + 1):
            if n >= k:
                ph = comb(c, k) / comb(n, k)
                pa = 1.0 - (comb(n - c, k) / comb(n, k))
            else:
                ph = 1.0 if c == n else 0.0
                pa = 1.0 if c > 0 else 0.0
            pass_hat[k].append(ph)
            pass_at[k].append(pa)
            t_rec[f"pass_hat_{k}"] = round(ph, 4)
        per_task[tid] = t_rec

    p1 = round(sum(pass_hat[1]) / n_tasks, 4)
    p2 = round(sum(pass_hat[2]) / n_tasks, 4)
    p3 = round(sum(pass_hat[3]) / n_tasks, 4)
    pat3 = round(sum(pass_at[3]) / n_tasks, 4)
    ci_pk = wilson_ci(round((sum(pass_hat[max_k]) / n_tasks) * n_tasks), n_tasks)

    return {
        "n_tasks": n_tasks,
        "n_episodes": len(results_dicts),
        "pass_1": p1,
        "pass_hat_1": p1,
        "pass_hat_2": p2,
        "pass_hat_3": p3,
        f"pass_hat_{max_k}": round(sum(pass_hat[max_k]) / n_tasks, 4),
        f"pass_at_{max_k}": round(sum(pass_at[max_k]) / n_tasks, 4),
        "pass_at_3": pat3,
        f"pass_hat_{max_k}_wilson_95ci": list(ci_pk),
        "all_trials_pass_tasks": all_pass_count,
        "errors": errors,
        "submetrics": {
            k: round(sum(v) / len(v), 4) for k, v in sorted(submetrics.items()) if v
        },
        "failure_breakdown": {
            "aut_policy_error_episodes": aut_pol_err_eps,
            "llm_policy_error_episodes": llm_pol_err_eps,
            "tool_exec_error_episodes": tool_exec_err_eps,
            "end_conversation_keywords": dict(sorted(end_kw_counts.items())),
        },
        "per_task": per_task,
    }


def _compact_episode_record(r: Dict[str, Any], task_type: str) -> Dict[str, Any]:
    """Build a compact, scrubbed per-episode summary record (fits easily under 5 MB for all arms)."""
    info = r.get("info") or {}
    ri = info.get("reward_info") or {}
    ri_sub = (
        ri.get("info")
        if isinstance(ri, dict) and isinstance(ri.get("info"), dict)
        else (ri if isinstance(ri, dict) else {})
    )
    traj = r.get("traj") or []
    tool_calls_seq: List[str] = []
    for m in traj:
        if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list):
            for tc in m["tool_calls"]:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict) and fn.get("name"):
                    tool_calls_seq.append(str(fn["name"]))
    return {
        "task_type": task_type,
        "task_id": r.get("task_id"),
        "task_index": r.get("task_index"),
        "trial": r.get("trial"),
        "reward": float(r.get("reward", 0.0)),
        "removed_part": info.get("removed_part"),
        "error": info.get("error"),
        "r_actions_final": ri_sub.get("r_actions_final"),
        "r_actions_intermediate": ri_sub.get("r_actions_intermediate"),
        "r_tool_subset": ri_sub.get("r_tool_subset"),
        "tool_subset_missing_tools": ri_sub.get("tool_subset_missing_tools"),
        "r_tool_execution": ri_sub.get("r_tool_execution"),
        "tool_execution_errors": ri_sub.get("tool_execution_errors"),
        "r_policy": ri_sub.get("r_policy"),
        "policy_aut_errors": ri_sub.get("policy_aut_errors"),
        "policy_llm_errors": ri_sub.get("policy_llm_errors"),
        "r_user_end_conversation": ri_sub.get("r_user_end_conversation"),
        "end_conversation_keyword": ri_sub.get("end_conversation_keyword"),
        "n_msgs": len(traj),
        "tool_calls": tool_calls_seq,
        "total_prompt_tokens": info.get("total_prompt_tokens"),
        "total_completion_tokens": info.get("total_completion_tokens"),
        "elapsed_time_s": info.get("elapsed_time_s"),
    }


def _wait_http(port: int, path: str, proc: subprocess.Popen[bytes], log_path: str, timeout_s: int = 1200) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline and proc.poll() is None:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", path)
            if conn.getresponse().status == 200:
                return
        except OSError:
            time.sleep(3)
        finally:
            conn.close()
    tail = pathlib.Path(log_path).read_text()[-3000:] if pathlib.Path(log_path).exists() else ""
    proc.kill()
    raise RuntimeError(f"vLLM server on :{port} failed to start (rc={proc.poll()}):\n{tail}")


def _install_litellm_wrapper() -> None:
    """Wrap litellm.completion for:
    1. Safe `response_cost = 0.0` default if missing/None.
    2. Fast exponential backoff on transient 429/5xx/timeout Gemini errors without altering prompts or scoring.
    """
    import litellm
    import car_bench.envs.user.user as cb_user
    import car_bench.envs.policy_evaluator as cb_pol
    import car_bench.agents.tool_calling_agent as cb_tca

    orig_completion = litellm.completion

    def _safe_completion(*args: Any, **kwargs: Any) -> Any:
        provider = str(kwargs.get("custom_llm_provider") or "").lower()
        max_attempts = 6 if provider == "gemini" else 3
        for attempt in range(max_attempts):
            try:
                res = orig_completion(*args, **kwargs)
                if hasattr(res, "_hidden_params") and isinstance(res._hidden_params, dict):
                    if res._hidden_params.get("response_cost") is None:
                        res._hidden_params["response_cost"] = 0.0
                return res
            except Exception as exc:
                msg = str(exc).lower()
                is_transient = any(
                    tok in msg
                    for tok in (
                        "429",
                        "500",
                        "502",
                        "503",
                        "504",
                        "rate",
                        "quota",
                        "resource_exhausted",
                        "overloaded",
                        "temporarily",
                        "timeout",
                        "timed out",
                        "connection",
                        "internal",
                    )
                )
                if not is_transient or attempt == max_attempts - 1:
                    raise
                time.sleep(min(25.0, (1.8 ** attempt) + random.uniform(0.3, 1.2)))
        raise RuntimeError("unreachable")

    litellm.completion = _safe_completion
    cb_user.completion = _safe_completion
    cb_pol.completion = _safe_completion
    cb_tca.completion = _safe_completion


def _build_agent_vllm_argv(
    model_id: str,
    served_name: str,
    *,
    port: int = AGENT_PORT,
    gpu_mem_util: float = 0.90,
    max_model_len: int = 32768,
    thinking: bool = False,
    reasoning_parser: Optional[str] = None,
) -> List[str]:
    argv = [
        "vllm",
        "serve",
        model_id,
        "--served-model-name",
        served_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_mem_util),
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
        "--default-chat-template-kwargs",
        json.dumps({"enable_thinking": thinking}),
    ]
    if reasoning_parser:
        argv.extend(["--reasoning-parser", reasoning_parser])
    return argv


def _run_arms_gemini_sim(
    *,
    arms: List[str],
    model_id: str,
    gpu_name: str,
    split: str,
    num_tasks: int,
    num_trials: int,
    concurrency: int,
    agent_mode: str,
    user_model: str,
    user_thinking: bool,
    thinking: bool,
    reasoning_parser: Optional[str],
    run_tag: str,
    max_tools: int,
    max_model_len: int = 32768,
) -> List[Dict[str, Any]]:
    t_container = time.time()
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    os.environ["GEMINI_API_KEY"] = gemini_key
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    secret_list = [gemini_key, hf_token]

    os.environ["HOSTED_VLLM_API_BASE"] = f"http://127.0.0.1:{AGENT_PORT}/v1"
    os.environ["HOSTED_VLLM_API_KEY"] = "EMPTY"

    served_name = model_id if not model_id.startswith("/") else arms[0]
    base_out = pathlib.Path(f"/results/wf1/{run_tag}")
    base_out.mkdir(parents=True, exist_ok=True)
    agent_log = str(base_out / f"vllm_agent_{'_'.join(arms)}.log")

    agent_argv = _build_agent_vllm_argv(
        model_id,
        served_name,
        port=AGENT_PORT,
        gpu_mem_util=0.90,
        max_model_len=max_model_len,
        thinking=thinking,
        reasoning_parser=reasoning_parser,
    )
    print(f"[WF1] Starting Agent vLLM ({model_id}) on {gpu_name} :{AGENT_PORT} | sim={user_model} (thinking={user_thinking})")
    with open(agent_log, "w") as alog:
        agent_proc = subprocess.Popen(agent_argv, stdout=alog, stderr=subprocess.STDOUT)

    sys.path.insert(0, "/opt/vehiclegpt")
    sys.path.insert(0, CAR_BENCH_DIR)
    import run as cb_run
    from bench.carbench_agent.agent import VehicleGPTCarBenchAgent
    from car_bench.envs.user.user_end_conversation import UserOutputBase
    from car_bench.envs.policy_evaluator import PolicyEvaluatorResponseFormat
    from car_bench.model_utils.sampling import evaluation_sampling_parameters

    _install_litellm_wrapper()

    reports: List[Dict[str, Any]] = []
    try:
        _wait_http(AGENT_PORT, "/v1/models", agent_proc, agent_log, timeout_s=1200)
        boot_s = time.time() - t_container
        print(f"[WF1] Agent vLLM healthy on :{AGENT_PORT} ({boot_s:.1f}s)")
        hf_cache_vol.commit()

        # Quick sanity gates: Agent tool call + Gemini UserOutputBase + PolicyEvaluatorResponseFormat
        import litellm

        gate_tool = {
            "type": "function",
            "function": {
                "name": "set_fan_speed",
                "description": "Set fan speed.",
                "parameters": {"type": "object", "properties": {"level": {"type": "integer"}}, "required": ["level"]},
            },
        }
        gate_reply = litellm.completion(
            model=served_name,
            custom_llm_provider="hosted_vllm",
            messages=[{"role": "user", "content": "Set the fan speed to level 3."}],
            tools=[gate_tool],
            temperature=0.0,
        ).choices[0].message
        print(f"[WF1] Agent tool gate: {'OK' if any(c.function.name == 'set_fan_speed' for c in (gate_reply.tool_calls or [])) else 'WARN'}")

        samp = evaluation_sampling_parameters(user_model, "gemini")
        u_kw: Dict[str, Any] = {
            "model": user_model,
            "custom_llm_provider": "gemini",
            "messages": [{"role": "user", "content": "Greet the car assistant and continue."}],
            "response_format": UserOutputBase,
            **samp,
        }
        if user_thinking:
            u_kw["reasoning_effort"] = "low"
        UserOutputBase.model_validate(json.loads(litellm.completion(**u_kw).choices[0].message.content))
        p_res = litellm.completion(
            model=user_model,
            custom_llm_provider="gemini",
            messages=[{"role": "user", "content": "Policy: be polite. Trajectory: Hi! Grade policy_followed."}],
            response_format=PolicyEvaluatorResponseFormat,
            **samp,
        )
        PolicyEvaluatorResponseFormat.model_validate(json.loads(p_res.choices[0].message.content))
        print(f"[WF1] Paid Gemini simulator gates ({user_model}): OK")

        for arm in arms:
            t_arm = time.time()
            out_dir = base_out / arm
            out_dir.mkdir(parents=True, exist_ok=True)
            use_custom = arm in ("vehiclegpt_0.6b_verified", "vehiclegpt_0.6b_sft_verified")

            def custom_factory(tools_info: List[Dict[str, Any]], wiki: str, _args: Any) -> VehicleGPTCarBenchAgent:
                return VehicleGPTCarBenchAgent(
                    tools_info=tools_info,
                    wiki=wiki,
                    base_url=f"http://127.0.0.1:{AGENT_PORT}/v1",
                    model=served_name,
                    temperature=0.0,
                    max_tools=max_tools,
                    max_tokens=512,
                    mode=agent_mode,
                )

            summary_by_type: Dict[str, Any] = {}
            compact_episodes: List[Dict[str, Any]] = []
            sample_diagnostics: Dict[str, Any] = {}

            for tt in TASK_TYPES:
                tt_dir = out_dir / "raw" / f"{tt}_{split}"
                tt_dir.mkdir(parents=True, exist_ok=True)
                ckpt = str(tt_dir / f"{arm}_{tt}_{split}_n{num_tasks}_k{num_trials}.json")
                if os.path.exists(ckpt):
                    os.remove(ckpt)

                ns = argparse.Namespace(
                    env="car_voice_assistant",
                    model=served_name,
                    model_provider="hosted_vllm",
                    user_model=user_model,
                    user_model_provider="gemini",
                    policy_evaluator_model=user_model,
                    policy_evaluator_model_provider="gemini",
                    agent_strategy="tool-calling",
                    temperature=0.0,
                    task_split=split,
                    task_type=tt,
                    start_index=0,
                    end_index=-1,
                    num_tasks=num_tasks,
                    task_id_filter=None,
                    log_dir=str(out_dir / "raw"),
                    max_concurrency=concurrency,
                    seed=10,
                    shuffle=0,
                    num_trials=num_trials,
                    user_strategy="llm",
                    policy_evaluator_strategy="llm",
                    few_shot_displays_path=None,
                    evaluate_policy=True,
                    score_tool_execution_errors=True,
                    score_policy_errors=True,
                    use_user_as_a_tool_tools=False,
                    thinking=False,
                    user_thinking=user_thinking,
                    reasoning_effort="none",
                    interleaved_thinking=False,
                    remove_non_standard_fields_from_tools=False,
                    planning_and_thinking_tool=not use_custom,
                )
                t_tt = time.time()
                print(f"[WF1:{arm}] === Running {tt} (split={split}, num_tasks={num_tasks}, num_trials={num_trials}, conc={concurrency}) ===")
                results = cb_run.run(
                    ns,
                    ckpt,
                    custom_agent_factory=custom_factory if use_custom else None,
                )
                res_dicts = [r.model_dump() for r in results]
                pathlib.Path(ckpt).write_text(json.dumps(_scrub_obj(res_dicts, secret_list), indent=2))

                metrics = _compute_pass_k(res_dicts, num_trials)
                metrics["wall_seconds"] = round(time.time() - t_tt, 1)
                summary_by_type[tt] = metrics

                for rd in res_dicts:
                    compact_episodes.append(_scrub_obj(_compact_episode_record(rd, tt), secret_list))

                print(
                    f"[WF1:{arm}] {tt} DONE ({metrics['wall_seconds']}s): "
                    f"n_tasks={metrics['n_tasks']} Pass^1={metrics['pass_1']:.4f} "
                    f"Pass^2={metrics['pass_hat_2']:.4f} Pass^3={metrics['pass_hat_3']:.4f} "
                    f"Pass@3={metrics['pass_at_3']:.4f} errors={metrics['errors']}"
                )
                if res_dicts:
                    sample_diagnostics[tt] = _scrub_obj(
                        [_compact_episode_record(rd, tt) for rd in res_dicts[:3]],
                        secret_list,
                    )

            arm_wall = round(time.time() - t_arm, 1)
            container_share_s = round(arm_wall + boot_s / max(1, len(arms)), 1)
            est_usd = round((container_share_s / 3600.0) * GPU_USD_PER_HOUR.get(gpu_name, 1.10), 4)

            p1_avg = round(sum(summary_by_type[t]["pass_1"] for t in TASK_TYPES) / len(TASK_TYPES), 4)
            p2_avg = round(sum(summary_by_type[t]["pass_hat_2"] for t in TASK_TYPES) / len(TASK_TYPES), 4)
            p3_avg = round(sum(summary_by_type[t]["pass_hat_3"] for t in TASK_TYPES) / len(TASK_TYPES), 4)
            pk_key = f"pass_hat_{num_trials}"
            pk_avg = round(sum(summary_by_type[t][pk_key] for t in TASK_TYPES) / len(TASK_TYPES), 4)
            pat_key = f"pass_at_{num_trials}"
            pat_avg = round(sum(summary_by_type[t][pat_key] for t in TASK_TYPES) / len(TASK_TYPES), 4)

            rep = _scrub_obj(
                {
                    "schema": "vehiclegpt.carbench_wf1.v2",
                    "car_bench_commit": CARBENCH_COMMIT,
                    "vllm_version": VLLM_VERSION,
                    "run_tag": run_tag,
                    "arm": arm,
                    "model_id": model_id,
                    "agent_mode": agent_mode if use_custom else "official_tool_calling_agent",
                    "thinking": thinking,
                    "gpu": gpu_name,
                    "user_backend": "gemini",
                    "user_and_policy_model": user_model,
                    "user_thinking": user_thinking,
                    "split": split,
                    "num_tasks_arg": num_tasks,
                    "total_tasks": sum(summary_by_type[t]["n_tasks"] for t in TASK_TYPES),
                    "num_trials": num_trials,
                    "total_episodes": sum(summary_by_type[t]["n_episodes"] for t in TASK_TYPES),
                    "total_errors": sum(summary_by_type[t]["errors"] for t in TASK_TYPES),
                    "avg_pass_1": p1_avg,
                    "avg_pass_hat_2": p2_avg,
                    "avg_pass_hat_3": p3_avg,
                    f"avg_{pk_key}": pk_avg,
                    f"avg_{pat_key}": pat_avg,
                    "by_task_type": summary_by_type,
                    "arm_eval_seconds": arm_wall,
                    "gpu_seconds": container_share_s,
                    "estimated_modal_gpu_usd": est_usd,
                    "sample_diagnostics": sample_diagnostics,
                    "episodes": compact_episodes,
                },
                secret_list,
            )
            (out_dir / "summary.json").write_text(json.dumps({k: v for k, v in rep.items() if k != "episodes"}, indent=2))
            reports.append(rep)
            results_vol.commit()
    finally:
        agent_proc.kill()
        _scrub_tree(base_out, secret_list)
        results_vol.commit()

    return reports


@app.function(
    image=image,
    gpu="A10G",
    cpu=8.0,
    memory=24576,
    volumes={
        "/results": results_vol,
        "/root/.cache/huggingface": hf_cache_vol,
        "/vol/native": native_vol,
    },
    secrets=SECRETS,
    timeout=3600,
    retries=0,
)
def run_small_arms_a10g(
    *,
    arms: List[str],
    model_id: str = "Qwen/Qwen3-0.6B",
    split: str = "test",
    num_tasks: int = -1,
    num_trials: int = 3,
    concurrency: int = 16,
    agent_mode: str = "native_tools",
    user_model: str = GEMINI_USER_MODEL,
    user_thinking: bool = True,
    run_tag: str = "wf1_official_v1",
    max_tools: int = 36,
) -> List[Dict[str, Any]]:
    """Run sub-1B arm(s) on A10G ($1.10/hr) with paid Gemini Flash simulator & policy evaluator."""
    return _run_arms_gemini_sim(
        arms=arms,
        model_id=model_id,
        gpu_name="A10G",
        split=split,
        num_tasks=num_tasks,
        num_trials=num_trials,
        concurrency=concurrency,
        agent_mode=agent_mode,
        user_model=user_model,
        user_thinking=user_thinking,
        thinking=False,
        reasoning_parser=None,
        run_tag=run_tag,
        max_tools=max_tools,
        max_model_len=32768,
    )


@app.function(
    image=image,
    gpu="A100-80GB",
    cpu=8.0,
    memory=49152,
    volumes={
        "/results": results_vol,
        "/root/.cache/huggingface": hf_cache_vol,
    },
    secrets=SECRETS,
    timeout=3600,
    retries=0,
)
def run_anchor_a100(
    *,
    arm: str = "qwen3_32b_thinking_anchor",
    model_id: str = "Qwen/Qwen3-32B",
    split: str = "test",
    num_tasks: int = 10,
    num_trials: int = 3,
    concurrency: int = 10,
    user_model: str = GEMINI_USER_MODEL,
    user_thinking: bool = True,
    run_tag: str = "wf1_official_v1",
) -> List[Dict[str, Any]]:
    """Run Qwen3-32B (thinking) Calibration Anchor on A100-80GB with paid Gemini Flash simulator."""
    return _run_arms_gemini_sim(
        arms=[arm],
        model_id=model_id,
        gpu_name="A100-80GB",
        split=split,
        num_tasks=num_tasks,
        num_trials=num_trials,
        concurrency=concurrency,
        agent_mode="official_tool_calling_agent",
        user_model=user_model,
        user_thinking=user_thinking,
        thinking=True,
        reasoning_parser="qwen3",
        run_tag=run_tag,
        max_tools=57,
        max_model_len=24576,
    )


def _save_arm_outputs(report: Dict[str, Any], out_root: pathlib.Path) -> pathlib.Path:
    out_root.mkdir(parents=True, exist_ok=True)
    raw_dir = out_root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    arm = report["arm"]
    episodes = report.pop("episodes", [])
    jsonl_path = raw_dir / f"{arm}_episodes.jsonl"
    with open(jsonl_path, "w") as f:
        for ep in episodes:
            f.write(json.dumps(ep) + "\n")
    summary_path = raw_dir / f"{arm}_summary.json"
    summary_path.write_text(json.dumps(report, indent=2) + "\n")
    return summary_path


@app.local_entrypoint()
def smoke(
    num_tasks: int = 3,
    num_trials: int = 1,
    concurrency: int = 3,
    agent_mode: str = "native_tools",
    run_tag: str = "wf1_smoke_paid",
    out_dir: str = "",
) -> None:
    """Fast 9-episode smoke for Arm A + Arm B on ONE A10G (~$0.10, ~2.5 min) with paid gemini-3-flash-preview."""
    dest = pathlib.Path(out_dir) if out_dir else (ROOT / "results" / "carbench" / "smoke")
    print(f"[WF1 SMOKE] Running Arm A + Arm B ({agent_mode}) on A10G with {GEMINI_USER_MODEL} ({num_tasks}x3x{num_trials} eps/arm)...")
    reps = run_small_arms_a10g.remote(
        arms=["stock_qwen3_0.6b", "vehiclegpt_0.6b_verified"],
        model_id="Qwen/Qwen3-0.6B",
        split="test",
        num_tasks=num_tasks,
        num_trials=num_trials,
        concurrency=concurrency,
        agent_mode=agent_mode,
        user_model=GEMINI_USER_MODEL,
        user_thinking=True,
        run_tag=run_tag,
    )
    for rep in reps:
        p = _save_arm_outputs(rep, dest)
        print(f"\n=== {rep['arm']} saved -> {p} ===")
        print(
            json.dumps(
                {
                    "arm": rep["arm"],
                    "avg_pass_1": rep["avg_pass_1"],
                    "total_episodes": rep["total_episodes"],
                    "total_errors": rep["total_errors"],
                    "gpu_seconds": rep["gpu_seconds"],
                    "estimated_modal_gpu_usd": rep["estimated_modal_gpu_usd"],
                    "by_task_type": {
                        tt: {
                            k: rep["by_task_type"][tt][k]
                            for k in ("n_tasks", "pass_1", "errors", "submetrics", "failure_breakdown")
                        }
                        for tt in TASK_TYPES
                    },
                },
                indent=2,
            )
        )


@app.local_entrypoint()
def full_suite(
    concurrency: int = 16,
    anchor_tasks: int = 10,
    agent_mode: str = "native_tools",
    run_tag: str = "wf1_official_v1",
    include_anchor: bool = True,
    out_dir: str = "",
) -> None:
    """Launch Arm A (125x3 on A10G) + Arm B (125x3 on A10G) + Calibration Anchor (10x3x3 on A100-80GB) concurrently!"""
    dest = pathlib.Path(out_dir) if out_dir else (ROOT / "results" / "carbench")
    print(f"[WF1 FULL] Launching Arm A (125x3), Arm B (125x3, mode={agent_mode}), Anchor ({anchor_tasks}x3x3) concurrently on paid {GEMINI_USER_MODEL}...")
    handles = [
        (
            "Arm A (stock_qwen3_0.6b)",
            run_small_arms_a10g.spawn(
                arms=["stock_qwen3_0.6b"],
                model_id="Qwen/Qwen3-0.6B",
                split="test",
                num_tasks=-1,
                num_trials=3,
                concurrency=concurrency,
                agent_mode="official_tool_calling_agent",
                user_model=GEMINI_USER_MODEL,
                user_thinking=True,
                run_tag=run_tag,
            ),
        ),
        (
            "Arm B (vehiclegpt_0.6b_verified)",
            run_small_arms_a10g.spawn(
                arms=["vehiclegpt_0.6b_verified"],
                model_id="Qwen/Qwen3-0.6B",
                split="test",
                num_tasks=-1,
                num_trials=3,
                concurrency=concurrency,
                agent_mode=agent_mode,
                user_model=GEMINI_USER_MODEL,
                user_thinking=True,
                run_tag=run_tag,
            ),
        ),
    ]
    if include_anchor and anchor_tasks > 0:
        handles.append(
            (
                f"Calibration Anchor (qwen3_32b_thinking_anchor, n={anchor_tasks})",
                run_anchor_a100.spawn(
                    arm="qwen3_32b_thinking_anchor",
                    model_id="Qwen/Qwen3-32B",
                    split="test",
                    num_tasks=anchor_tasks,
                    num_trials=3,
                    concurrency=min(concurrency, 10),
                    user_model=GEMINI_USER_MODEL,
                    user_thinking=True,
                    run_tag=run_tag,
                ),
            )
        )

    total_usd = 0.0
    for label, h in handles:
        for rep in h.get():
            total_usd += float(rep.get("estimated_modal_gpu_usd") or 0.0)
            p = _save_arm_outputs(rep, dest)
            print(f"\n=== {label} COMPLETE -> {p} ===")
            print(
                json.dumps(
                    {
                        "arm": rep["arm"],
                        "total_tasks": rep["total_tasks"],
                        "total_episodes": rep["total_episodes"],
                        "total_errors": rep["total_errors"],
                        "avg_pass_1": rep["avg_pass_1"],
                        "avg_pass_hat_2": rep["avg_pass_hat_2"],
                        "avg_pass_hat_3": rep["avg_pass_hat_3"],
                        "avg_pass_at_3": rep["avg_pass_at_3"],
                        "gpu_seconds": rep["gpu_seconds"],
                        "estimated_modal_gpu_usd": rep["estimated_modal_gpu_usd"],
                        "by_task_type": {
                            tt: {
                                k: rep["by_task_type"][tt][k]
                                for k in (
                                    "n_tasks",
                                    "pass_1",
                                    "pass_hat_2",
                                    "pass_hat_3",
                                    "pass_at_3",
                                    "pass_hat_3_wilson_95ci",
                                    "errors",
                                )
                            }
                            for tt in TASK_TYPES
                        },
                    },
                    indent=2,
                )
            )
    print(f"\n[WF1 FULL] ALL ARMS COMPLETE! Total estimated Modal GPU USD: ${total_usd:.2f}")


@app.local_entrypoint()
def single_arm(
    arm: str = "vehiclegpt_0.6b_verified",
    model_id: str = "Qwen/Qwen3-0.6B",
    split: str = "test",
    num_tasks: int = -1,
    num_trials: int = 3,
    concurrency: int = 16,
    agent_mode: str = "native_tools",
    run_tag: str = "wf1_single",
    out_dir: str = "",
) -> None:
    """Run a single arm (e.g., Arm B or Bonus Arm C SFT model)."""
    dest = pathlib.Path(out_dir) if out_dir else (ROOT / "results" / "carbench")
    if arm == "qwen3_32b_thinking_anchor":
        reps = run_anchor_a100.remote(
            arm=arm,
            model_id=model_id,
            split=split,
            num_tasks=num_tasks,
            num_trials=num_trials,
            concurrency=min(concurrency, 10),
            user_model=GEMINI_USER_MODEL,
            user_thinking=True,
            run_tag=run_tag,
        )
    else:
        reps = run_small_arms_a10g.remote(
            arms=[arm],
            model_id=model_id,
            split=split,
            num_tasks=num_tasks,
            num_trials=num_trials,
            concurrency=concurrency,
            agent_mode=agent_mode,
            user_model=GEMINI_USER_MODEL,
            user_thinking=True,
            run_tag=run_tag,
        )
    for rep in reps:
        p = _save_arm_outputs(rep, dest)
        print(f"\nSaved {arm} -> {p}")
        print(
            json.dumps(
                {
                    "arm": rep["arm"],
                    "avg_pass_1": rep["avg_pass_1"],
                    "avg_pass_hat_3": rep["avg_pass_hat_3"],
                    "avg_pass_at_3": rep["avg_pass_at_3"],
                    "total_errors": rep["total_errors"],
                    "gpu_seconds": rep["gpu_seconds"],
                    "estimated_modal_gpu_usd": rep["estimated_modal_gpu_usd"],
                },
                indent=2,
            )
        )
