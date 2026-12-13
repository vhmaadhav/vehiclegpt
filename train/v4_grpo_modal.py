#!/usr/bin/env python3
"""Modal Single-GPU `dr_grpo` RLVR Trainer for VehicleGPT v4 (Qwen3-0.6B).

Implements exact Dr. GRPO (`scale_rewards="none"`, unnormalized group advantages
`A_i = R_i - mean(R)`, fixed-length token normalization, KL beta=0.01, clip eps=0.2,
lr=5e-6, G=8, max_completion_tokens=32, thinking disabled) wired directly to
`train.v4_reward_oracle.RewardOracle` (counterfactual Snapshot A + B verification).

Presets:
  --preset smoke   128 groups, <= $15.00 hard cost cap
  --preset full    768 groups, <= $80.00 hard cost cap

Supports `--dry-run` locally without Modal, Torch, or GPU installed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if Path("/workspace").exists() and "/workspace" not in sys.path:
    sys.path.insert(0, "/workspace")

from bench.eval_intent_evidence import EpisodeSpec  # noqa: E402
from demo import catalogue as cat  # noqa: E402
from demo.agent import fast_call as fc  # noqa: E402
from train.v4_reward_oracle import RewardOracle  # noqa: E402

try:
    import modal  # type: ignore
except ImportError:  # pragma: no cover
    modal = None


@dataclass(frozen=True)
class DrGRPOConfig:
    model_id: str = "Qwen/Qwen3-0.6B"
    sft_adapter: str = ""
    preset: str = "smoke"  # smoke | full
    group_size: int = 8  # G=8
    max_groups: int = 128
    max_completion_tokens: int = 32
    beta: float = 0.01
    epsilon: float = 0.2
    lr: float = 5e-6
    scale_rewards: str = "none"
    enable_thinking: bool = False
    gpu_type: str = "A10G"
    gpu_hourly_usd: float = 1.10  # Modal A10G ~$1.10/hr
    max_cost_usd: float = 15.0
    seed: int = 42


def preset_defaults(preset: str) -> tuple[int, float]:
    if preset == "smoke":
        return 128, 15.0
    if preset == "full":
        return 768, 80.0
    raise ValueError(f"Unknown preset {preset!r}")


def load_episodes(path: Path) -> list[EpisodeSpec]:
    specs: list[EpisodeSpec] = []
    with path.open(encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            d = json.loads(ln)
            if not d.get("question") and d.get("question_norm"):
                d["question"] = d["question_norm"]
            elif d.get("question_norm"):
                d["question"] = d["question_norm"]
            specs.append(EpisodeSpec.from_dict(d))
    return specs


def build_curriculum_episodes(episodes: Sequence[EpisodeSpec], seed: int = 42) -> list[EpisodeSpec]:
    """Oversample hard failure slices (ABSTAIN 3x, CLARIFY 3x, hinglish 2x) and shuffle."""
    import random

    weighted: list[EpisodeSpec] = []
    for ep in episodes:
        if ep.expected_action in ("ABSTAIN", "CLARIFY"):
            reps = 3
        elif ep.slice == "hinglish":
            reps = 2
        else:
            reps = 1
        for _ in range(reps):
            weighted.append(ep)
    rng = random.Random(seed)
    rng.shuffle(weighted)
    return weighted


def dr_grpo_loss_terms(
    logp_new: Sequence[float],
    logp_old: Sequence[float],
    logp_ref: Sequence[float],
    advantages: Sequence[float],
    *,
    beta: float = 0.01,
    epsilon: float = 0.2,
    max_completion_tokens: int = 32,
) -> dict[str, float]:
    """Pure-Python reference implementation of Dr. GRPO clipped surrogate + KL term."""
    import math

    g = len(advantages)
    if g == 0:
        return {"policy_loss": 0.0, "kl_div": 0.0, "total_loss": 0.0}
    pg_sum = 0.0
    kl_sum = 0.0
    for lp_n, lp_o, lp_r, adv in zip(logp_new, logp_old, logp_ref, advantages):
        ratio = math.exp(max(-20.0, min(20.0, lp_n - lp_o)))
        clipped = max(1.0 - epsilon, min(1.0 + epsilon, ratio))
        surr = min(ratio * adv, clipped * adv)
        # Schulman k3 KL estimator: exp(ref - new) - (ref - new) - 1 >= 0
        diff = max(-20.0, min(20.0, lp_r - lp_n))
        kl = math.exp(diff) - diff - 1.0
        pg_sum += -surr
        kl_sum += kl
    scale = 1.0 / max(1, max_completion_tokens)
    pg_loss = (pg_sum / g) * scale
    kl_div = kl_sum / g
    return {
        "policy_loss": round(pg_loss, 6),
        "kl_div": round(kl_div, 6),
        "total_loss": round(pg_loss + beta * kl_div, 6),
    }


def _simulated_rollouts_for_dry_run(spec: EpisodeSpec, g: int, group_idx: int) -> list[str]:
    """Deterministic mixed rollouts exercising +1.0, +1.2, -2.5, and -0.5 reward paths."""
    if spec.expected_action == "ANSWER" and spec.gold_tool:
        if spec.gold_tool in fc.SIGNAL_TOOLS:
            good = f"{spec.gold_tool} {spec.gold_args['signal']}"
            wrong_sig = "soc_pct" if spec.gold_args["signal"] != "soc_pct" else "battery_temp_c"
            bad = f"{spec.gold_tool} {wrong_sig}"
        elif spec.gold_tool in fc.EVENT_TOOLS:
            good = f"{spec.gold_tool} {spec.gold_args['event_type']}"
            wrong_ev = "ADAS_DISENGAGE" if spec.gold_args["event_type"] != "ADAS_DISENGAGE" else "BATTERY_OVERHEAT_WARN"
            bad = f"{spec.gold_tool} {wrong_ev}"
        elif spec.gold_tool in fc.PAIR_TOOLS:
            good = f"{spec.gold_tool} {spec.gold_args['event_type']} {spec.gold_args['signal']}"
            wrong_sig = "speed_kmh" if spec.gold_args["signal"] != "speed_kmh" else "battery_temp_c"
            bad = f"{spec.gold_tool} {spec.gold_args['event_type']} {wrong_sig}"
        else:
            good = spec.gold_tool
            bad = "list_dtcs" if spec.gold_tool != "list_dtcs" else "service_availability"
        pool = [good, good, good, good, bad, "ABSTAIN unsupported_signal", "unknown_tool", good]
    elif spec.expected_action == "ABSTAIN":
        good = f"ABSTAIN {spec.expected_abstain_reason or 'unsupported_signal'}"
        pool = [good, good, good, "signal_daily_mean battery_temp_c", "ABSTAIN other_reason", "CLARIFY date_window", "", good]
    else:
        good = f"CLARIFY {spec.expected_clarify_slot or 'date_window'}"
        pool = [good, good, good, "signal_daily_mean battery_temp_c", "CLARIFY wrong_slot", "", "ABSTAIN unsupported_signal", good]

    # Deterministic rotation by group_idx
    shift = group_idx % len(pool)
    rotated = pool[shift:] + pool[:shift]
    return rotated[:g]


def run_dry_run(
    intents_path: Path,
    out_dir: Path,
    cfg: DrGRPOConfig,
    *,
    n_groups: int = 16,
) -> dict[str, Any]:
    """Run local simulated `dr_grpo` rollout + RewardOracle loop (no GPU/Modal required)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes = build_curriculum_episodes(load_episodes(intents_path), seed=cfg.seed)
    if not episodes:
        raise ValueError(f"No episodes found in {intents_path}")

    steps: list[dict[str, Any]] = []
    cum_cost = 0.0
    est_cost_per_group = round((1.8 / 3600.0) * cfg.gpu_hourly_usd, 6)  # ~1.8s/group on A10G

    with RewardOracle() as oracle:
        for g_idx in range(min(n_groups, cfg.max_groups)):
            if cum_cost + est_cost_per_group > cfg.max_cost_usd:
                break
            ep = episodes[g_idx % len(episodes)]
            t0 = time.perf_counter()
            rollouts = _simulated_rollouts_for_dry_run(ep, cfg.group_size, g_idx)
            stats = oracle.score_group(ep, rollouts)
            loss_info = dr_grpo_loss_terms(
                [-1.1] * cfg.group_size,
                [-1.15] * cfg.group_size,
                [-1.08] * cfg.group_size,
                stats.advantages,
                beta=cfg.beta,
                epsilon=cfg.epsilon,
                max_completion_tokens=cfg.max_completion_tokens,
            )
            dt_s = round(time.perf_counter() - t0, 4)
            cum_cost = round(cum_cost + est_cost_per_group, 6)
            steps.append({
                "group_idx": g_idx,
                "episode_id": ep.episode_id,
                "expected_action": ep.expected_action,
                "group_reward_mean": stats.mean_reward,
                "group_reward_std": stats.std_reward,
                "informative_variance": stats.informative_variance,
                "abstention_rate": stats.abstention_rate,
                "abstention_collapse_alert": stats.abstention_collapse_alert,
                "silent_wrong_rate": stats.silent_wrong_rate,
                "kl_div": loss_info["kl_div"],
                "total_loss": loss_info["total_loss"],
                "wall_clock_s": dt_s,
                "cost_per_group_usd": est_cost_per_group,
                "cumulative_cost_usd": cum_cost,
            })

    steps_path = out_dir / "grpo_dryrun_steps.jsonl"
    with steps_path.open("w", encoding="utf-8") as fh:
        for st in steps:
            fh.write(json.dumps(st) + "\n")

    n_st = len(steps)
    inf_frac = sum(1 for s in steps if s["informative_variance"]) / n_st if n_st else 0.0
    collapse_alerts = sum(1 for s in steps if s["abstention_collapse_alert"])
    mean_r = sum(s["group_reward_mean"] for s in steps) / n_st if n_st else 0.0
    mean_sw = sum(s["silent_wrong_rate"] for s in steps) / n_st if n_st else 0.0

    summary = {
        "schema": "vehiclegpt.v4_grpo_telemetry.v1",
        "dry_run": True,
        "config": asdict(cfg),
        "groups_completed": n_st,
        "informative_group_frac": round(inf_frac, 4),
        "mean_group_reward": round(mean_r, 4),
        "mean_silent_wrong_rate": round(mean_sw, 4),
        "abstention_collapse_alerts": collapse_alerts,
        "estimated_cumulative_cost_usd": cum_cost,
        "within_cost_cap": cum_cost <= cfg.max_cost_usd,
        "steps_jsonl": str(steps_path),
    }
    (out_dir / "grpo_dryrun_telemetry.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_gpu_dr_grpo(
    intents_path: Path,
    out_dir: Path,
    cfg: DrGRPOConfig,
    *,
    export_gguf: bool = False,
) -> dict[str, Any]:
    """Live single-GPU `dr_grpo` RLVR training loop using RewardOracle (for Modal / CUDA)."""
    import math
    import random
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes = build_curriculum_episodes(load_episodes(intents_path), seed=cfg.seed)

    tok = AutoTokenizer.from_pretrained(cfg.model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    base_ref = AutoModelForCausalLM.from_pretrained(cfg.model_id, torch_dtype=torch.bfloat16).cuda()
    base_pol = AutoModelForCausalLM.from_pretrained(cfg.model_id, torch_dtype=torch.bfloat16).cuda()

    if cfg.sft_adapter:
        ref_model = PeftModel.from_pretrained(base_ref, cfg.sft_adapter, is_trainable=False).merge_and_unload()
        pol_model = PeftModel.from_pretrained(base_pol, cfg.sft_adapter, is_trainable=True)
    else:
        ref_model = base_ref
        lcfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        pol_model = get_peft_model(base_pol, lcfg)

    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    opt = torch.optim.AdamW([p for p in pol_model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=0.0)
    steps_path = out_dir / "grpo_train_steps.jsonl"
    t_start = time.time()
    completed = 0
    collapse_streak = 0
    collapse_alerts = 0
    inf_groups = 0
    sum_mean_r = 0.0
    sum_sw_r = 0.0
    sum_abs_r = 0.0
    cost_halted = False

    def _seq_logprob(mdl, full_ids, prompt_len: int):
        logits = mdl(input_ids=full_ids).logits[:, :-1, :]
        target_ids = full_ids[:, 1:]
        logp = F.log_softmax(logits, dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        return logp[:, prompt_len - 1 :].sum(dim=-1)

    with RewardOracle() as oracle, steps_path.open("w", encoding="utf-8") as log_fh:
        for g_idx in range(cfg.max_groups):
            elapsed_h = (time.time() - t_start) / 3600.0
            cum_cost = elapsed_h * cfg.gpu_hourly_usd
            if cum_cost >= cfg.max_cost_usd:
                cost_halted = True
                break

            ep = episodes[g_idx % len(episodes)]
            msgs = fc.build_fast_messages(ep.question)
            try:
                prompt = tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=cfg.enable_thinking
                )
            except TypeError:
                prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

            enc = tok([prompt] * cfg.group_size, return_tensors="pt", add_special_tokens=False).to("cuda")
            prompt_len = enc["input_ids"].shape[1]

            pol_model.eval()
            with torch.no_grad():
                gen_ids = pol_model.generate(
                    **enc,
                    max_new_tokens=cfg.max_completion_tokens,
                    do_sample=True,
                    temperature=1.0,
                    top_p=0.95,
                    pad_token_id=tok.pad_token_id,
                )
                comp_ids = gen_ids[:, prompt_len:]
                completions = [tok.decode(comp_ids[i], skip_special_tokens=True).strip() for i in range(cfg.group_size)]
                tok_lens = [int((comp_ids[i] != tok.pad_token_id).sum().item()) for i in range(cfg.group_size)]
                old_logps = _seq_logprob(pol_model, gen_ids, prompt_len)
                ref_logps = _seq_logprob(ref_model, gen_ids, prompt_len)

            g_stats = oracle.score_group(ep, completions, token_lens=tok_lens)
            if g_stats.abstention_collapse_alert:
                collapse_streak += 1
            else:
                collapse_streak = 0

            # Skip zero-variance groups (dr_grpo: advantages all 0 -> 0 policy gradient)
            kl_val = 0.0
            if g_stats.informative_variance:
                pol_model.train()
                adv_t = torch.tensor(g_stats.advantages, dtype=torch.float32, device="cuda")
                new_logps = _seq_logprob(pol_model, gen_ids, prompt_len).float()
                ratio = torch.exp(torch.clamp(new_logps - old_logps.float(), -20.0, 20.0))
                clipped = torch.clamp(ratio, 1.0 - cfg.epsilon, 1.0 + cfg.epsilon)
                surr = torch.minimum(ratio * adv_t, clipped * adv_t)
                diff = torch.clamp(ref_logps.float() - new_logps, -20.0, 20.0)
                kl = torch.exp(diff) - diff - 1.0
                loss = (-surr.mean() / cfg.max_completion_tokens) + cfg.beta * kl.mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pol_model.parameters(), 1.0)
                opt.step()
                kl_val = float(kl.mean().item())

            completed += 1
            if g_stats.informative_variance:
                inf_groups += 1
            if g_stats.abstention_collapse_alert:
                collapse_alerts += 1
            sum_mean_r += g_stats.mean_reward
            sum_sw_r += g_stats.silent_wrong_rate
            sum_abs_r += g_stats.abstention_rate
            now_cost = ((time.time() - t_start) / 3600.0) * cfg.gpu_hourly_usd
            rec = {
                "group_idx": g_idx,
                "episode_id": ep.episode_id,
                "group_reward_mean": g_stats.mean_reward,
                "group_reward_std": g_stats.std_reward,
                "informative_variance": g_stats.informative_variance,
                "abstention_rate": g_stats.abstention_rate,
                "abstention_collapse_alert": g_stats.abstention_collapse_alert,
                "silent_wrong_rate": g_stats.silent_wrong_rate,
                "kl_div": round(kl_val, 6),
                "wall_clock_s": round(time.time() - t_start, 2),
                "cost_per_group_usd": round(now_cost / max(1, completed), 6),
                "cumulative_cost_usd": round(now_cost, 4),
            }
            log_fh.write(json.dumps(rec) + "\n")
            log_fh.flush()

            if completed % 64 == 0:
                pol_model.save_pretrained(str(out_dir / f"adapter_g{completed}"))

    final_dir = out_dir / "adapter_final"
    pol_model.save_pretrained(str(final_dir))

    dev_eval = None
    dev_clean = ROOT / "results" / "v4_prod" / "synth" / "v4_sft_dev_clean.jsonl"
    if not dev_clean.exists():
        dev_clean = Path("/workspace/results/v4_prod/synth/v4_sft_dev_clean.jsonl")
    if dev_clean.exists():
        from train.v4_sft_colab import load_jsonl
        from train.v4_sft_modal import evaluate_dev_split
        dev_eval = evaluate_dev_split(pol_model, tok, load_jsonl(dev_clean), enable_thinking=cfg.enable_thinking)

    gguf_res = None
    if export_gguf:
        from train.v4_sft_colab import export_merged_gguf

        # Merge SFT base + RLVR adapter into a standalone HF directory, then quantize
        from peft import PeftModel

        merged_pol = pol_model.merge_and_unload() if isinstance(pol_model, PeftModel) else pol_model
        merged_dir = out_dir / "merged_hf_pre"
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged_pol.save_pretrained(str(merged_dir), safe_serialization=True)
        tok.save_pretrained(str(merged_dir))
        # Run pinned llama.cpp conversion/quantization using merged_dir
        import subprocess, hashlib
        from train.v4_sft_colab import LLAMA_CPP_PIN, _sha256_file
        gguf_out = out_dir / "gguf"
        gguf_out.mkdir(parents=True, exist_ok=True)
        llama_cpp_dir = Path("/tmp/llama.cpp")
        if not llama_cpp_dir.exists():
            subprocess.run(["git", "clone", "-q", "https://github.com/ggml-org/llama.cpp", str(llama_cpp_dir)], check=True)
            subprocess.run(["git", "-C", str(llama_cpp_dir), "checkout", "-q", LLAMA_CPP_PIN], check=True)
        f16_path = gguf_out / "qwen3_0.6b_v4_grpo-f16.gguf"
        subprocess.run([sys.executable, str(llama_cpp_dir / "convert_hf_to_gguf.py"), str(merged_dir), "--outtype", "f16", "--outfile", str(f16_path)], check=True)
        qbin = llama_cpp_dir / "build" / "bin" / "llama-quantize"
        if not qbin.exists():
            subprocess.run(["cmake", "-S", str(llama_cpp_dir), "-B", str(llama_cpp_dir / "build"), "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_CURL=OFF"], check=True)
            subprocess.run(["cmake", "--build", str(llama_cpp_dir / "build"), "--target", "llama-quantize", "-j4"], check=True)
        artifacts = {"f16": {"file": f16_path.name, "sha256": _sha256_file(f16_path), "bytes": f16_path.stat().st_size}}
        for q in ("Q4_0", "Q4_K_M", "Q8_0"):
            qp = gguf_out / f"qwen3_0.6b_v4_grpo-{q}.gguf"
            subprocess.run([str(qbin), str(f16_path), str(qp), q], check=True)
            artifacts[q] = {"file": qp.name, "sha256": _sha256_file(qp), "bytes": qp.stat().st_size}
        (gguf_out / "SHA256SUMS").write_text("\n".join(f"{v['sha256']}  {v['file']}" for v in artifacts.values()) + "\n", encoding="utf-8")
        gguf_res = {"schema": "vehiclegpt.v4_gguf_export.v1", "llama_cpp_pin": LLAMA_CPP_PIN, "artifacts": artifacts}
        (gguf_out / "gguf_manifest.json").write_text(json.dumps(gguf_res, indent=2), encoding="utf-8")

    summary = {
        "schema": "vehiclegpt.v4_grpo_run.v1",
        "preset": cfg.preset,
        "groups_completed": completed,
        "informative_group_frac": round(inf_groups / max(1, completed), 4),
        "mean_group_reward": round(sum_mean_r / max(1, completed), 4),
        "mean_silent_wrong_rate": round(sum_sw_r / max(1, completed), 4),
        "mean_abstention_rate": round(sum_abs_r / max(1, completed), 4),
        "abstention_collapse_alerts": collapse_alerts,
        "cost_halted": cost_halted,
        "cumulative_cost_usd": round(((time.time() - t_start) / 3600.0) * cfg.gpu_hourly_usd, 4),
        "final_adapter": str(final_dir),
        "dev_eval": dev_eval,
        "gguf_export": gguf_res,
    }
    (out_dir / "grpo_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# Modal remote entrypoint (defined only when `modal` is installed)
if modal is not None:  # pragma: no cover
    app = modal.App("vehiclegpt-v4-dr-grpo")
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git", "cmake", "build-essential")
        .pip_install(
            "torch>=2.4",
            "transformers>=4.49",
            "peft>=0.13",
            "accelerate>=0.34",
            "gguf",
            "sentencepiece",
            "protobuf",
        )
        .add_local_dir(
            str(ROOT),
            remote_path="/workspace",
            ignore=[".git", "results/stream_a_dryrun", "models", "bin", "**/__pycache__"],
        )
    )
    vol = modal.Volume.from_name("vehiclegpt-v4-checkpoints", create_if_missing=True)

    @app.function(image=image, gpu="A10G", timeout=3600 * 4, volumes={"/checkpoints": vol})
    def modal_train(
        intents_rel: str,
        sft_adapter_remote: str,
        preset: str,
        max_cost_usd: float,
        max_groups: int = 256,
        export_gguf: bool = True,
    ) -> dict[str, Any]:
        sys.path.insert(0, "/workspace")
        max_g, def_cap = preset_defaults(preset)
        cfg = DrGRPOConfig(
            sft_adapter=sft_adapter_remote,
            preset=preset,
            max_groups=max_groups or max_g,
            max_cost_usd=min(max_cost_usd, def_cap),
        )
        res = run_gpu_dr_grpo(
            Path("/workspace") / intents_rel,
            Path("/checkpoints") / f"grpo_{preset}",
            cfg,
            export_gguf=export_gguf,
        )
        vol.commit()
        return res

    @app.local_entrypoint()
    def run_modal(
        intents_rel: str = "results/v4_prod/synth/v4_sft_train_clean.jsonl",
        sft_adapter_remote: str = "/checkpoints/v4_sft/adapter_ep2",
        preset: str = "full",
        max_groups: int = 256,
        max_cost_usd: float = 15.0,
        export_gguf: bool = True,
    ) -> None:
        rep = modal_train.remote(intents_rel, sft_adapter_remote, preset, max_cost_usd, max_groups, export_gguf)
        out_path = ROOT / "results" / "v4_prod" / f"v4_grpo_{preset}_report.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--intents", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--sft-adapter", default="")
    ap.add_argument("--preset", default="smoke", choices=["smoke", "full"])
    ap.add_argument("--max-groups", type=int)
    ap.add_argument("--max-cost-usd", type=float)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dry-run-groups", type=int, default=16)
    args = ap.parse_args(argv)

    def_groups, def_cap = preset_defaults(args.preset)
    cfg = DrGRPOConfig(
        model_id=args.model_id,
        sft_adapter=args.sft_adapter,
        preset=args.preset,
        max_groups=args.max_groups or def_groups,
        max_cost_usd=args.max_cost_usd if args.max_cost_usd is not None else def_cap,
    )
    if args.dry_run:
        res = run_dry_run(args.intents, args.out_dir, cfg, n_groups=args.dry_run_groups)
    else:
        res = run_gpu_dr_grpo(args.intents, args.out_dir, cfg)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
