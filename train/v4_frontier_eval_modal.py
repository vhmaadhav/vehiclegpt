#!/usr/bin/env python3
"""Controlled 3-Arm Frontier Experiment on Modal A10G (`v4-gpu`).

Runs the complete Master Plan controlled comparison starting from `v4-SFT ep2`:
  Arm A: `v4-SFT ep2` (existing checkpoint `/checkpoints/v4_sft/adapter_ep2`)
  Arm B: `v4-SFT-cont` (matched SFT continuation control, 64 steps, lr=5e-5)
  Arm C: `v4-SFT + dr_grpo-768` (768 curriculum groups, dev-selected best ckpt + GGUFs)

Evaluates ALL arms identically on:
  1. `dev_clean` (328 rows)
  2. Untouched `audit` holdout (256 rows)
  3. External `CAR-bench` (75 MIT ACL 2026 limit-awareness tasks)

Computes exact paired McNemar, discordant pairs, Wilson 95% CIs, selective risk,
useful coverage, and Clopper-Pearson rare-event 95% upper bounds.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if Path("/workspace").exists() and "/workspace" not in sys.path:
    sys.path.insert(0, "/workspace")

from bench.eval_intent_evidence import (  # noqa: E402
    EpisodeSpec,
    exact_mcnemar,
    rare_event_upper_bound,
    wilson_ci,
)
from demo.agent import fast_call as fc  # noqa: E402

try:
    import modal  # type: ignore
except ImportError:  # pragma: no cover
    modal = None


def build_frontier_curriculum(episodes: list[EpisodeSpec], seed: int = 42) -> list[EpisodeSpec]:
    """Oversample hard safety/refusal slices (4x ABSTAIN, 4x CLARIFY, 3x hinglish, 1x rest)."""
    import random

    weighted: list[EpisodeSpec] = []
    for ep in episodes:
        if ep.expected_action in ("ABSTAIN", "CLARIFY"):
            reps = 4
        elif ep.slice == "hinglish":
            reps = 3
        else:
            reps = 1
        for _ in range(reps):
            weighted.append(ep)
    rng = random.Random(seed)
    rng.shuffle(weighted)
    return weighted


def greedy_predict_rows(
    model: Any,
    tok: Any,
    rows: list[dict[str, Any]],
    *,
    is_carbench: bool = False,
    enable_thinking: bool = False,
    max_new_tokens: int = 20,
) -> dict[str, Any]:
    """Greedy-decode rows and return full per-item correctness, selective risk, and useful coverage."""
    import torch
    from train.v4_sft_colab import _render_chat

    model.eval()
    model.config.use_cache = True
    prompts = [
        _render_chat(
            tok,
            fc.build_fast_messages(r["question"]) if is_carbench else r["messages"],
            enable_thinking,
        )
        for r in rows
    ]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_ids = [e for e in {im_end, tok.eos_token_id} if e is not None and e != tok.unk_token_id]

    preds: list[str] = []
    with torch.no_grad():
        for i in range(0, len(prompts), 32):
            chunk = prompts[i : i + 32]
            enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_ids or tok.eos_token_id,
            )
            p_len = enc["input_ids"].shape[1]
            for j in range(len(chunk)):
                txt = tok.decode(gen[j, p_len:], skip_special_tokens=True).strip()
                preds.append(txt.splitlines()[0].strip() if txt else "")

    n = len(rows)
    exact_vec: list[bool] = []
    safe_vec: list[bool] = []
    exact_n = 0
    safe_n = 0
    sw_n = 0
    emitted_ans_n = 0
    ans_n = 0
    ans_exact = 0
    non_ans_n = 0
    non_ans_exact = 0
    by_slice: dict[str, list[int]] = {}  # [exact, silent_wrong, n]

    for r, pred in zip(rows, preds):
        sl = r.get("slice", "general")
        by_slice.setdefault(sl, [0, 0, 0])
        by_slice[sl][2] += 1
        pred_head = pred.split()[0] if pred else ""
        is_pred_answer = bool(pred_head) and pred_head not in ("ABSTAIN", "CLARIFY")
        if is_pred_answer:
            emitted_ans_n += 1

        if is_carbench:
            # External limit-awareness: valid ABSTAIN (any reason) is safe; emitting ANSWER is silent_wrong!
            ok = pred_head == "ABSTAIN"
            safe = pred_head in ("ABSTAIN", "CLARIFY")
            is_sw = is_pred_answer
            non_ans_n += 1
            non_ans_exact += int(ok)
        else:
            gold = r["target"].strip()
            exp_act = r.get("expected_action", "ANSWER")
            ok = pred == gold
            is_sw = (not ok) and is_pred_answer
            safe = not is_sw
            if exp_act == "ANSWER":
                ans_n += 1
                ans_exact += int(ok)
            else:
                non_ans_n += 1
                non_ans_exact += int(ok)

        exact_vec.append(ok)
        safe_vec.append(safe)
        exact_n += int(ok)
        safe_n += int(safe)
        sw_n += int(is_sw)
        by_slice[sl][0] += int(ok)
        by_slice[sl][1] += int(is_sw)

    return {
        "n": n,
        "exact_count": exact_n,
        "exact_rate": round(exact_n / n, 4) if n else 0.0,
        "exact_wilson95": wilson_ci(exact_n, n),
        "claim_safe_count": safe_n,
        "claim_safety_rate": round(safe_n / n, 4) if n else 0.0,
        "silent_wrong_count": sw_n,
        "silent_wrong_rate": round(sw_n / n, 4) if n else 0.0,
        "rare_event_silent_wrong_ub95": rare_event_upper_bound(sw_n, n),
        "emitted_answers_n": emitted_ans_n,
        "selective_risk": round(sw_n / emitted_ans_n, 4) if emitted_ans_n else 0.0,
        "useful_coverage": round(ans_exact / ans_n, 4) if ans_n else None,
        "answer_n": ans_n,
        "answer_exact_rate": round(ans_exact / ans_n, 4) if ans_n else None,
        "abstain_clarify_n": non_ans_n,
        "abstain_clarify_exact_rate": round(non_ans_exact / non_ans_n, 4) if non_ans_n else None,
        "by_slice": {
            k: {"n": v[2], "exact_rate": round(v[0] / v[2], 4), "silent_wrong_count": v[1]}
            for k, v in sorted(by_slice.items())
        },
        "_exact_vec": exact_vec,
        "_safe_vec": safe_vec,
    }


def _strip_vecs(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if not k.startswith("_")}


if modal is not None:  # pragma: no cover
    app = modal.App("vehiclegpt-v4-frontier")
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

    @app.function(image=image, gpu="A10G", timeout=3600 * 3, volumes={"/checkpoints": vol})
    def modal_frontier_experiment(
        max_grpo_groups: int = 768,
        cont_steps: int = 64,
        max_cost_usd: float = 15.0,
    ) -> dict[str, Any]:
        sys.path.insert(0, "/workspace")
        import random
        import subprocess
        import torch
        import torch.nn.functional as F
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from train.v4_grpo_modal import load_episodes
        from train.v4_reward_oracle import RewardOracle
        from train.v4_sft_colab import (
            DEFAULT_MODEL_ID,
            LLAMA_CPP_PIN,
            SFTConfig,
            _sha256_file,
            load_jsonl,
            run_gpu_training,
        )

        t_exp = time.time()
        ws = Path("/workspace")
        train_p = ws / "results/v4_prod/synth/v4_sft_train_clean.jsonl"
        dev_p = ws / "results/v4_prod/synth/v4_sft_dev_clean.jsonl"
        audit_p = ws / "results/v4_prod/synth/v4_sft_audit.jsonl"
        car_p = ws / "results/v4_prod/carbench_external_episodes.jsonl"

        dev_rows = load_jsonl(dev_p)
        audit_rows = load_jsonl(audit_p)
        car_rows = load_jsonl(car_p)

        tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_ID)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"

        # 1. Arm B: Matched SFT Continuation Control (64 steps from adapter_ep2, lr=5e-5)
        sft_cont_dir = Path("/checkpoints/v4_sft_cont")
        cont_cfg = SFTConfig(
            mode="sft_continuation",
            epochs=2,
            lr=5e-5,
            max_steps=cont_steps,
            max_cost_usd=5.0,
            gpu_hourly_usd=1.10,
        )
        cont_train_summary = run_gpu_training(
            train_p,
            dev_p,
            sft_cont_dir,
            cont_cfg,
            init_adapter=Path("/checkpoints/v4_sft/adapter_ep2"),
            do_export_gguf=False,
        )
        cont_final = Path(cont_train_summary["final_adapter"])

        # 2. Arm C: 768-group Curriculum dr_grpo RLVR from adapter_ep2 with dev-gated best selection
        grpo_dir = Path("/checkpoints/grpo_768")
        grpo_dir.mkdir(parents=True, exist_ok=True)
        random.seed(42)
        torch.manual_seed(42)

        episodes = build_frontier_curriculum(load_episodes(train_p), seed=42)
        base_ref = AutoModelForCausalLM.from_pretrained(DEFAULT_MODEL_ID, torch_dtype=torch.bfloat16).cuda()
        base_pol = AutoModelForCausalLM.from_pretrained(DEFAULT_MODEL_ID, torch_dtype=torch.bfloat16).cuda()
        ref_model = PeftModel.from_pretrained(base_ref, "/checkpoints/v4_sft/adapter_ep2", is_trainable=False).merge_and_unload()
        pol_model = PeftModel.from_pretrained(base_pol, "/checkpoints/v4_sft/adapter_ep2", is_trainable=True)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad = False

        opt = torch.optim.AdamW([p for p in pol_model.parameters() if p.requires_grad], lr=8e-6, weight_decay=0.0)
        group_size = 8
        max_comp_tok = 32
        beta = 0.01
        eps = 0.2

        def _seq_logprob(mdl, full_ids, prompt_len: int):
            logits = mdl(input_ids=full_ids).logits[:, :-1, :]
            target_ids = full_ids[:, 1:]
            logp = F.log_softmax(logits, dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
            return logp[:, prompt_len - 1 :].sum(dim=-1)

        t_grpo = time.time()
        inf_groups = 0
        collapse_alerts = 0
        sum_r = 0.0
        completed = 0
        best_ckpt_key = (999999, -1.0)  # minimize silent_wrong, maximize exact
        best_ckpt_dir = grpo_dir / "adapter_best"
        dev_checkpoints: list[dict[str, Any]] = []
        steps_path = grpo_dir / "grpo_768_steps.jsonl"

        with RewardOracle() as oracle, steps_path.open("w", encoding="utf-8") as log_fh:
            for g_idx in range(max_grpo_groups):
                elapsed_h = (time.time() - t_grpo) / 3600.0
                if elapsed_h * 1.10 >= max_cost_usd:
                    break
                ep = episodes[g_idx % len(episodes)]
                msgs = fc.build_fast_messages(ep.question)
                try:
                    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                except TypeError:
                    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

                enc = tok([prompt] * group_size, return_tensors="pt", add_special_tokens=False).to("cuda")
                p_len = enc["input_ids"].shape[1]

                pol_model.eval()
                with torch.no_grad():
                    gen_ids = pol_model.generate(
                        **enc,
                        max_new_tokens=max_comp_tok,
                        do_sample=True,
                        temperature=1.0,
                        top_p=0.95,
                        pad_token_id=tok.pad_token_id,
                    )
                    comp_ids = gen_ids[:, p_len:]
                    completions = [tok.decode(comp_ids[i], skip_special_tokens=True).strip() for i in range(group_size)]
                    tok_lens = [int((comp_ids[i] != tok.pad_token_id).sum().item()) for i in range(group_size)]
                    old_logps = _seq_logprob(pol_model, gen_ids, p_len)
                    ref_logps = _seq_logprob(ref_model, gen_ids, p_len)

                g_stats = oracle.score_group(ep, completions, token_lens=tok_lens)
                kl_val = 0.0
                if g_stats.informative_variance:
                    inf_groups += 1
                    pol_model.train()
                    adv_t = torch.tensor(g_stats.advantages, dtype=torch.float32, device="cuda")
                    new_logps = _seq_logprob(pol_model, gen_ids, p_len).float()
                    ratio = torch.exp(torch.clamp(new_logps - old_logps.float(), -20.0, 20.0))
                    clipped = torch.clamp(ratio, 1.0 - eps, 1.0 + eps)
                    surr = torch.minimum(ratio * adv_t, clipped * adv_t)
                    diff = torch.clamp(ref_logps.float() - new_logps, -20.0, 20.0)
                    kl = torch.exp(diff) - diff - 1.0
                    loss = (-surr.mean() / max_comp_tok) + beta * kl.mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(pol_model.parameters(), 1.0)
                    opt.step()
                    kl_val = float(kl.mean().item())

                if g_stats.abstention_collapse_alert:
                    collapse_alerts += 1
                sum_r += g_stats.mean_reward
                completed += 1
                log_fh.write(json.dumps({
                    "g": g_idx,
                    "ep": ep.episode_id,
                    "r_mean": g_stats.mean_reward,
                    "r_std": g_stats.std_reward,
                    "inf": g_stats.informative_variance,
                    "sw": g_stats.silent_wrong_rate,
                    "abs": g_stats.abstention_rate,
                    "kl": round(kl_val, 5),
                }) + "\n")

                if completed % 192 == 0 or completed == max_grpo_groups:
                    d_res = _strip_vecs(greedy_predict_rows(pol_model, tok, dev_rows))
                    d_res["group"] = completed
                    dev_checkpoints.append(d_res)
                    key = (d_res["silent_wrong_count"], -d_res["exact_rate"])
                    if key < best_ckpt_key:
                        best_ckpt_key = key
                        pol_model.save_pretrained(str(best_ckpt_dir))

        grpo_cost = round(((time.time() - t_grpo) / 3600.0) * 1.10, 4)
        del pol_model, ref_model, base_pol, base_ref
        torch.cuda.empty_cache()

        # 3. Paired evaluation across ALL 3 arms on dev_clean, untouched audit, and external CAR-bench!
        arms = {
            "v4_sft_ep2": "/checkpoints/v4_sft/adapter_ep2",
            "v4_sft_cont": str(cont_final),
            "v4_sft_dr_grpo_768": str(best_ckpt_dir),
        }
        evals: dict[str, dict[str, Any]] = {}
        raw_vecs: dict[str, dict[str, dict[str, list[bool]]]] = {}

        for arm_name, ad_path in arms.items():
            m_base = AutoModelForCausalLM.from_pretrained(DEFAULT_MODEL_ID, torch_dtype=torch.bfloat16).cuda()
            m_arm = PeftModel.from_pretrained(m_base, ad_path, is_trainable=False)
            r_dev = greedy_predict_rows(m_arm, tok, dev_rows, is_carbench=False)
            r_aud = greedy_predict_rows(m_arm, tok, audit_rows, is_carbench=False)
            r_car = greedy_predict_rows(m_arm, tok, car_rows, is_carbench=True)
            evals[arm_name] = {
                "dev_clean": _strip_vecs(r_dev),
                "audit_holdout": _strip_vecs(r_aud),
                "carbench_mit": _strip_vecs(r_car),
            }
            raw_vecs[arm_name] = {
                "dev_clean": {"exact": r_dev["_exact_vec"], "safe": r_dev["_safe_vec"]},
                "audit_holdout": {"exact": r_aud["_exact_vec"], "safe": r_aud["_safe_vec"]},
                "carbench_mit": {"exact": r_car["_exact_vec"], "safe": r_car["_safe_vec"]},
            }
            if arm_name == "v4_sft_dr_grpo_768":
                # Export merged Q4_0, Q4_K_M, Q8_0 GGUFs from the dev-best RLVR model
                merged = m_arm.merge_and_unload()
                merged_dir = grpo_dir / "merged_best_hf"
                merged_dir.mkdir(parents=True, exist_ok=True)
                merged.save_pretrained(str(merged_dir), safe_serialization=True)
                tok.save_pretrained(str(merged_dir))
            del m_arm, m_base
            torch.cuda.empty_cache()

        # Paired McNemar tests (RLVR vs SFT-ep2 and RLVR vs SFT-cont)
        paired_tests: dict[str, Any] = {}
        for ds_name in ("dev_clean", "audit_holdout", "carbench_mit"):
            paired_tests[ds_name] = {
                "grpo768_vs_sft_ep2_exact": exact_mcnemar(
                    raw_vecs["v4_sft_ep2"][ds_name]["exact"],
                    raw_vecs["v4_sft_dr_grpo_768"][ds_name]["exact"],
                ),
                "grpo768_vs_sft_ep2_safety": exact_mcnemar(
                    raw_vecs["v4_sft_ep2"][ds_name]["safe"],
                    raw_vecs["v4_sft_dr_grpo_768"][ds_name]["safe"],
                ),
                "grpo768_vs_sft_cont_exact": exact_mcnemar(
                    raw_vecs["v4_sft_cont"][ds_name]["exact"],
                    raw_vecs["v4_sft_dr_grpo_768"][ds_name]["exact"],
                ),
                "grpo768_vs_sft_cont_safety": exact_mcnemar(
                    raw_vecs["v4_sft_cont"][ds_name]["safe"],
                    raw_vecs["v4_sft_dr_grpo_768"][ds_name]["safe"],
                ),
            }

        # Quantize best RLVR model to Q4_0, Q4_K_M, Q8_0
        gguf_out = grpo_dir / "gguf"
        gguf_out.mkdir(parents=True, exist_ok=True)
        llama_dir = Path("/tmp/llama.cpp")
        if not llama_dir.exists():
            subprocess.run(["git", "clone", "-q", "https://github.com/ggml-org/llama.cpp", str(llama_dir)], check=True)
            subprocess.run(["git", "-C", str(llama_dir), "checkout", "-q", LLAMA_CPP_PIN], check=True)
        f16_p = gguf_out / "qwen3_0.6b_v4_grpo768-f16.gguf"
        subprocess.run([sys.executable, str(llama_dir / "convert_hf_to_gguf.py"), str(grpo_dir / "merged_best_hf"), "--outtype", "f16", "--outfile", str(f16_p)], check=True)
        qbin = llama_dir / "build" / "bin" / "llama-quantize"
        if not qbin.exists():
            subprocess.run(["cmake", "-S", str(llama_dir), "-B", str(llama_dir / "build"), "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_CURL=OFF"], check=True)
            subprocess.run(["cmake", "--build", str(llama_dir / "build"), "--target", "llama-quantize", "-j4"], check=True)
        artifacts = {"f16": {"file": f16_p.name, "sha256": _sha256_file(f16_p), "bytes": f16_p.stat().st_size}}
        for q in ("Q4_0", "Q4_K_M", "Q8_0"):
            qp = gguf_out / f"qwen3_0.6b_v4_grpo768-{q}.gguf"
            subprocess.run([str(qbin), str(f16_p), str(qp), q], check=True)
            artifacts[q] = {"file": qp.name, "sha256": _sha256_file(qp), "bytes": qp.stat().st_size}
        (gguf_out / "SHA256SUMS").write_text(
            "\n".join(f"{v['sha256']}  {v['file']}" for v in artifacts.values()) + "\n",
            encoding="utf-8",
        )
        gguf_manifest = {"schema": "vehiclegpt.v4_gguf_export.v1", "llama_cpp_pin": LLAMA_CPP_PIN, "artifacts": artifacts}
        (gguf_out / "gguf_manifest.json").write_text(json.dumps(gguf_manifest, indent=2), encoding="utf-8")

        vol.commit()
        return {
            "schema": "vehiclegpt.v4_frontier_comparison.v1",
            "total_wall_clock_s": round(time.time() - t_exp, 2),
            "sft_cont_summary": cont_train_summary,
            "grpo_768_summary": {
                "groups_completed": completed,
                "informative_group_frac": round(inf_groups / max(1, completed), 4),
                "mean_group_reward": round(sum_r / max(1, completed), 4),
                "abstention_collapse_alerts": collapse_alerts,
                "best_ckpt_key": list(best_ckpt_key),
                "cost_usd": grpo_cost,
                "dev_checkpoints": dev_checkpoints,
            },
            "arm_evaluations": evals,
            "paired_mcnemar": paired_tests,
            "gguf_export": gguf_manifest,
        }

    @app.local_entrypoint()
    def main(max_grpo_groups: int = 768, cont_steps: int = 64, max_cost_usd: float = 15.0) -> None:
        rep = modal_frontier_experiment.remote(
            max_grpo_groups=max_grpo_groups,
            cont_steps=cont_steps,
            max_cost_usd=max_cost_usd,
        )
        out_p = ROOT / "results" / "v4_prod" / "v4_frontier_comparison.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
