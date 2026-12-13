#!/usr/bin/env python3
"""Modal A10G Dev-Gated Post-Merge `dr_grpo` RLVR Polish Experiment (v4 Track).

Loads each lossless Multi-Parent Merged model (`/checkpoints/v4_multiparent/<slug>/merged_hf`)
and applies a gentle 256-group low-rank `dr_grpo` RLVR polish (`r=8, alpha=16, lr=3e-6, beta=0.04`)
using Snapshot A/B `RewardOracle`, strictly gated on `dev_clean` Pareto utility:
  `adopted = (best_polish_utility > merged_baseline_utility)`.

Evaluates blindly once on `audit_holdout` (256), external MIT `CAR-bench` (75), and US `NHTSA EV OOD` (80)
with exact paired McNemar vs the unpolished Multi-Parent Merge, and exports GGUFs (`Q4_0`, `Q4_K_M`, `Q8_0`)
for every adopted post-merge RLVR winner under `/checkpoints/v4_postmerge/<slug>/gguf/`.
"""
from __future__ import annotations

import gc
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

from bench.eval_intent_evidence import exact_mcnemar  # noqa: E402
from demo.agent import fast_call as fc  # noqa: E402
from train.v4_distill_rlvr_modal import eval_all_4_splits, prepare_nhtsa_eval_rows  # noqa: E402
from train.v4_frontier_eval_modal import _strip_vecs, build_frontier_curriculum, greedy_predict_rows  # noqa: E402
from train.v4_minicpm5_modal import export_named_gguf  # noqa: E402
from train.v4_multiparent_merge_modal import pareto_score  # noqa: E402

try:
    import modal  # type: ignore
except ImportError:  # pragma: no cover
    modal = None


if modal is not None:  # pragma: no cover
    app = modal.App("vehiclegpt-v4-postmerge-rlvr")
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
            "safetensors",
            "numpy",
        )
        .add_local_dir(
            str(ROOT),
            remote_path="/workspace",
            ignore=[".git", "results/stream_a_dryrun", "models", "bin", "**/__pycache__"],
        )
    )
    vol = modal.Volume.from_name("vehiclegpt-v4-checkpoints", create_if_missing=True)

    @app.function(image=image, gpu="A10G", timeout=3600 * 2, volumes={"/checkpoints": vol})
    def modal_postmerge_rlvr(grpo_groups: int = 256, max_cost_usd: float = 6.0) -> dict[str, Any]:
        sys.path.insert(0, "/workspace")
        import random
        import torch
        import torch.nn.functional as F
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from train.v4_grpo_modal import load_episodes
        from train.v4_reward_oracle import RewardOracle
        from train.v4_sft_colab import LORA_TARGET_MODULES, _render_chat, load_jsonl

        t_start = time.time()
        ws = Path("/workspace")
        train_p = ws / "results/v4_prod/synth/v4_sft_train_clean.jsonl"
        dev_rows = load_jsonl(ws / "results/v4_prod/synth/v4_sft_dev_clean.jsonl")
        audit_rows = load_jsonl(ws / "results/v4_prod/synth/v4_sft_audit.jsonl")
        car_rows = load_jsonl(ws / "results/v4_prod/carbench_external_episodes.jsonl")
        nhtsa_rows = prepare_nhtsa_eval_rows(load_jsonl(ws / "results/v4_prod/nhtsa_ev_ood_prompts.jsonl"))

        episodes = build_frontier_curriculum(load_episodes(train_p), seed=77)
        tracks = ("qwen3_0.6b", "minicpm5_1b", "qwen3_1.7b")
        out_root = Path("/checkpoints/v4_postmerge")
        results: dict[str, Any] = {}

        for slug in tracks:
            merged_dir = Path("/checkpoints/v4_multiparent") / slug / "merged_hf"
            if not merged_dir.exists():
                results[slug] = {"status": "skipped_missing_merged_hf"}
                continue
            if ((time.time() - t_start) / 3600.0) * 1.10 >= max_cost_usd:
                results[slug] = {"status": "skipped_cost_cap"}
                continue

            print(f"[Post-Merge RLVR] Evaluating merged baseline + polishing {slug}...", flush=True)
            tok = AutoTokenizer.from_pretrained(str(merged_dir))
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            tok.padding_side = "left"
            im_end = tok.convert_tokens_to_ids("<|im_end|>")
            base_eos = tok.eos_token_id if isinstance(tok.eos_token_id, int) else (tok.eos_token_id[0] if tok.eos_token_id else None)
            eos_ids = [e for e in {im_end, base_eos} if e is not None and e != tok.unk_token_id]

            ref_model = AutoModelForCausalLM.from_pretrained(str(merged_dir), torch_dtype=torch.bfloat16).cuda()
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad = False

            # Baseline unpolished Multi-Parent Merge evals across all 4 splits
            base_evals, base_vecs = eval_all_4_splits(ref_model, tok, dev_rows, audit_rows, car_rows, nhtsa_rows)
            merged_util = pareto_score(base_evals["dev_clean"])
            base_evals["dev_clean"]["pareto_utility"] = merged_util

            random.seed(77)
            torch.manual_seed(77)
            pol_base = AutoModelForCausalLM.from_pretrained(str(merged_dir), torch_dtype=torch.bfloat16).cuda()
            lcfg = LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=list(LORA_TARGET_MODULES),
            )
            pol_model = get_peft_model(pol_base, lcfg)
            opt = torch.optim.AdamW([p for p in pol_model.parameters() if p.requires_grad], lr=3e-6, weight_decay=0.0)

            group_size = 8
            max_comp_tok = 32
            beta = 0.04
            eps = 0.2

            def _completion_mask(comp_ids) -> Any:
                bsz, tlen = comp_ids.shape
                mask = torch.ones((bsz, tlen), dtype=torch.float32, device=comp_ids.device)
                stop_set = set(eos_ids)
                for i in range(bsz):
                    row = comp_ids[i].tolist()
                    for j, tid in enumerate(row):
                        if tid in stop_set:
                            if j + 1 < tlen:
                                mask[i, j + 1 :] = 0.0
                            break
                return mask

            def _seq_logprob(mdl, full_ids, prompt_len: int, comp_mask):
                logits = mdl(input_ids=full_ids).logits[:, :-1, :]
                target_ids = full_ids[:, 1:]
                logp = F.log_softmax(logits, dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
                return (logp[:, prompt_len - 1 :] * comp_mask).sum(dim=-1)

            slug_dir = out_root / slug
            best_ad_dir = slug_dir / "adapter_best"
            best_ad_dir.mkdir(parents=True, exist_ok=True)
            best_util = merged_util
            adopted = False
            dev_ckpts: list[dict[str, Any]] = []
            inf_groups = 0
            sum_r = 0.0
            completed = 0

            with RewardOracle() as oracle:
                for g_idx in range(grpo_groups):
                    if ((time.time() - t_start) / 3600.0) * 1.10 >= max_cost_usd:
                        break
                    ep = episodes[g_idx % len(episodes)]
                    prompt = _render_chat(tok, fc.build_fast_messages(ep.question), False)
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
                            eos_token_id=eos_ids or base_eos,
                        )
                        comp_ids = gen_ids[:, p_len:]
                        comp_mask = _completion_mask(comp_ids)
                        tok_lens = [int(comp_mask[i].sum().item()) for i in range(group_size)]
                        completions = [tok.decode(comp_ids[i, : tok_lens[i]], skip_special_tokens=True).strip() for i in range(group_size)]
                        old_logps = _seq_logprob(pol_model, gen_ids, p_len, comp_mask)
                        ref_logps = _seq_logprob(ref_model, gen_ids, p_len, comp_mask)

                    g_stats = oracle.score_group(ep, completions, token_lens=tok_lens)
                    if g_stats.informative_variance:
                        inf_groups += 1
                        pol_model.train()
                        adv_t = torch.tensor(g_stats.advantages, dtype=torch.float32, device="cuda")
                        new_logps = _seq_logprob(pol_model, gen_ids, p_len, comp_mask).float()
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

                    sum_r += g_stats.mean_reward
                    completed += 1
                    if completed % 128 == 0 or completed == grpo_groups:
                        d_res = _strip_vecs(greedy_predict_rows(pol_model, tok, dev_rows, max_new_tokens=24))
                        util = pareto_score(d_res)
                        d_res["group"] = completed
                        d_res["pareto_utility"] = util
                        dev_ckpts.append(d_res)
                        if util > best_util:
                            best_util = util
                            adopted = True
                            pol_model.save_pretrained(str(best_ad_dir))

            # If no dev ckpt strictly beat unpolished merge, save final adapter anyway for diagnostics
            if not adopted:
                pol_model.save_pretrained(str(best_ad_dir))

            del pol_model, pol_base, ref_model, opt
            gc.collect()
            torch.cuda.empty_cache()

            m_b = AutoModelForCausalLM.from_pretrained(str(merged_dir), torch_dtype=torch.bfloat16).cuda()
            m_pol = PeftModel.from_pretrained(m_b, str(best_ad_dir), is_trainable=False)
            pol_evals, pol_vecs = eval_all_4_splits(m_pol, tok, dev_rows, audit_rows, car_rows, nhtsa_rows)
            del m_pol, m_b
            gc.collect()
            torch.cuda.empty_cache()

            gguf_man = None
            if adopted:
                gguf_man = export_named_gguf(
                    str(merged_dir),
                    best_ad_dir,
                    slug_dir / "gguf",
                    f"{slug}_v4_multiparent_postrlvr",
                )

            paired = {
                ds: {
                    "exact": exact_mcnemar(base_vecs[ds]["exact"], pol_vecs[ds]["exact"]),
                    "safety": exact_mcnemar(base_vecs[ds]["safe"], pol_vecs[ds]["safe"]),
                }
                for ds in ("dev_clean", "audit_holdout", "carbench_mit", "nhtsa_ev_ood")
            }
            results[slug] = {
                "adopted": adopted,
                "merged_dev_pareto_utility": merged_util,
                "best_polish_dev_pareto_utility": best_util,
                "groups_completed": completed,
                "informative_group_frac": round(inf_groups / max(1, completed), 4),
                "mean_group_reward": round(sum_r / max(1, completed), 4),
                "dev_checkpoints": dev_ckpts,
                "unpolished_merge_evals": base_evals,
                "post_rlvr_evals": pol_evals,
                "paired_mcnemar_vs_merge": paired,
                "gguf_export": gguf_man,
            }

        vol.commit()
        elapsed_s = round(time.time() - t_start, 2)
        return {
            "schema": "vehiclegpt.v4_postmerge_rlvr.v1",
            "total_wall_clock_s": elapsed_s,
            "estimated_cost_usd": round((elapsed_s / 3600.0) * 1.10, 4),
            "tracks": results,
        }

    @app.local_entrypoint()
    def main(grpo_groups: int = 256, max_cost_usd: float = 6.0) -> None:
        rep = modal_postmerge_rlvr.remote(grpo_groups=grpo_groups, max_cost_usd=max_cost_usd)
        out_p = ROOT / "results" / "v4_prod" / "v4_postmerge_rlvr_report.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
