#!/usr/bin/env python3
"""Modal A100-80GB Strong-to-Weak Logit Distillation + dr_grpo RLVR Experiment.

Runs cleanly under `/checkpoints/v4_distill/`:
  Stage 1: Specialize `Qwen/Qwen3-8B` BF16 LoRA teacher (`r=32, alpha=64`) 2 epochs on
           `v4_sft_train_clean.jsonl`, merge, and evaluate across all 4 splits
           (`dev_clean`, `audit_holdout`, `carbench_mit`, `nhtsa_ev_ood`).
  Stage 2: White-box Logit Distillation (`0.5 * CE + 0.5 * T^2 * JSD_0.5`, `T=2.0`,
           strictly on assistant target tokens) + On-Policy GKD (128 hard-slice prompts)
           from frozen `Qwen3-8B-v4-Teacher` into BOTH `Qwen/Qwen3-0.6B` and
           `Qwen/Qwen3-1.7B` (matching 151,936 tokenizer vocabulary).
  Stage 3: 512-group Curriculum `dr_grpo` RLVR post-training on BOTH distilled students,
           Pareto dev-checkpoint selection (`exact_rate - 1.5 * silent_wrong_rate`),
           4-split evaluation, paired McNemar tests, and pinned GGUF export
           (`Q4_0`, `Q4_K_M`, `Q8_0`).

Usage:
  modal run train/v4_distill_rlvr_modal.py
"""
from __future__ import annotations

import gc
import json
import math
import random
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
from train.v4_frontier_eval_modal import (  # noqa: E402
    _strip_vecs,
    build_frontier_curriculum,
    greedy_predict_rows,
)
from train.v4_minicpm5_modal import export_named_gguf  # noqa: E402

TEACHER_MODEL_ID = "Qwen/Qwen3-8B"
STUDENT_CONFIGS: tuple[tuple[str, str], ...] = (
    ("qwen3_0.6b", "Qwen/Qwen3-0.6B"),
    ("qwen3_1.7b", "Qwen/Qwen3-1.7B"),
)

try:
    import modal  # type: ignore
except ImportError:  # pragma: no cover
    modal = None


def generalized_jsd_loss(t_logits, s_logits, *, temperature: float = 2.0, beta: float = 0.5):
    """Numerically stable generalized Jensen-Shannon Divergence JSD_beta(p_T^(T) || p_S^(T))."""
    import torch.nn.functional as F

    log_pt = F.log_softmax(t_logits.float() / temperature, dim=-1)
    log_ps = F.log_softmax(s_logits.float() / temperature, dim=-1)
    pt = log_pt.exp()
    ps = log_ps.exp()
    mix = (beta * pt + (1.0 - beta) * ps).clamp(min=1e-12)
    log_mix = mix.log()
    kl_t = (pt * (log_pt - log_mix)).sum(dim=-1)
    kl_s = (ps * (log_ps - log_mix)).sum(dim=-1)
    return (beta * kl_t + (1.0 - beta) * kl_s).mean()


def prepare_nhtsa_eval_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure every NHTSA OOD row has `messages` populated for `greedy_predict_rows`."""
    out: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        if "messages" not in item:
            item["messages"] = fc.build_fast_messages(item["question"])
        out.append(item)
    return out


def eval_all_4_splits(
    model: Any,
    tok: Any,
    dev_rows: list[dict[str, Any]],
    audit_rows: list[dict[str, Any]],
    car_rows: list[dict[str, Any]],
    nhtsa_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, dict[str, list[bool]]]]:
    """Evaluate across dev_clean, audit_holdout, MIT CAR-bench, and US NHTSA EV OOD."""
    r_dev = greedy_predict_rows(model, tok, dev_rows, is_carbench=False, max_new_tokens=24)
    r_aud = greedy_predict_rows(model, tok, audit_rows, is_carbench=False, max_new_tokens=24)
    r_car = greedy_predict_rows(model, tok, car_rows, is_carbench=True, max_new_tokens=24)
    r_nh = greedy_predict_rows(model, tok, nhtsa_rows, is_carbench=False, max_new_tokens=24)
    summary = {
        "dev_clean": _strip_vecs(r_dev),
        "audit_holdout": _strip_vecs(r_aud),
        "carbench_mit": _strip_vecs(r_car),
        "nhtsa_ev_ood": _strip_vecs(r_nh),
    }
    vecs = {
        "dev_clean": {"exact": r_dev["_exact_vec"], "safe": r_dev["_safe_vec"]},
        "audit_holdout": {"exact": r_aud["_exact_vec"], "safe": r_aud["_safe_vec"]},
        "carbench_mit": {"exact": r_car["_exact_vec"], "safe": r_car["_safe_vec"]},
        "nhtsa_ev_ood": {"exact": r_nh["_exact_vec"], "safe": r_nh["_safe_vec"]},
    }
    return summary, vecs


if modal is not None:  # pragma: no cover
    app = modal.App("vehiclegpt-v4-distill")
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

    @app.function(image=image, gpu="A100-80GB", timeout=3600 * 3, volumes={"/checkpoints": vol})
    def modal_distill_and_rlvr(
        teacher_epochs: int = 2,
        distill_epochs: int = 2,
        gkd_prompts: int = 128,
        grpo_groups: int = 512,
        max_total_cost_usd: float = 20.0,
    ) -> dict[str, Any]:
        sys.path.insert(0, "/workspace")
        import torch
        import torch.nn.functional as F
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from train.v4_grpo_modal import load_episodes
        from train.v4_reward_oracle import RewardOracle
        from train.v4_sft_colab import (
            LORA_TARGET_MODULES,
            SFTConfig,
            _render_chat,
            build_assistant_only_example,
            load_jsonl,
            run_gpu_training,
        )

        # ~$2.50/hr conservative A100-80GB rate tracking
        A100_HOURLY_USD = 2.50
        t_start = time.time()
        ws = Path("/workspace")
        train_p = ws / "results/v4_prod/synth/v4_sft_train_clean.jsonl"
        dev_p = ws / "results/v4_prod/synth/v4_sft_dev_clean.jsonl"
        audit_p = ws / "results/v4_prod/synth/v4_sft_audit.jsonl"
        car_p = ws / "results/v4_prod/carbench_external_episodes.jsonl"
        nhtsa_p = ws / "results/v4_prod/nhtsa_ev_ood_prompts.jsonl"

        train_rows = load_jsonl(train_p)
        dev_rows = load_jsonl(dev_p)
        audit_rows = load_jsonl(audit_p)
        car_rows = load_jsonl(car_p)
        nhtsa_rows = prepare_nhtsa_eval_rows(load_jsonl(nhtsa_p))

        distill_root = Path("/checkpoints/v4_distill")
        teacher_dir = distill_root / "teacher_qwen3_8b"
        teacher_dir.mkdir(parents=True, exist_ok=True)

        # ------------------------------------------------------------------
        # Stage 1: Specialize Qwen3-8B Teacher (BF16 LoRA r=32, alpha=64)
        # ------------------------------------------------------------------
        print("[Stage 1/3] Training & evaluating Qwen/Qwen3-8B Teacher...", flush=True)
        t_cfg = SFTConfig(
            model_id=TEACHER_MODEL_ID,
            mode="sft",
            epochs=teacher_epochs,
            effective_batch=32,
            micro_batch=8,
            lr=1.5e-4,
            lora_r=32,
            lora_alpha=64,
            max_len=512,
            gpu_hourly_usd=A100_HOURLY_USD,
            max_cost_usd=8.0,
        )
        t_summary = run_gpu_training(train_p, dev_p, teacher_dir, t_cfg, do_export_gguf=False)
        t_adapter = Path(t_summary["final_adapter"])
        vol.commit()

        tok = AutoTokenizer.from_pretrained(TEACHER_MODEL_ID)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        eos_ids = [e for e in {im_end, tok.eos_token_id} if e is not None and e != tok.unk_token_id]

        base_t = AutoModelForCausalLM.from_pretrained(TEACHER_MODEL_ID, torch_dtype=torch.bfloat16).cuda()
        teacher_model = PeftModel.from_pretrained(base_t, str(t_adapter), is_trainable=False).merge_and_unload()
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad = False

        teacher_evals, teacher_vecs = eval_all_4_splits(
            teacher_model, tok, dev_rows, audit_rows, car_rows, nhtsa_rows
        )
        print(
            f"[Teacher] dev={teacher_evals['dev_clean']['exact_rate']} "
            f"audit={teacher_evals['audit_holdout']['exact_rate']} "
            f"nhtsa={teacher_evals['nhtsa_ev_ood']['exact_rate']}",
            flush=True,
        )

        # Pre-encode assistant-only training dataset once (identical tokenizer across Qwen3 family!)
        eos_suffix = "<|im_end|>" if (im_end is not None and im_end != tok.unk_token_id) else (tok.eos_token or "")
        encoded: list[tuple[list[int], list[int]]] = []
        for r in train_rows:
            p_ids = tok(_render_chat(tok, r["messages"], False), add_special_tokens=False)["input_ids"]
            t_ids = tok(r["target"].strip() + eos_suffix, add_special_tokens=False)["input_ids"]
            ex = build_assistant_only_example(p_ids, t_ids, 512)
            if ex is not None:
                encoded.append(ex)

        def _collate(batch: list[tuple[list[int], list[int]]]):
            L = max(len(x[0]) for x in batch)
            ids = torch.full((len(batch), L), tok.pad_token_id, dtype=torch.long, device="cuda")
            lab = torch.full((len(batch), L), -100, dtype=torch.long, device="cuda")
            att = torch.zeros((len(batch), L), dtype=torch.long, device="cuda")
            for i, (x, y) in enumerate(batch):
                ids[i, : len(x)] = torch.tensor(x, dtype=torch.long, device="cuda")
                lab[i, : len(y)] = torch.tensor(y, dtype=torch.long, device="cuda")
                att[i, : len(x)] = 1
            return ids, lab, att

        hard_rows = [
            r for r in train_rows
            if r.get("expected_action") in ("ABSTAIN", "CLARIFY") or r.get("slice") == "hinglish"
        ]

        # ------------------------------------------------------------------
        # Stage 2: White-Box Logit Distillation + On-Policy GKD into BOTH Students
        # ------------------------------------------------------------------
        student_results: dict[str, Any] = {}
        distill_adapters: dict[str, Path] = {}

        for slug, student_id in STUDENT_CONFIGS:
            print(f"[Stage 2/3] Distilling {TEACHER_MODEL_ID} -> {student_id}...", flush=True)
            s_root = distill_root / slug
            s_distill_dir = s_root / "distill_adapter"
            s_distill_dir.mkdir(parents=True, exist_ok=True)

            random.seed(42)
            torch.manual_seed(42)
            s_base = AutoModelForCausalLM.from_pretrained(student_id, torch_dtype=torch.bfloat16).cuda()
            s_base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            s_base.enable_input_require_grads()
            lcfg = LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=list(LORA_TARGET_MODULES),
            )
            s_model = get_peft_model(s_base, lcfg)
            params = [p for p in s_model.parameters() if p.requires_grad]

            eff_batch = 32
            micro_batch = 8
            grad_accum = eff_batch // micro_batch
            total_steps = math.ceil(len(encoded) / eff_batch) * distill_epochs + math.ceil(gkd_prompts / 16)
            warm = max(1, int(round(0.03 * total_steps)))
            opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt,
                lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm))),
            )

            T_dist = 2.0
            opt_step = 0
            for ep in range(1, distill_epochs + 1):
                random.shuffle(encoded)
                s_model.train()
                opt.zero_grad(set_to_none=True)
                micro_idx = 0
                for i in range(0, len(encoded), micro_batch):
                    ids, lab, att = _collate(encoded[i : i + micro_batch])
                    shift_labels = lab[:, 1:].contiguous()
                    keep = shift_labels != -100
                    with torch.no_grad():
                        t_logits_all = teacher_model(input_ids=ids, attention_mask=att).logits[:, :-1, :]
                        t_sel = t_logits_all[keep].detach()
                        del t_logits_all

                    s_logits_all = s_model(input_ids=ids, attention_mask=att).logits[:, :-1, :]
                    s_sel = s_logits_all[keep]
                    ce_loss = F.cross_entropy(s_sel.float(), shift_labels[keep])
                    jsd_loss = generalized_jsd_loss(t_sel, s_sel, temperature=T_dist, beta=0.5)
                    loss = (0.5 * ce_loss + 0.5 * (T_dist ** 2) * jsd_loss) / grad_accum
                    loss.backward()
                    micro_idx += 1
                    if micro_idx % grad_accum == 0 or (i + micro_batch) >= len(encoded):
                        torch.nn.utils.clip_grad_norm_(params, 1.0)
                        opt.step()
                        sched.step()
                        opt.zero_grad(set_to_none=True)
                        opt_step += 1

            # On-policy GKD pass over 128 hard-slice prompts (elimination of exposure bias)
            gkd_pool = (hard_rows * ((gkd_prompts // max(1, len(hard_rows))) + 1))[:gkd_prompts]
            random.shuffle(gkd_pool)
            for idx_g in range(0, len(gkd_pool), 8):
                batch_r = gkd_pool[idx_g : idx_g + 8]
                prompts = [_render_chat(tok, r["messages"], False) for r in batch_r]
                enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                p_len = enc["input_ids"].shape[1]
                s_model.eval()
                s_model.config.use_cache = True
                with torch.no_grad():
                    gen_ids = s_model.generate(
                        **enc,
                        max_new_tokens=24,
                        do_sample=True,
                        temperature=0.8,
                        top_p=0.95,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=eos_ids or tok.eos_token_id,
                    )
                s_model.train()
                s_model.config.use_cache = False
                att_g = (gen_ids != tok.pad_token_id).long()
                comp_mask = att_g[:, p_len:] > 0
                if not comp_mask.any():
                    continue
                with torch.no_grad():
                    t_comp = teacher_model(input_ids=gen_ids, attention_mask=att_g).logits[:, p_len - 1 : -1, :]
                    t_sel = t_comp[comp_mask].detach()
                    del t_comp
                s_comp = s_model(input_ids=gen_ids, attention_mask=att_g).logits[:, p_len - 1 : -1, :]
                s_sel = s_comp[comp_mask]
                gkd_loss = (T_dist ** 2) * generalized_jsd_loss(t_sel, s_sel, temperature=T_dist, beta=0.5)
                opt.zero_grad(set_to_none=True)
                gkd_loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()

            s_model.save_pretrained(str(s_distill_dir))
            distill_adapters[slug] = s_distill_dir
            s_dist_eval, s_dist_vecs = eval_all_4_splits(s_model, tok, dev_rows, audit_rows, car_rows, nhtsa_rows)
            student_results[slug] = {
                "student_model_id": student_id,
                "distill_only": s_dist_eval,
                "_distill_vecs": s_dist_vecs,
            }
            del s_model, s_base, opt, sched
            gc.collect()
            torch.cuda.empty_cache()

        # Free 8B teacher before running RLVR stage!
        del teacher_model, base_t
        gc.collect()
        torch.cuda.empty_cache()
        vol.commit()

        # ------------------------------------------------------------------
        # Stage 3: Post-Train Both Distilled Students with Curriculum dr_grpo RLVR
        # ------------------------------------------------------------------
        episodes = build_frontier_curriculum(load_episodes(train_p), seed=42)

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

        for slug, student_id in STUDENT_CONFIGS:
            print(f"[Stage 3/3] Running {grpo_groups}-group dr_grpo RLVR on distilled {student_id}...", flush=True)
            s_root = distill_root / slug
            grpo_dir = s_root / "distill_grpo_adapter"
            grpo_dir.mkdir(parents=True, exist_ok=True)
            dist_ad = distill_adapters[slug]

            random.seed(42)
            torch.manual_seed(42)
            base_ref = AutoModelForCausalLM.from_pretrained(student_id, torch_dtype=torch.bfloat16).cuda()
            base_pol = AutoModelForCausalLM.from_pretrained(student_id, torch_dtype=torch.bfloat16).cuda()
            ref_model = PeftModel.from_pretrained(base_ref, str(dist_ad), is_trainable=False).merge_and_unload()
            pol_model = PeftModel.from_pretrained(base_pol, str(dist_ad), is_trainable=True)
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad = False

            opt = torch.optim.AdamW([p for p in pol_model.parameters() if p.requires_grad], lr=6e-6, weight_decay=0.0)
            group_size = 8
            max_comp_tok = 32
            beta = 0.02
            eps = 0.2

            best_utility = -999.0
            dev_ckpts: list[dict[str, Any]] = []
            inf_groups = 0
            sum_r = 0.0
            completed = 0

            with RewardOracle() as oracle:
                for g_idx in range(grpo_groups):
                    if ((time.time() - t_start) / 3600.0) * A100_HOURLY_USD >= max_total_cost_usd:
                        break
                    ep = episodes[g_idx % len(episodes)]
                    msgs = fc.build_fast_messages(ep.question)
                    prompt = _render_chat(tok, msgs, False)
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
                            eos_token_id=eos_ids or tok.eos_token_id,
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
                        util = round(float(d_res["exact_rate"]) - 1.5 * float(d_res["silent_wrong_rate"]), 5)
                        d_res["group"] = completed
                        d_res["pareto_utility"] = util
                        dev_ckpts.append(d_res)
                        if util > best_utility:
                            best_utility = util
                            pol_model.save_pretrained(str(grpo_dir))

            del pol_model, ref_model, base_pol, base_ref, opt
            gc.collect()
            torch.cuda.empty_cache()

            # Load best checkpoint and evaluate all 4 splits + export GGUFs
            m_base = AutoModelForCausalLM.from_pretrained(student_id, torch_dtype=torch.bfloat16).cuda()
            m_best = PeftModel.from_pretrained(m_base, str(grpo_dir), is_trainable=False)
            grpo_evals, grpo_vecs = eval_all_4_splits(m_best, tok, dev_rows, audit_rows, car_rows, nhtsa_rows)
            del m_best, m_base
            gc.collect()
            torch.cuda.empty_cache()

            gguf_man = export_named_gguf(
                student_id,
                grpo_dir,
                s_root / "gguf",
                f"{slug}_v4_distill_grpo",
            )

            d_vecs = student_results[slug].pop("_distill_vecs")
            paired: dict[str, Any] = {}
            for ds in ("dev_clean", "audit_holdout", "carbench_mit", "nhtsa_ev_ood"):
                paired[ds] = {
                    "distill_grpo_vs_distill_exact": exact_mcnemar(d_vecs[ds]["exact"], grpo_vecs[ds]["exact"]),
                    "distill_grpo_vs_distill_safety": exact_mcnemar(d_vecs[ds]["safe"], grpo_vecs[ds]["safe"]),
                    "distill_grpo_vs_teacher_exact": exact_mcnemar(teacher_vecs[ds]["exact"], grpo_vecs[ds]["exact"]),
                    "distill_grpo_vs_teacher_safety": exact_mcnemar(teacher_vecs[ds]["safe"], grpo_vecs[ds]["safe"]),
                }

            student_results[slug].update({
                "grpo_summary": {
                    "groups_completed": completed,
                    "informative_group_frac": round(inf_groups / max(1, completed), 4),
                    "mean_group_reward": round(sum_r / max(1, completed), 4),
                    "best_pareto_utility": best_utility,
                    "dev_checkpoints": dev_ckpts,
                },
                "distill_plus_grpo": grpo_evals,
                "paired_mcnemar": paired,
                "gguf_export": gguf_man,
            })

        vol.commit()
        elapsed_s = round(time.time() - t_start, 2)
        return {
            "schema": "vehiclegpt.v4_distill_rlvr_report.v1",
            "teacher_model_id": TEACHER_MODEL_ID,
            "total_wall_clock_s": elapsed_s,
            "estimated_cost_usd": round((elapsed_s / 3600.0) * A100_HOURLY_USD, 4),
            "teacher_train_summary": t_summary,
            "teacher_evals": teacher_evals,
            "students": student_results,
        }

    @app.local_entrypoint()
    def main(
        teacher_epochs: int = 2,
        distill_epochs: int = 2,
        gkd_prompts: int = 128,
        grpo_groups: int = 512,
        max_total_cost_usd: float = 20.0,
    ) -> None:
        rep = modal_distill_and_rlvr.remote(
            teacher_epochs=teacher_epochs,
            distill_epochs=distill_epochs,
            gkd_prompts=gkd_prompts,
            grpo_groups=grpo_groups,
            max_total_cost_usd=max_total_cost_usd,
        )
        out_p = ROOT / "results" / "v4_prod" / "v4_distill_rlvr_report.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
