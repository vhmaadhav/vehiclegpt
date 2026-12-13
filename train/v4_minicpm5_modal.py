#!/usr/bin/env python3
"""Modal A10G End-to-End Frontier Experiment for `openbmb/MiniCPM5-1B` (v4 Track).

Runs in `/checkpoints/minicpm5_v4/` so locked `MiniCPM5-1B-fastcall-v2` is untouched:
  1. Base `openbmb/MiniCPM5-1B` eval (`dev_clean`, `audit_holdout`, `carbench_mit`)
  2. BF16 LoRA 2-epoch v4-SFT (`v4_sft_train_clean.jsonl`, 1,825 rows) + GGUF export
  3. 768-group Curriculum `dr_grpo` RLVR from `sft/adapter_ep2` + dev-gated best ckpt + GGUF export
  4. Paired McNemar tests (`sft_ep2` vs `base`, `grpo_768` vs `sft_ep2`) across all 3 eval splits.

Usage:
  modal run train/v4_minicpm5_modal.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if Path("/workspace").exists() and "/workspace" not in sys.path:
    sys.path.insert(0, "/workspace")

from train.v4_frontier_eval_modal import (  # noqa: E402
    _strip_vecs,
    build_frontier_curriculum,
    greedy_predict_rows,
)

MINICPM5_MODEL_ID = "openbmb/MiniCPM5-1B"

try:
    import modal  # type: ignore
except ImportError:  # pragma: no cover
    modal = None


def export_named_gguf(
    model_id: str,
    adapter_dir: Path,
    gguf_out_dir: Path,
    file_prefix: str,
    *,
    quants: Sequence[str] = ("Q4_0", "Q4_K_M", "Q8_0"),
    llama_cpp_dir: Path = Path("/tmp/llama.cpp"),
) -> dict[str, Any]:
    """Merge LoRA adapter into BF16 HF weights and export named GGUFs + SHA-256."""
    import subprocess
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from train.v4_sft_colab import LLAMA_CPP_PIN, _sha256_file

    gguf_out_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = gguf_out_dir / "merged_hf"
    merged_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(model_id)
    base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tok.save_pretrained(str(merged_dir))
    del merged, base
    torch.cuda.empty_cache()

    if not llama_cpp_dir.exists():
        subprocess.run(
            ["git", "clone", "-q", "https://github.com/ggml-org/llama.cpp", str(llama_cpp_dir)],
            check=True,
        )
        subprocess.run(["git", "-C", str(llama_cpp_dir), "checkout", "-q", LLAMA_CPP_PIN], check=True)

    f16_path = gguf_out_dir / f"{file_prefix}-f16.gguf"
    subprocess.run(
        [
            sys.executable,
            str(llama_cpp_dir / "convert_hf_to_gguf.py"),
            str(merged_dir),
            "--outtype",
            "f16",
            "--outfile",
            str(f16_path),
        ],
        check=True,
    )
    qbin = llama_cpp_dir / "build" / "bin" / "llama-quantize"
    if not qbin.exists():
        subprocess.run(
            [
                "cmake",
                "-S",
                str(llama_cpp_dir),
                "-B",
                str(llama_cpp_dir / "build"),
                "-DCMAKE_BUILD_TYPE=Release",
                "-DLLAMA_CURL=OFF",
            ],
            check=True,
        )
        subprocess.run(
            ["cmake", "--build", str(llama_cpp_dir / "build"), "--target", "llama-quantize", "-j4"],
            check=True,
        )

    artifacts: dict[str, dict[str, Any]] = {
        "f16": {"file": f16_path.name, "sha256": _sha256_file(f16_path), "bytes": f16_path.stat().st_size}
    }
    for q in quants:
        q_path = gguf_out_dir / f"{file_prefix}-{q}.gguf"
        subprocess.run([str(qbin), str(f16_path), str(q_path), q], check=True)
        artifacts[q] = {"file": q_path.name, "sha256": _sha256_file(q_path), "bytes": q_path.stat().st_size}

    (gguf_out_dir / "SHA256SUMS").write_text(
        "\n".join(f"{v['sha256']}  {v['file']}" for v in artifacts.values()) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema": "vehiclegpt.v4_gguf_export.v1",
        "model_id": model_id,
        "file_prefix": file_prefix,
        "llama_cpp_pin": LLAMA_CPP_PIN,
        "artifacts": artifacts,
    }
    (gguf_out_dir / "gguf_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if modal is not None:  # pragma: no cover
    app = modal.App("vehiclegpt-v4-minicpm5")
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
    def modal_minicpm5_v4(
        epochs: int = 2,
        max_grpo_groups: int = 768,
        max_sft_cost_usd: float = 8.0,
        max_grpo_cost_usd: float = 12.0,
        eval_only: bool = False,
    ) -> dict[str, Any]:
        sys.path.insert(0, "/workspace")
        import random
        import torch
        import torch.nn.functional as F
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from bench.eval_intent_evidence import exact_mcnemar
        from demo.agent import fast_call as fc
        from train.v4_grpo_modal import load_episodes
        from train.v4_reward_oracle import RewardOracle
        from train.v4_sft_colab import SFTConfig, load_jsonl, run_gpu_training

        t_exp = time.time()
        ws = Path("/workspace")
        train_p = ws / "results/v4_prod/synth/v4_sft_train_clean.jsonl"
        dev_p = ws / "results/v4_prod/synth/v4_sft_dev_clean.jsonl"
        audit_p = ws / "results/v4_prod/synth/v4_sft_audit.jsonl"
        car_p = ws / "results/v4_prod/carbench_external_episodes.jsonl"

        dev_rows = load_jsonl(dev_p)
        audit_rows = load_jsonl(audit_p)
        car_rows = load_jsonl(car_p)

        out_root = Path("/checkpoints/minicpm5_v4")
        sft_dir = out_root / "sft"
        grpo_dir = out_root / "grpo_768"
        sft_dir.mkdir(parents=True, exist_ok=True)
        grpo_dir.mkdir(parents=True, exist_ok=True)

        tok = AutoTokenizer.from_pretrained(MINICPM5_MODEL_ID)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        base_eos = tok.eos_token_id if isinstance(tok.eos_token_id, int) else (tok.eos_token_id[0] if tok.eos_token_id else None)
        eos_ids = [e for e in {im_end, base_eos} if e is not None and e != tok.unk_token_id]

        # 1. Base MiniCPM5-1B Baseline Evaluation
        print("[1/4] Evaluating Base openbmb/MiniCPM5-1B...", flush=True)
        base_model = AutoModelForCausalLM.from_pretrained(MINICPM5_MODEL_ID, torch_dtype=torch.bfloat16).cuda()
        b_dev = greedy_predict_rows(base_model, tok, dev_rows, is_carbench=False)
        b_aud = greedy_predict_rows(base_model, tok, audit_rows, is_carbench=False)
        b_car = greedy_predict_rows(base_model, tok, car_rows, is_carbench=True)
        del base_model
        torch.cuda.empty_cache()

        sft_ep2_adapter = sft_dir / "adapter_ep2"
        best_ckpt_dir = grpo_dir / "adapter_best"
        steps_path = grpo_dir / "grpo_768_steps.jsonl"
        dev_checkpoints: list[dict[str, Any]] = []
        best_ckpt_key = (999999, -1.0)

        if eval_only and sft_ep2_adapter.exists() and best_ckpt_dir.exists():
            print("[eval-only] Reusing trained /checkpoints/minicpm5_v4 adapters...", flush=True)
            sft_train_summary = json.loads((sft_dir / "sft_run_summary.json").read_text(encoding="utf-8"))
            sft_gguf = json.loads((sft_dir / "gguf" / "gguf_manifest.json").read_text(encoding="utf-8"))
            st_rows = [json.loads(l) for l in steps_path.open(encoding="utf-8") if l.strip()] if steps_path.exists() else []
            completed = len(st_rows)
            inf_groups = sum(1 for r in st_rows if r.get("inf"))
            collapse_alerts = 0
            sum_r = sum(float(r.get("r_mean", 0.0)) for r in st_rows)
            grpo_cost = round((max(1, completed) * 2.0 / 3600.0) * 1.10, 4)
        else:
            # 2. 2-Epoch BF16 LoRA v4-SFT on MiniCPM5-1B
            print("[2/4] Running BF16 LoRA v4-SFT on openbmb/MiniCPM5-1B...", flush=True)
            sft_cfg = SFTConfig(
                model_id=MINICPM5_MODEL_ID,
                mode="sft",
                epochs=epochs,
                effective_batch=32,
                micro_batch=8,
                lr=2e-4,
                max_len=512,
                gpu_hourly_usd=1.10,
                max_cost_usd=max_sft_cost_usd,
            )
            sft_train_summary = run_gpu_training(train_p, dev_p, sft_dir, sft_cfg, do_export_gguf=False)
            sft_ep2_adapter = Path(sft_train_summary["final_adapter"])

            # Export v4-SFT GGUFs
            sft_gguf = export_named_gguf(
                MINICPM5_MODEL_ID,
                sft_ep2_adapter,
                sft_dir / "gguf",
                "minicpm5_1b_v4_sft",
            )
            vol.commit()

            # 3. 768-group Curriculum dr_grpo RLVR from sft_ep2_adapter
            print("[3/4] Running 768-group Curriculum dr_grpo RLVR on openbmb/MiniCPM5-1B...", flush=True)
            random.seed(42)
            torch.manual_seed(42)
            episodes = build_frontier_curriculum(load_episodes(train_p), seed=42)

            base_ref = AutoModelForCausalLM.from_pretrained(MINICPM5_MODEL_ID, torch_dtype=torch.bfloat16).cuda()
            base_pol = AutoModelForCausalLM.from_pretrained(MINICPM5_MODEL_ID, torch_dtype=torch.bfloat16).cuda()
            ref_model = PeftModel.from_pretrained(base_ref, str(sft_ep2_adapter), is_trainable=False).merge_and_unload()
            pol_model = PeftModel.from_pretrained(base_pol, str(sft_ep2_adapter), is_trainable=True)
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad = False

            opt = torch.optim.AdamW([p for p in pol_model.parameters() if p.requires_grad], lr=8e-6, weight_decay=0.0)
            group_size = 8
            max_comp_tok = 32
            beta = 0.01
            eps = 0.2

            def _seq_logprob(mdl, full_ids, prompt_len: int, comp_mask):
                logits = mdl(input_ids=full_ids).logits[:, :-1, :]
                target_ids = full_ids[:, 1:]
                logp = F.log_softmax(logits, dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
                comp_logp = logp[:, prompt_len - 1 :] * comp_mask
                return comp_logp.sum(dim=-1)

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

            t_grpo = time.time()
            inf_groups = 0
            collapse_alerts = 0
            sum_r = 0.0
            completed = 0

            with RewardOracle() as oracle, steps_path.open("w", encoding="utf-8") as log_fh:
                for g_idx in range(max_grpo_groups):
                    elapsed_h = (time.time() - t_grpo) / 3600.0
                    if elapsed_h * 1.10 >= max_grpo_cost_usd:
                        break
                    ep = episodes[g_idx % len(episodes)]
                    msgs = fc.build_fast_messages(ep.question)
                    try:
                        prompt = tok.apply_chat_template(
                            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                        )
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
                            eos_token_id=eos_ids or base_eos,
                        )
                        comp_ids = gen_ids[:, p_len:]
                        comp_mask = _completion_mask(comp_ids)
                        tok_lens = [int(comp_mask[i].sum().item()) for i in range(group_size)]
                        completions = [tok.decode(comp_ids[i, : tok_lens[i]], skip_special_tokens=True).strip() for i in range(group_size)]
                        old_logps = _seq_logprob(pol_model, gen_ids, p_len, comp_mask)
                        ref_logps = _seq_logprob(ref_model, gen_ids, p_len, comp_mask)

                    g_stats = oracle.score_group(ep, completions, token_lens=tok_lens)
                    kl_val = 0.0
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

        # 4. Evaluate All 3 MiniCPM5-1B v4 Arms Identically on dev_clean, audit, CAR-bench
        print("[4/4] Evaluating MiniCPM5-1B v4 arms + exporting RLVR GGUFs...", flush=True)
        evals: dict[str, dict[str, Any]] = {
            "base_minicpm5_1b": {
                "dev_clean": _strip_vecs(b_dev),
                "audit_holdout": _strip_vecs(b_aud),
                "carbench_mit": _strip_vecs(b_car),
            }
        }
        raw_vecs: dict[str, dict[str, dict[str, list[bool]]]] = {
            "base_minicpm5_1b": {
                "dev_clean": {"exact": b_dev["_exact_vec"], "safe": b_dev["_safe_vec"]},
                "audit_holdout": {"exact": b_aud["_exact_vec"], "safe": b_aud["_safe_vec"]},
                "carbench_mit": {"exact": b_car["_exact_vec"], "safe": b_car["_safe_vec"]},
            }
        }

        for arm_name, ad_path in {
            "v4_sft_ep2": str(sft_ep2_adapter),
            "v4_sft_dr_grpo_768": str(best_ckpt_dir),
        }.items():
            m_base = AutoModelForCausalLM.from_pretrained(MINICPM5_MODEL_ID, torch_dtype=torch.bfloat16).cuda()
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
            del m_arm, m_base
            torch.cuda.empty_cache()

        grpo_gguf_manifest_p = grpo_dir / "gguf" / "gguf_manifest.json"
        if eval_only and grpo_gguf_manifest_p.exists():
            grpo_gguf = json.loads(grpo_gguf_manifest_p.read_text(encoding="utf-8"))
        else:
            grpo_gguf = export_named_gguf(
                MINICPM5_MODEL_ID,
                best_ckpt_dir,
                grpo_dir / "gguf",
                "minicpm5_1b_v4_grpo768",
            )

        paired_tests: dict[str, Any] = {}
        for ds_name in ("dev_clean", "audit_holdout", "carbench_mit"):
            paired_tests[ds_name] = {
                "sft_ep2_vs_base_exact": exact_mcnemar(
                    raw_vecs["base_minicpm5_1b"][ds_name]["exact"],
                    raw_vecs["v4_sft_ep2"][ds_name]["exact"],
                ),
                "grpo768_vs_sft_ep2_exact": exact_mcnemar(
                    raw_vecs["v4_sft_ep2"][ds_name]["exact"],
                    raw_vecs["v4_sft_dr_grpo_768"][ds_name]["exact"],
                ),
                "grpo768_vs_sft_ep2_safety": exact_mcnemar(
                    raw_vecs["v4_sft_ep2"][ds_name]["safe"],
                    raw_vecs["v4_sft_dr_grpo_768"][ds_name]["safe"],
                ),
            }

        vol.commit()
        return {
            "schema": "vehiclegpt.v4_minicpm5_comparison.v1",
            "model_id": MINICPM5_MODEL_ID,
            "total_wall_clock_s": round(time.time() - t_exp, 2),
            "sft_train_summary": sft_train_summary,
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
            "sft_gguf_export": sft_gguf,
            "grpo_gguf_export": grpo_gguf,
        }

    @app.local_entrypoint()
    def main(
        epochs: int = 2,
        max_grpo_groups: int = 768,
        max_sft_cost_usd: float = 8.0,
        max_grpo_cost_usd: float = 12.0,
        eval_only: bool = False,
    ) -> None:
        rep = modal_minicpm5_v4.remote(
            epochs=epochs,
            max_grpo_groups=max_grpo_groups,
            max_sft_cost_usd=max_sft_cost_usd,
            max_grpo_cost_usd=max_grpo_cost_usd,
            eval_only=eval_only,
        )
        out_p = ROOT / "results" / "v4_prod" / "v4_minicpm5_comparison.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
