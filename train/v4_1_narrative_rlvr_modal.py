#!/usr/bin/env python3
"""Modal A10G Narrative + Temporal-Distractor v4.1 SFT, RLVR, Merge & GGUF Export.

Trains `Qwen3-0.6B-v4.1` on `results/v4_prod/synth/v4_1_sft_train_clean.jsonl` (2,270 rows:
1,825 v4 clean + 445 disjoint NHTSA narrative/temporal-distractor rows), runs 256-group
`dr_grpo` RLVR polish with `RewardOracle`, sweeps merge candidates strictly on `dev_clean`
Pareto utility, evaluates once blindly across 5 splits (`dev_clean`, `audit_holdout`,
`carbench_mit`, `nhtsa_v1`, `nhtsa_v2`) vs pre-v4.1 baselines, exports `Q4_0` GGUF, and
uploads to private HF `vhmaadhav/vehiclegpt-models` (`qwen3-0.6b-v4.1/`).

Stateless: uses `/tmp/v4_1` inside Modal A10G with zero persistent Modal volumes (`$0/hr` idle).
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if Path("/workspace").exists() and "/workspace" not in sys.path:
    sys.path.insert(0, "/workspace")

from bench.eval_intent_evidence import EpisodeSpec, exact_mcnemar  # noqa: E402
from demo.agent import fast_call as fc  # noqa: E402
from train.v4_frontier_eval_modal import _strip_vecs, greedy_predict_rows  # noqa: E402
from train.v4_minicpm5_modal import export_named_gguf  # noqa: E402
from train.v4_multiparent_merge_modal import pareto_score  # noqa: E402

HF_MODELS_REPO = "vhmaadhav/vehiclegpt-models"
HF_SUBDIR = "qwen3-0.6b-v4.1"
BASE_MODEL_ID = "Qwen/Qwen3-0.6B"

try:
    import modal  # type: ignore
except ImportError:  # pragma: no cover
    modal = None


def build_v4_1_curriculum(episodes: Sequence[EpisodeSpec], seed: int = 101) -> list[EpisodeSpec]:
    """Oversample ABSTAIN/CLARIFY (4x) and narrative/hinglish slices (3x) for RLVR."""
    weighted: list[EpisodeSpec] = []
    for ep in episodes:
        if ep.expected_action in ("ABSTAIN", "CLARIFY"):
            reps = 4
        elif ep.slice == "hinglish" or str(ep.slice).startswith("narrative_"):
            reps = 3
        else:
            reps = 1
        for _ in range(reps):
            weighted.append(ep)
    rng = random.Random(seed)
    rng.shuffle(weighted)
    return weighted


def _eval_all_5_splits(
    model: Any,
    tok: Any,
    dev_rows: list[dict[str, Any]],
    audit_rows: list[dict[str, Any]],
    car_rows: list[dict[str, Any]],
    nhtsa_v1_rows: list[dict[str, Any]],
    nhtsa_v2_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, dict[str, list[bool]]]]:
    splits = [
        ("dev_clean", dev_rows, False),
        ("audit_holdout", audit_rows, False),
        ("carbench_mit", car_rows, True),
        ("nhtsa_ev_ood", nhtsa_v1_rows, False),
        ("nhtsa_ev_ood_v2", nhtsa_v2_rows, False),
    ]
    summary: dict[str, Any] = {}
    vecs: dict[str, dict[str, list[bool]]] = {}
    for name, rows, is_cb in splits:
        res = greedy_predict_rows(model, tok, rows, is_carbench=is_cb, max_new_tokens=24)
        summary[name] = _strip_vecs(res)
        vecs[name] = {"exact": res["_exact_vec"], "safe": res["_safe_vec"]}
    return summary, vecs


def _local_hf_token() -> str | None:
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_tok:
        return env_tok.strip()
    tok_path = Path.home() / ".cache" / "huggingface" / "token"
    if tok_path.exists():
        return tok_path.read_text(encoding="utf-8").strip()
    return None


if modal is not None:  # pragma: no cover
    app = modal.App("vehiclegpt-v4-1-narrative-rlvr")
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git", "cmake", "build-essential")
        .pip_install(
            "torch>=2.4",
            "transformers>=4.49",
            "peft>=0.13",
            "accelerate>=0.34",
            "huggingface_hub>=0.26",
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
    _tok_val = _local_hf_token()
    _secrets = [modal.Secret.from_dict({"HF_TOKEN": _tok_val})] if _tok_val else []

    @app.function(image=image, gpu="A10G", timeout=3600, retries=0, secrets=_secrets)
    def modal_train_v4_1(grpo_groups: int = 256, max_cost_usd: float = 4.0) -> dict[str, Any]:
        sys.path.insert(0, "/workspace")
        import shutil
        import torch
        import torch.nn.functional as F
        from huggingface_hub import HfApi, snapshot_download
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from train.v4_distill_rlvr_modal import prepare_nhtsa_eval_rows
        from train.v4_grpo_modal import load_episodes
        from train.v4_lora_merge import load_lora_deltas, merge_state_deltas
        from train.v4_reward_oracle import RewardOracle
        from train.v4_sft_colab import (
            LORA_TARGET_MODULES,
            SFTConfig,
            _render_chat,
            load_jsonl,
            run_gpu_training,
        )

        t_start = time.time()
        ws = Path("/workspace")
        work = Path("/tmp/v4_1")
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True, exist_ok=True)

        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if not hf_token:
            raise RuntimeError("HF_TOKEN missing inside Modal container")

        train_p = ws / "results/v4_prod/synth/v4_1_sft_train_clean.jsonl"
        dev_rows = load_jsonl(ws / "results/v4_prod/synth/v4_sft_dev_clean.jsonl")
        audit_rows = load_jsonl(ws / "results/v4_prod/synth/v4_sft_audit.jsonl")
        car_rows = load_jsonl(ws / "results/v4_prod/carbench_external_episodes.jsonl")
        nhtsa_v1_rows = prepare_nhtsa_eval_rows(load_jsonl(ws / "results/v4_prod/nhtsa_ev_ood_prompts.jsonl"))
        nhtsa_v2_rows = prepare_nhtsa_eval_rows(load_jsonl(ws / "results/v4_prod/nhtsa_ev_ood_v2_prompts.jsonl"))

        # 1. Download existing v4 parent adapters from private HF repo
        hf_cache = work / "hf_parents"
        snapshot_download(
            repo_id=HF_MODELS_REPO,
            repo_type="model",
            token=hf_token,
            local_dir=str(hf_cache),
            allow_patterns=[
                "qwen3-0.6b-v4-sft-cont/adapter_ep2/*",
                "qwen3-0.6b-v4-grpo-768/adapter_best/*",
                "qwen3-0.6b-v4-distill-grpo/distill_grpo_adapter/*",
            ],
        )
        p_sft_cont = hf_cache / "qwen3-0.6b-v4-sft-cont" / "adapter_ep2"
        p_grpo768 = hf_cache / "qwen3-0.6b-v4-grpo-768" / "adapter_best"
        p_dist_grpo = hf_cache / "qwen3-0.6b-v4-distill-grpo" / "distill_grpo_adapter"

        tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        base_eos = tok.eos_token_id if isinstance(tok.eos_token_id, int) else (tok.eos_token_id[0] if tok.eos_token_id else None)
        eos_ids = [e for e in {im_end, base_eos} if e is not None and e != tok.unk_token_id]

        # 2. Evaluate v4 baselines across all 5 splits (including NHTSA v2!)
        print("[v4.1] Evaluating v4 baselines across all 5 splits...", flush=True)
        base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, torch_dtype=torch.bfloat16).cuda()
        d_sft_cont = load_lora_deltas(p_sft_cont, return_torch=True)
        d_grpo768 = load_lora_deltas(p_grpo768, return_torch=True)
        d_dist_grpo = load_lora_deltas(p_dist_grpo, return_torch=True)

        all_delta_keys = sorted({k for d in (d_sft_cont, d_grpo768, d_dist_grpo) for k in d.keys()})
        param_map = dict(base_model.named_parameters())
        base_cpu_cache = {
            k: param_map[k].detach().float().cpu().clone()
            for k in all_delta_keys
            if k in param_map
        }

        def _apply_deltas(d_map: dict[str, Any]) -> None:
            with torch.no_grad():
                for k, orig_cpu in base_cpu_cache.items():
                    delta = d_map.get(k)
                    target = orig_cpu if delta is None else (orig_cpu + delta.detach().cpu().float())
                    param_map[k].copy_(target.to(dtype=torch.bfloat16, device=param_map[k].device))

        _apply_deltas(d_grpo768)
        v4_grpo_evals, v4_grpo_vecs = _eval_all_5_splits(base_model, tok, dev_rows, audit_rows, car_rows, nhtsa_v1_rows, nhtsa_v2_rows)

        d_v4_3p = merge_state_deltas(
            [d_sft_cont, d_grpo768, d_dist_grpo],
            "dare_ties",
            [0.30, 0.35, 0.35],
            drop_rate=0.2,
            density=0.6,
            seed=42,
        )
        _apply_deltas(d_v4_3p)
        v4_3p_evals, v4_3p_vecs = _eval_all_5_splits(base_model, tok, dev_rows, audit_rows, car_rows, nhtsa_v1_rows, nhtsa_v2_rows)

        del base_model, param_map
        gc.collect()
        torch.cuda.empty_cache()

        # 3. Train v4.1 SFT on v4_1_sft_train_clean.jsonl (2,270 rows)
        print("[v4.1] Running BF16 LoRA SFT (2 epochs, 2,270 rows)...", flush=True)
        sft_dir = work / "sft"
        sft_cfg = SFTConfig(
            model_id=BASE_MODEL_ID,
            epochs=2,
            micro_batch=8,
            effective_batch=32,
            lr=1.5e-4,
            lora_r=16,
            lora_alpha=32,
            max_cost_usd=max(0.5, max_cost_usd * 0.4),
            seed=42,
        )
        sft_summary = run_gpu_training(
            train_p,
            ws / "results/v4_prod/synth/v4_sft_dev_clean.jsonl",
            sft_dir,
            sft_cfg,
            do_export_gguf=False,
        )
        v41_sft_adapter = Path(sft_summary["final_adapter"])
        d_v41_sft = load_lora_deltas(v41_sft_adapter, return_torch=True)

        # Merge v4.1 SFT into a clean local HF dir as RLVR reference base
        sft_merged_dir = work / "sft_merged_hf"
        sft_merged_dir.mkdir(parents=True, exist_ok=True)
        m_tmp = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, torch_dtype=torch.bfloat16)
        m_tmp = PeftModel.from_pretrained(m_tmp, str(v41_sft_adapter)).merge_and_unload()
        m_tmp.save_pretrained(str(sft_merged_dir), safe_serialization=True)
        tok.save_pretrained(str(sft_merged_dir))
        del m_tmp
        gc.collect()
        torch.cuda.empty_cache()

        # 4. Run 256-group dr_grpo RLVR polish on top of v4.1 SFT
        print(f"[v4.1] Running {grpo_groups}-group dr_grpo RLVR polish...", flush=True)
        episodes = build_v4_1_curriculum(load_episodes(train_p), seed=101)
        ref_model = AutoModelForCausalLM.from_pretrained(str(sft_merged_dir), torch_dtype=torch.bfloat16).cuda()
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad = False

        pol_base = AutoModelForCausalLM.from_pretrained(str(sft_merged_dir), torch_dtype=torch.bfloat16).cuda()
        pol_model = get_peft_model(
            pol_base,
            LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=list(LORA_TARGET_MODULES),
            ),
        )
        opt = torch.optim.AdamW([p for p in pol_model.parameters() if p.requires_grad], lr=3e-6, weight_decay=0.0)

        group_size = 8
        max_comp_tok = 32
        beta = 0.04
        eps = 0.2

        def _completion_mask(comp_ids: Any) -> Any:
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

        def _seq_logprob(mdl: Any, full_ids: Any, prompt_len: int, comp_mask: Any) -> Any:
            logits = mdl(input_ids=full_ids).logits[:, :-1, :]
            target_ids = full_ids[:, 1:]
            logp = F.log_softmax(logits, dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
            return (logp[:, prompt_len - 1 :] * comp_mask).sum(dim=-1)

        best_grpo_dir = work / "grpo_best"
        best_grpo_dir.mkdir(parents=True, exist_ok=True)
        sft_dev_res = _strip_vecs(greedy_predict_rows(ref_model, tok, dev_rows, max_new_tokens=24))
        best_rl_util = pareto_score(sft_dev_res)
        best_rl_adopted = False
        inf_groups = 0
        sum_r = 0.0
        completed = 0

        with RewardOracle() as oracle:
            for g_idx in range(grpo_groups):
                if ((time.time() - t_start) / 3600.0) * 1.10 >= max_cost_usd * 0.85:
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
                    if util >= best_rl_util:
                        best_rl_util = util
                        best_rl_adopted = True
                        pol_model.save_pretrained(str(best_grpo_dir))

        if not best_rl_adopted:
            pol_model.save_pretrained(str(best_grpo_dir))

        del pol_model, pol_base, ref_model, opt
        gc.collect()
        torch.cuda.empty_cache()

        # Total delta from BASE_MODEL_ID for v4.1 GRPO = d_v41_sft + d_rl_on_sft
        d_rl_on_sft = load_lora_deltas(best_grpo_dir, return_torch=True)
        d_v41_grpo = {
            k: d_v41_sft[k] + d_rl_on_sft.get(k, torch.zeros_like(d_v41_sft[k]))
            for k in d_v41_sft
        }

        # 5. Dev-only Pareto sweep across v4.1 single & merged candidates
        print("[v4.1] Sweeping candidates strictly on dev_clean...", flush=True)
        base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, torch_dtype=torch.bfloat16).cuda()
        sweep_keys = sorted({k for d in (d_v41_sft, d_v41_grpo, d_grpo768, d_dist_grpo) for k in d.keys()})
        param_map = dict(base_model.named_parameters())
        base_cpu_cache = {
            k: param_map[k].detach().float().cpu().clone()
            for k in sweep_keys
            if k in param_map
        }

        candidates: dict[str, dict[str, Any]] = {
            "v4_1_sft": d_v41_sft,
            "v4_1_grpo": d_v41_grpo,
            "v4_1_linear_50_50": merge_state_deltas([d_v41_sft, d_v41_grpo], "linear", [0.5, 0.5]),
            "v4_1_linear_30_70": merge_state_deltas([d_v41_sft, d_v41_grpo], "linear", [0.3, 0.7]),
            "v4_1_dare_ties_4p": merge_state_deltas(
                [d_v41_sft, d_v41_grpo, d_grpo768, d_dist_grpo],
                "dare_ties",
                [0.25, 0.35, 0.20, 0.20],
                drop_rate=0.2,
                density=0.6,
                seed=42,
            ),
            "v4_1_linear_4p": merge_state_deltas(
                [d_v41_sft, d_v41_grpo, d_grpo768, d_dist_grpo],
                "linear",
                [0.25, 0.35, 0.20, 0.20],
            ),
            "v4_1_ties_4p": merge_state_deltas(
                [d_v41_sft, d_v41_grpo, d_grpo768, d_dist_grpo],
                "ties",
                [0.25, 0.35, 0.20, 0.20],
                density=0.6,
            ),
        }

        sweep_dev_results: dict[str, Any] = {}
        best_name = ""
        best_dev_score = -1e9
        for cname, cdelta in candidates.items():
            _apply_deltas(cdelta)
            d_res = _strip_vecs(greedy_predict_rows(base_model, tok, dev_rows, max_new_tokens=24))
            util = pareto_score(d_res)
            d_res["pareto_utility"] = util
            sweep_dev_results[cname] = d_res
            print(f"  dev_clean {cname}: exact={d_res['exact_rate']} sw={d_res['silent_wrong_count']} util={util}", flush=True)
            if util > best_dev_score:
                best_dev_score = util
                best_name = cname

        # 6. Blind evaluation of winner across all 5 splits
        print(f"[v4.1] Winner={best_name} (dev util={best_dev_score}); evaluating blindly across 5 splits...", flush=True)
        winner_delta = candidates[best_name]
        _apply_deltas(winner_delta)
        win_evals, win_vecs = _eval_all_5_splits(
            base_model, tok, dev_rows, audit_rows, car_rows, nhtsa_v1_rows, nhtsa_v2_rows
        )

        # Save winner merged HF directory cleanly & export Q4_0 GGUF
        winner_hf_dir = work / "winner_hf"
        winner_hf_dir.mkdir(parents=True, exist_ok=True)
        base_model.save_pretrained(str(winner_hf_dir), safe_serialization=True)
        tok.save_pretrained(str(winner_hf_dir))
        del base_model, param_map
        gc.collect()
        torch.cuda.empty_cache()

        gguf_dir = work / "gguf"
        gguf_dir.mkdir(parents=True, exist_ok=True)
        # export_named_gguf merges a tiny identity/no-op adapter or directly uses winner_hf_dir;
        # use llama.cpp directly from winner_hf_dir to avoid redundant merge overhead
        import subprocess
        from train.v4_sft_colab import LLAMA_CPP_PIN, _sha256_file

        llama_cpp_dir = Path("/tmp/llama.cpp")
        if not llama_cpp_dir.exists():
            subprocess.run(
                ["git", "clone", "-q", "https://github.com/ggml-org/llama.cpp", str(llama_cpp_dir)],
                check=True,
            )
            subprocess.run(["git", "-C", str(llama_cpp_dir), "checkout", "-q", LLAMA_CPP_PIN], check=True)
        f16_path = gguf_dir / "qwen3_0.6b_v4_1-f16.gguf"
        subprocess.run(
            [
                sys.executable,
                str(llama_cpp_dir / "convert_hf_to_gguf.py"),
                str(winner_hf_dir),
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
                ["cmake", "-S", str(llama_cpp_dir), "-B", str(llama_cpp_dir / "build"), "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_CURL=OFF"],
                check=True,
            )
            subprocess.run(
                ["cmake", "--build", str(llama_cpp_dir / "build"), "--target", "llama-quantize", "-j4"],
                check=True,
            )
        q4_path = gguf_dir / "qwen3_0.6b_v4_1-Q4_0.gguf"
        subprocess.run([str(qbin), str(f16_path), str(q4_path), "Q4_0"], check=True)
        f16_path.unlink(missing_ok=True)

        q4_sha = _sha256_file(q4_path)
        artifacts = {
            "Q4_0": {
                "file": q4_path.name,
                "sha256": q4_sha,
                "bytes": q4_path.stat().st_size,
            }
        }
        (gguf_dir / "SHA256SUMS").write_text(f"{q4_sha}  {q4_path.name}\n", encoding="utf-8")
        gguf_manifest = {
            "schema": "vehiclegpt.v4_gguf_export.v1",
            "llama_cpp_pin": LLAMA_CPP_PIN,
            "winner_name": best_name,
            "artifacts": artifacts,
        }
        (gguf_dir / "gguf_manifest.json").write_text(json.dumps(gguf_manifest, indent=2), encoding="utf-8")

        # 7. Upload Q4_0 GGUF + manifests + RLVR adapter to private HF repo
        api = HfApi(token=hf_token)
        for local_f in (q4_path, gguf_dir / "SHA256SUMS", gguf_dir / "gguf_manifest.json"):
            api.upload_file(
                path_or_fileobj=str(local_f),
                path_in_repo=f"{HF_SUBDIR}/{local_f.name}",
                repo_id=HF_MODELS_REPO,
                repo_type="model",
            )
        api.upload_folder(
            folder_path=str(v41_sft_adapter),
            path_in_repo=f"{HF_SUBDIR}/sft_adapter",
            repo_id=HF_MODELS_REPO,
            repo_type="model",
            ignore_patterns=["README.md"],
        )
        api.upload_folder(
            folder_path=str(best_grpo_dir),
            path_in_repo=f"{HF_SUBDIR}/grpo_adapter",
            repo_id=HF_MODELS_REPO,
            repo_type="model",
            ignore_patterns=["README.md"],
        )

        paired_vs_grpo768 = {
            ds: {
                "exact": exact_mcnemar(v4_grpo_vecs[ds]["exact"], win_vecs[ds]["exact"]),
                "safety": exact_mcnemar(v4_grpo_vecs[ds]["safe"], win_vecs[ds]["safe"]),
            }
            for ds in ("dev_clean", "audit_holdout", "carbench_mit", "nhtsa_ev_ood", "nhtsa_ev_ood_v2")
        }
        paired_vs_3p = {
            ds: {
                "exact": exact_mcnemar(v4_3p_vecs[ds]["exact"], win_vecs[ds]["exact"]),
                "safety": exact_mcnemar(v4_3p_vecs[ds]["safe"], win_vecs[ds]["safe"]),
            }
            for ds in ("dev_clean", "audit_holdout", "carbench_mit", "nhtsa_ev_ood", "nhtsa_ev_ood_v2")
        }

        elapsed_s = round(time.time() - t_start, 2)
        return {
            "schema": "vehiclegpt.v4_1_narrative_rlvr.v1",
            "base_model_id": BASE_MODEL_ID,
            "hf_repo": HF_MODELS_REPO,
            "hf_subdir": HF_SUBDIR,
            "total_wall_clock_s": elapsed_s,
            "estimated_cost_usd": round((elapsed_s / 3600.0) * 1.10, 4),
            "sft_summary": sft_summary,
            "grpo_groups_completed": completed,
            "grpo_informative_frac": round(inf_groups / max(1, completed), 4),
            "grpo_mean_reward": round(sum_r / max(1, completed), 4),
            "dev_sweep_results": sweep_dev_results,
            "selected_winner": best_name,
            "selected_dev_pareto_utility": best_dev_score,
            "v4_grpo768_baseline_evals": v4_grpo_evals,
            "v4_3parent_baseline_evals": v4_3p_evals,
            "v4_1_winner_evals": win_evals,
            "paired_mcnemar_vs_v4_grpo768": paired_vs_grpo768,
            "paired_mcnemar_vs_v4_3parent": paired_vs_3p,
            "gguf_export": gguf_manifest,
        }

    @app.local_entrypoint()
    def main(grpo_groups: int = 256, max_cost_usd: float = 4.0) -> None:
        rep = modal_train_v4_1.remote(grpo_groups=grpo_groups, max_cost_usd=max_cost_usd)
        out_p = ROOT / "results" / "v4_prod" / "v4_1_narrative_rlvr_report.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

        # Download Q4_0 GGUF locally & verify SHA-256
        tok = _local_hf_token()
        art = rep["gguf_export"]["artifacts"]["Q4_0"]
        local_gguf = ROOT / "models" / "qwen3_0.6b_v4_1" / "gguf" / art["file"]
        local_gguf.parent.mkdir(parents=True, exist_ok=True)
        if tok:
            url = f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/{HF_SUBDIR}/{art['file']}"
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"})
            with urllib.request.urlopen(req, timeout=300) as resp, local_gguf.open("wb") as fh:
                while chunk := resp.read(1 << 20):
                    fh.write(chunk)
            h = hashlib.sha256()
            with local_gguf.open("rb") as fh:
                while chunk := fh.read(1 << 20):
                    h.update(chunk)
            if h.hexdigest() != art["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch on downloaded {local_gguf}: {h.hexdigest()} != {art['sha256']}")

        print(json.dumps({
            "selected_winner": rep["selected_winner"],
            "estimated_cost_usd": rep["estimated_cost_usd"],
            "v4_3parent_nhtsa_v2": rep["v4_3parent_baseline_evals"]["nhtsa_ev_ood_v2"],
            "v4_1_winner_audit": rep["v4_1_winner_evals"]["audit_holdout"],
            "v4_1_winner_nhtsa_v2": rep["v4_1_winner_evals"]["nhtsa_ev_ood_v2"],
            "local_gguf": str(local_gguf),
            "sha256_verified": local_gguf.exists(),
        }, indent=2))
